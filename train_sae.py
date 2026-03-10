"""
Sparse Autoencoder training on Qwen3.5-0.8B with W&B logging.

Qwen3.5-0.8B hybrid architecture (24 layers, d_model=1024):
  3×linear_attention + 1×full_attention, repeated 6×
  Full attention at layers: {3, 7, 11, 15, 19, 23}
  Linear attention (DeltaNet-like) everywhere else

Usage:
    uv run python train_sae.py

Needs (if not already installed):
    uv add wandb
"""

import gc
import json
import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, asdict
from typing import Any, Iterable, Literal

import wandb
from datasets import load_dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, AutoModelForCausalLM

import cli_formatting as fmt

# TF32 on Ampere+ — ~2-3× faster float32 matmuls, negligible precision loss
torch.set_float32_matmul_precision("high")

VRAM_SAFETY_FRAC = 0.90
VRAM_RESERVE_BYTES = 2 * 1024**3
COLLECTION_WORKSPACE_BYTES = 2 * 1024**3
LOG_DIR = Path("logs")
CHECKPOINT_DIR = Path("checkpoints")

METRIC_DIRECTIONS = {
    "loss": "down",
    "aux": "down",
    "ev": "up",
    "cos": "up",
    "gnorm": "down",
    "enc": "down",
}
METRIC_EVENT_FIELDS = {
    "loss": "recon_loss",
    "aux": "aux_loss",
    "ev": "explained_var",
    "cos": "cos_sim",
    "gnorm": "grad_norm",
    "enc": "enc_norm",
}


# ──────────────────────────────────────────────
# Qwen3.5-0.8B architecture constants
# ──────────────────────────────────────────────

D_MODEL = 1024
N_LAYERS = 24
# layer_types from config.json: 3×linear_attention + 1×full_attention, ×6
FULL_ATTN_LAYERS = frozenset(range(3, N_LAYERS, 4))  # {3, 7, 11, 15, 19, 23}


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

@dataclass
class TrainConfig:
    # ── Model ────────────────────────────────
    model_id: str = "Qwen/Qwen3.5-0.8B"

    # ── SAE architecture ─────────────────────
    d_model: int = D_MODEL
    expansion: int = 8           # d_sae = expansion × d_model
    k: int = 32                  # TopK active features per token

    # ── Hook ─────────────────────────────────
    hook_layer: int = 12         # 0-indexed block
    hook_point: Literal["resid_post", "mlp_out", "attn_out"] = "resid_post"

    # ── Training ─────────────────────────────
    lr: float = 3e-4
    warmup_steps: int = 1000
    sae_batch_size: int = 4096
    total_tokens: int = 50_000_000   # total activation vectors to train on
    aux_k: int = 0               # dead-feature revival top-k (0 = same as k)
    aux_k_coeff: float = 1/32   # weight of aux-k loss
    resume_from: str | None = None
    llm_load_in_8bit: bool = True
    llm_quant_type: str = "int8_weight_only"

    # ── Activation collection ────────────────
    model_batch_size: int = 32#24       # texts per LLM forward pass (RTX 3090 has headroom)
    max_seq_len: int = 512
    buffer_size: int = 524288 #1_048_576      # ~1M vectors per refill

    # ── Dataset ──────────────────────────────
    dataset_name: str = "jannikbrinkmann/pile-100k"
    dataset_split: str = "train"
    text_column: str = "text"

    # ── Logging ──────────────────────────────
    wandb_project: str = "sae-qwen35"
    wandb_name: str | None = None
    log_cycle: int = 4
    hist_every: int = 500            # feature-frequency histogram interval
    save_every: int = 5000

    # ── Performance ──────────────────────────
    device: str = "cuda"
    compile_sae: bool = True



    @property
    def d_sae(self) -> int:
        return self.d_model * self.expansion


def human_bytes(num_bytes: int) -> str:
    value = float(max(num_bytes, 0))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} PB"


def resolve_text_config(model_cfg):
    return getattr(model_cfg, "text_config", model_cfg)


def get_vram_stats(device: str) -> tuple[int, int]:
    torch_device = torch.device(device)
    device_idx = torch_device.index if torch_device.index is not None else torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
    return int(free_bytes), int(total_bytes)


def dtype_num_bytes(dtype) -> int:
    if dtype in (torch.float32, torch.int32):
        return 4
    if dtype in (torch.float16, torch.bfloat16, torch.int16):
        return 2
    if dtype in (torch.int8, torch.uint8, torch.bool):
        return 1
    if dtype in (torch.int64, torch.float64):
        return 8
    raise ValueError(f"Unsupported dtype for size estimation: {dtype}")


def full_attn_layers_from_config(model_cfg) -> frozenset[int]:
    text_cfg = resolve_text_config(model_cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    if not layer_types:
        return FULL_ATTN_LAYERS
    return frozenset(i for i, layer_type in enumerate(layer_types) if layer_type == "full_attention")


def estimate_llm_param_count(model_cfg) -> int:
    text_cfg = resolve_text_config(model_cfg)
    hidden = int(text_cfg.hidden_size)
    intermediate = int(text_cfg.intermediate_size)
    vocab = int(text_cfg.vocab_size)
    num_heads = int(getattr(text_cfg, "num_attention_heads", 0) or 1)
    head_dim = int(getattr(text_cfg, "head_dim", hidden // num_heads))
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", num_heads))
    linear_num_key_heads = int(getattr(text_cfg, "linear_num_key_heads", num_kv_heads))
    linear_num_value_heads = int(getattr(text_cfg, "linear_num_value_heads", num_heads))
    linear_key_head_dim = int(getattr(text_cfg, "linear_key_head_dim", head_dim))
    linear_value_head_dim = int(getattr(text_cfg, "linear_value_head_dim", head_dim))
    linear_conv_kernel_dim = int(getattr(text_cfg, "linear_conv_kernel_dim", 0))
    layer_types = list(getattr(text_cfg, "layer_types", []) or ["full_attention"] * int(text_cfg.num_hidden_layers))

    attn_q = hidden * (num_heads * head_dim)
    attn_k = hidden * (num_kv_heads * head_dim)
    attn_v = hidden * (num_kv_heads * head_dim)
    attn_o = (num_heads * head_dim) * hidden
    full_attn_params = attn_q + attn_k + attn_v + attn_o

    linear_q = hidden * hidden
    linear_k = hidden * (linear_num_key_heads * linear_key_head_dim)
    linear_v = hidden * (linear_num_value_heads * linear_value_head_dim)
    linear_o = (linear_num_value_heads * linear_value_head_dim) * hidden
    linear_conv = hidden * linear_conv_kernel_dim * 2
    linear_attn_params = linear_q + linear_k + linear_v + linear_o + linear_conv

    mlp_params = 3 * hidden * intermediate
    layer_norm_params = 2 * hidden

    total = vocab * hidden
    if not getattr(text_cfg, "tie_word_embeddings", False):
        total += vocab * hidden
    total += hidden

    for layer_type in layer_types:
        attn_params = full_attn_params if layer_type == "full_attention" else linear_attn_params
        total += attn_params + mlp_params + layer_norm_params

    return int(total)


def estimate_sae_param_count(cfg: TrainConfig) -> int:
    return int(2 * cfg.d_model * cfg.d_sae + cfg.d_model + cfg.d_sae)


def estimate_sae_train_bytes(cfg: TrainConfig) -> int:
    param_count = estimate_sae_param_count(cfg)
    params_bytes = param_count * 4
    grad_bytes = param_count * 4
    adam_bytes = param_count * 8
    batch_workspace = cfg.sae_batch_size * (2 * cfg.d_model + 2 * cfg.d_sae) * 4
    return int(params_bytes + grad_bytes + adam_bytes + batch_workspace)


def estimate_memory_plan(model_cfg, cfg: TrainConfig) -> dict[str, int | float]:
    text_cfg = resolve_text_config(model_cfg)
    free_vram, total_vram = get_vram_stats(cfg.device)
    usable_vram = min(free_vram, int(total_vram * VRAM_SAFETY_FRAC) - VRAM_RESERVE_BYTES)

    activation_bytes = cfg.d_model * dtype_num_bytes(torch.float32)
    llm_param_count = estimate_llm_param_count(model_cfg)
    llm_bytes_per_param = 1 if cfg.llm_load_in_8bit else dtype_num_bytes(torch.bfloat16)
    llm_overhead_frac = 1.10 if cfg.llm_load_in_8bit else 1.02
    llm_loaded_bytes = int(llm_param_count * llm_bytes_per_param * llm_overhead_frac)

    sae_param_count = estimate_sae_param_count(cfg)
    sae_param_bytes = sae_param_count * 4
    sae_train_bytes = estimate_sae_train_bytes(cfg)

    collect_buffer_bytes = max(usable_vram - llm_loaded_bytes, 0)
    train_buffer_bytes = max(usable_vram - sae_train_bytes, 0)
    buffer_budget_bytes = min(collect_buffer_bytes, train_buffer_bytes)
    target_size = min(cfg.buffer_size, buffer_budget_bytes // activation_bytes)
    min_buffer = cfg.sae_batch_size

    if target_size < min_buffer:
        raise RuntimeError(
            "Not enough VRAM for one SAE batch buffer with phase swapping. "
            f"Need at least {human_bytes(min_buffer * activation_bytes)} for the buffer; "
            f"budget is {human_bytes(buffer_budget_bytes)}."
        )

    return {
        "hidden_size": cfg.d_model,
        "num_layers": int(getattr(text_cfg, "num_hidden_layers", 0)),
        "llm_param_count": llm_param_count,
        "llm_loaded_bytes": llm_loaded_bytes,
        "sae_param_count": sae_param_count,
        "sae_param_bytes": sae_param_bytes,
        "sae_train_bytes": sae_train_bytes,
        "activation_bytes": activation_bytes,
        "free_vram": free_vram,
        "total_vram": total_vram,
        "usable_vram": usable_vram,
        "collect_buffer_bytes": collect_buffer_bytes,
        "train_buffer_bytes": train_buffer_bytes,
        "buffer_budget_bytes": buffer_budget_bytes,
        "target_size": int(target_size),
    }


def clear_cuda_memory() -> None:
    if not torch.cuda.is_available():
        return
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "ipc_collect"):
        torch.cuda.ipc_collect()


def calibrate_collection_llm_bytes(model: nn.Module, cfg: TrainConfig) -> int:
    clear_cuda_memory()
    free_before, _ = get_vram_stats(cfg.device)
    move_module(model, cfg.device)
    clear_cuda_memory()
    free_after, _ = get_vram_stats(cfg.device)
    loaded_bytes = max(free_before - free_after, 0)
    move_module(model, "cpu")
    clear_cuda_memory()
    return loaded_bytes


def apply_runtime_memory_calibration(
    plan: dict[str, int | float],
    cfg: TrainConfig,
    llm_loaded_bytes_runtime: int,
) -> None:
    activation_bytes = int(plan["activation_bytes"])
    collect_buffer_bytes = max(
        int(plan["usable_vram"]) - llm_loaded_bytes_runtime - COLLECTION_WORKSPACE_BYTES,
        0,
    )
    train_buffer_bytes = max(
        int(plan["usable_vram"]) - int(plan["sae_train_bytes"]),
        0,
    )
    buffer_budget_bytes = min(collect_buffer_bytes, train_buffer_bytes)
    target_size = min(cfg.buffer_size, buffer_budget_bytes // activation_bytes)

    if target_size < cfg.sae_batch_size:
        raise RuntimeError(
            "Not enough VRAM after runtime calibration for one SAE batch buffer. "
            f"Buffer budget is {human_bytes(buffer_budget_bytes)}."
        )

    plan["llm_loaded_bytes_runtime"] = llm_loaded_bytes_runtime
    plan["collect_buffer_bytes_runtime"] = collect_buffer_bytes
    plan["buffer_budget_bytes"] = buffer_budget_bytes
    plan["target_size"] = int(target_size)


def print_memory_plan(plan: dict[str, int | float], cfg: TrainConfig) -> None:
    fmt.section("activation buffer planning")
    fmt.kv("hidden size", str(plan["hidden_size"]))
    fmt.kv("layers", str(plan["num_layers"]))
    fmt.kv("VRAM free / total", f"{human_bytes(plan['free_vram'])} / {human_bytes(plan['total_vram'])}")
    fmt.kv("usable VRAM", human_bytes(plan["usable_vram"]))
    fmt.kv("LLM est.", f"{plan['llm_param_count'] / 1e9:.2f}B params -> {human_bytes(plan['llm_loaded_bytes'])}")
    fmt.kv("SAE params", f"{plan['sae_param_count']:,} -> {human_bytes(plan['sae_param_bytes'])}")
    fmt.kv("SAE train est.", human_bytes(plan["sae_train_bytes"]))
    fmt.kv("activation est.", f"{cfg.d_model} * 4 = {human_bytes(plan['activation_bytes'])} / vector")
    fmt.kv("buffer fit collect", f"{plan['collect_buffer_bytes'] // plan['activation_bytes']:,} acts")
    fmt.kv("buffer fit train", f"{plan['train_buffer_bytes'] // plan['activation_bytes']:,} acts")
    fmt.kv(
        "requested buffer",
        f"{cfg.buffer_size:,} acts ({human_bytes(cfg.buffer_size * plan['activation_bytes'])})",
    )
    if plan["target_size"] < cfg.buffer_size:
        print(
            f"  {fmt.WARN}buffer_size capped to {plan['target_size']:,} acts "
            f"({human_bytes(plan['target_size'] * plan['activation_bytes'])}){fmt.RESET}"
        )
    print()


def print_runtime_calibration(plan: dict[str, int | float]) -> None:
    runtime_llm = plan.get("llm_loaded_bytes_runtime")
    if runtime_llm is None:
        return
    fmt.section("runtime calibration")
    fmt.kv("LLM on GPU", human_bytes(int(runtime_llm)))
    fmt.kv("collection reserve", human_bytes(COLLECTION_WORKSPACE_BYTES))
    fmt.kv("buffer fit collect", f"{int(plan['collect_buffer_bytes_runtime']) // int(plan['activation_bytes']):,} acts")
    fmt.kv("final buffer", f"{int(plan['target_size']):,} acts ({human_bytes(int(plan['target_size']) * int(plan['activation_bytes']))})")
    print()


def optimizer_to_device(optimizer: torch.optim.Optimizer, device: str) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device, non_blocking=True)


def safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def checkpoint_stem(cfg: TrainConfig) -> str:
    model_name = cfg.model_id.split("/")[-1]
    return f"{model_name}_sae_L{cfg.hook_layer}_{cfg.hook_point}"


def normalize_log_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")


def log_prefix(cfg: TrainConfig, run_name: str) -> str:
    return f"{normalize_log_component(checkpoint_stem(cfg))}__{normalize_log_component(run_name)}"


def build_log_path(cfg: TrainConfig, run_name: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    return LOG_DIR / f"{log_prefix(cfg, run_name)}_{stamp}.jsonl"


def checkpoint_path(cfg: TrainConfig, suffix: str) -> Path:
    return CHECKPOINT_DIR / f"{checkpoint_stem(cfg)}_{suffix}.pt"


def resolve_resume_path(path: str | None) -> str | None:
    if path is None:
        return None
    original = Path(path)
    if original.exists():
        return str(original)
    if not original.is_absolute():
        candidate = CHECKPOINT_DIR / original.name
        if candidate.exists():
            return str(candidate)
    return str(original)


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class JsonEventLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def log(self, event: str, **payload: Any) -> None:
        record = {"event": event, "time": time.time(), **payload}
        self._fh.write(json.dumps(record, sort_keys=True, default=_json_default))
        self._fh.write("\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def iter_log_records(path: Path) -> Iterable[dict[str, Any]]:
    try:
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        yield record
            return

        if path.suffix == ".json":
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, list):
                for record in payload:
                    if isinstance(record, dict):
                        yield record
            elif isinstance(payload, dict):
                events = payload.get("events")
                if isinstance(events, list):
                    for record in events:
                        if isinstance(record, dict):
                            yield record
    except OSError:
        return


def parse_metric_bounds(payload: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    if not isinstance(payload, dict):
        return {}

    parsed: dict[str, dict[str, float]] = {}
    if payload and all(isinstance(value, dict) for value in payload.values()):
        for metric, bounds in payload.items():
            if not isinstance(bounds, dict):
                continue
            start = bounds.get("start")
            min_value = bounds.get("min")
            max_value = bounds.get("max")
            if all(isinstance(v, (int, float)) for v in (start, min_value, max_value)):
                parsed[metric] = {
                    "start": float(start),
                    "min": float(min_value),
                    "max": float(max_value),
                }
        return parsed

    for key, value in payload.items():
        if not isinstance(value, (int, float)):
            continue
        for suffix in ("_start", "_min", "_max"):
            if key.endswith(suffix):
                metric = key[: -len(suffix)]
                parsed.setdefault(metric, {})[suffix[1:]] = float(value)
                break

    return {
        metric: bounds
        for metric, bounds in parsed.items()
        if {"start", "min", "max"}.issubset(bounds)
    }


def flatten_metric_bounds(bounds: dict[str, dict[str, float]]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for metric, metric_bounds in bounds.items():
        flat[f"{metric}_start"] = float(metric_bounds["start"])
        flat[f"{metric}_min"] = float(metric_bounds["min"])
        flat[f"{metric}_max"] = float(metric_bounds["max"])
    return flat


def merge_metric_bounds(
    current: dict[str, dict[str, float]],
    incoming: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    for metric, bounds in incoming.items():
        if metric not in current:
            current[metric] = bounds.copy()
            continue
        current_bounds = current[metric]
        current_bounds["min"] = min(current_bounds["min"], bounds["min"])
        current_bounds["max"] = max(current_bounds["max"], bounds["max"])
        current_bounds["start"] = bounds["start"]
    return current


def update_metric_bounds(
    current: dict[str, dict[str, float]],
    metrics: dict[str, float],
) -> dict[str, dict[str, float]]:
    for metric, value in metrics.items():
        value = float(value)
        if metric not in current:
            current[metric] = {"start": value, "min": value, "max": value}
            continue
        current[metric]["min"] = min(current[metric]["min"], value)
        current[metric]["max"] = max(current[metric]["max"], value)
    return current


def load_metric_bounds_from_logs(cfg: TrainConfig, run_name: str) -> tuple[dict[str, dict[str, float]], int]:
    prefix = log_prefix(cfg, run_name)
    bounds: dict[str, dict[str, float]] = {}
    matched_logs = 0
    if not LOG_DIR.exists():
        return bounds, matched_logs

    for pattern in (f"{prefix}_*.jsonl", f"{prefix}_*.json"):
        for path in sorted(LOG_DIR.glob(pattern)):
            matched_logs += 1
            for record in iter_log_records(path):
                if record.get("event") != "train_log":
                    continue
                record_bounds = parse_metric_bounds(record.get("metric_bounds"))
                if record_bounds:
                    merge_metric_bounds(bounds, record_bounds)
                    continue
                metrics = {
                    metric: float(record[field])
                    for metric, field in METRIC_EVENT_FIELDS.items()
                    if isinstance(record.get(field), (int, float))
                }
                update_metric_bounds(bounds, metrics)

    return bounds, matched_logs


def metric_progress(value: float, bounds: dict[str, float], direction: str) -> float:
    start = bounds["start"]
    min_value = bounds["min"]
    max_value = bounds["max"]

    if direction == "down":
        if value <= start:
            span = start - min_value
            return (start - value) / span if span > 1e-12 else 0.0
        span = max_value - start
        return -((value - start) / span) if span > 1e-12 else -1.0

    if value >= start:
        span = max_value - start
        return (value - start) / span if span > 1e-12 else 0.0
    span = start - min_value
    return -((start - value) / span) if span > 1e-12 else -1.0


def metric_color(metric: str, value: float, bounds: dict[str, dict[str, float]]) -> str:
    metric_bounds = bounds.get(metric)
    if metric_bounds is None:
        return fmt.MUTED
    progress = metric_progress(value, metric_bounds, METRIC_DIRECTIONS[metric])
    if progress >= 0.6:
        return fmt.OK
    if progress >= 0.2:
        return fmt.WARN
    return fmt.ERR


def metric_delta_percent(metric: str, value: float, bounds: dict[str, dict[str, float]]) -> float | None:
    metric_bounds = bounds.get(metric)
    if metric_bounds is None:
        return None
    start = metric_bounds["start"]
    if abs(start) < 1e-12:
        return None
    return 100.0 * (value - start) / abs(start)


def metric_value_text(
    metric: str,
    value: float,
    bounds: dict[str, dict[str, float]],
    fmt_spec: str,
) -> str:
    color = metric_color(metric, value, bounds)
    delta_pct = metric_delta_percent(metric, value, bounds)
    value_text = f"{color}{format(value, fmt_spec)}{fmt.RESET}"
    if delta_pct is None:
        return value_text
    return f"{value_text} {fmt.MUTED}{delta_pct:+.1f}%{fmt.RESET}"


def ensure_metric_starts(
    bounds: dict[str, dict[str, float]],
    metrics: dict[str, float],
    initialized: set[str],
) -> None:
    for metric, value in metrics.items():
        value = float(value)
        if metric in initialized:
            continue
        if metric not in bounds:
            bounds[metric] = {"start": value, "min": value, "max": value}
        else:
            bounds[metric]["start"] = value
            bounds[metric]["min"] = min(bounds[metric]["min"], value)
            bounds[metric]["max"] = max(bounds[metric]["max"], value)
        initialized.add(metric)


def print_run_overview(
    cfg: TrainConfig,
    run_name: str,
    log_path: Path,
    total_steps: int,
    start_step: int,
    steps_per_buffer: int,
    aux_k_eff: int,
    resume_path: str | None,
) -> None:
    fmt.header_box("SAE training", run_name)
    fmt.section("run")
    fmt.kv("model", cfg.model_id)
    fmt.kv("hook", f"L{cfg.hook_layer} {cfg.hook_point}")
    fmt.kv("SAE", f"{cfg.d_model} -> {cfg.d_sae}  (x{cfg.expansion}, k={cfg.k})")
    fmt.kv("json log", str(log_path))
    fmt.kv("checkpoints", str(CHECKPOINT_DIR))

    fmt.section("schedule")
    fmt.kv("steps", f"{total_steps:,}")
    fmt.kv("starting step", f"{start_step:,}")
    fmt.kv("warmup", f"{cfg.warmup_steps:,} steps")
    fmt.kv("steps / refill", f"~{steps_per_buffer:,}")
    fmt.kv("logs / cycle", str(cfg.log_cycle))
    fmt.kv("save every", f"{cfg.save_every:,} steps")
    if cfg.aux_k_coeff > 0:
        fmt.kv("aux-k", f"k_aux={aux_k_eff}, coeff={cfg.aux_k_coeff}")
    else:
        fmt.kv("aux-k", "disabled")
    if resume_path is not None:
        fmt.kv("resume", resume_path)
    print()


def build_cycle_log_targets(step: int, cycle_steps: int, log_cycle: int) -> list[int]:
    if cycle_steps <= 0:
        return []
    target_count = max(1, min(log_cycle, cycle_steps))
    cycle_end = step + cycle_steps
    targets: list[int] = []
    for idx in range(1, target_count + 1):
        target = step + max(1, round(idx * cycle_steps / target_count))
        target = min(target, cycle_end)
        if not targets or target > targets[-1]:
            targets.append(target)
    if targets[-1] != cycle_end:
        targets[-1] = cycle_end
    return targets


def cycle_eta_text(steps_left: int, steps_per_sec: float) -> str:
    if steps_left <= 0 or steps_per_sec <= 0:
        return "—"
    return fmt.format_duration(steps_left / steps_per_sec)


def build_checkpoint(
    cfg: TrainConfig,
    step: int,
    raw_sae: nn.Module,
    opt: torch.optim.Optimizer,
    store,
    feature_acts: torch.Tensor,
    dead_window_steps: int,
    last_refill: int,
):
    return {
        "step": step,
        "cfg": cfg,
        "state_dict": raw_sae.state_dict(),
        "optimizer": opt.state_dict(),
        "store_state": store.state_dict(),
        "feature_acts": feature_acts.detach().cpu(),
        "dead_window_steps": dead_window_steps,
        "last_refill": last_refill,
    }


def save_checkpoint(path: str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(f"  ↳ saved {path}")


def validate_resume_config(current_cfg: TrainConfig, saved_cfg: TrainConfig | None) -> None:
    if saved_cfg is None:
        return

    critical_fields = (
        "model_id",
        "d_model",
        "expansion",
        "k",
        "hook_layer",
        "hook_point",
    )
    mismatches = [
        f"{field}: current={getattr(current_cfg, field)!r}, saved={getattr(saved_cfg, field)!r}"
        for field in critical_fields
        if getattr(current_cfg, field) != getattr(saved_cfg, field)
    ]
    if mismatches:
        raise ValueError("Resume checkpoint is incompatible:\n  " + "\n  ".join(mismatches))


def move_module(module: nn.Module, device: str) -> None:
    module.to(device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def load_tokenizer_and_model(cfg: TrainConfig):
    print(f"Loading {cfg.model_id} …")
    model_cfg = AutoConfig.from_pretrained(cfg.model_id, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"dtype": torch.bfloat16}
    if cfg.llm_load_in_8bit:
        try:
            from transformers import TorchAoConfig
            model_kwargs["quantization_config"] = TorchAoConfig(cfg.llm_quant_type)
        except Exception as exc:
            raise RuntimeError(
                "8-bit loading requires torchao via Transformers TorchAoConfig. "
                "Install torchao, or set llm_load_in_8bit=False."
            ) from exc

    try:
        model = AutoModel.from_pretrained(cfg.model_id, **model_kwargs)
    except (ValueError, KeyError):
        model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **model_kwargs)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    trim_model_for_hook_collection(model, cfg)
    move_module(model, "cpu")
    return model_cfg, tokenizer, model


# ──────────────────────────────────────────────
# Sparse Autoencoder
# ──────────────────────────────────────────────

class SparseAutoencoder(nn.Module):
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        d_sae = cfg.d_sae

        self.W_dec = nn.Parameter(torch.empty(d_sae, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_model))

        nn.init.kaiming_uniform_(self.W_dec)
        self.normalize_decoder()
        # tie encoder to decoder transpose at init
        self.W_enc = nn.Parameter(self.W_dec.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(d_sae))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def activate(self, pre: torch.Tensor) -> torch.Tensor:
        topk_vals, topk_idx = pre.topk(self.cfg.k, dim=-1)
        acts = torch.zeros_like(pre)
        acts.scatter_(-1, topk_idx, F.relu(topk_vals))
        return acts

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        pre = self.encode(x)
        acts = self.activate(pre)
        x_hat = self.decode(acts)
        return x_hat, acts, pre

    @torch.no_grad()
    def normalize_decoder(self):
        norms = self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1.0)
        self.W_dec.div_(norms)

    @torch.no_grad()
    def remove_parallel_grads(self):
        if self.W_dec.grad is None:
            return
        proj = (self.W_dec.grad * self.W_dec).sum(-1, keepdim=True) * self.W_dec
        self.W_dec.grad.sub_(proj)


# ──────────────────────────────────────────────
# Model helpers
# ──────────────────────────────────────────────

def find_layers(model) -> nn.ModuleList:
    """Auto-detect the block list inside the model."""
    for path in [
        "model.layers",               # standard CausalLM
        "model.model.layers",         # double-wrapped
        "model.text_model.layers",    # VLM pattern
        "language_model.layers",      # direct language-model wrapper
        "language_model.model.layers",
    ]:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            if isinstance(obj, nn.ModuleList) and len(obj) > 0:
                print(f"  layers found at: {path} ({len(obj)} layers)")
                return obj
        except AttributeError:
            continue
    raise RuntimeError(
        f"Cannot locate layer list. model type={type(model).__name__}, "
        f"children={[n for n, _ in model.named_children()]}"
    )


def get_hook_target(
    layer: nn.Module,
    hook_point: str,
    layer_idx: int,
    full_attn_layers: frozenset[int] = FULL_ATTN_LAYERS,
):
    if hook_point == "resid_post":
        return layer
    elif hook_point == "mlp_out":
        for name in ("feed_forward", "mlp"):
            if hasattr(layer, name):
                return getattr(layer, name)
        raise AttributeError(
            f"Layer {layer_idx}: no feed_forward/mlp among "
            f"{[n for n, _ in layer.named_children()]}"
        )
    elif hook_point == "attn_out":
        if layer_idx not in full_attn_layers:
            raise ValueError(
                f"Layer {layer_idx} is linear_attention — no full attention. "
                f"Full-attn layers: {sorted(full_attn_layers)}"
            )
        for name in ("self_attn", "attention"):
            if hasattr(layer, name):
                return getattr(layer, name)
        raise AttributeError(
            f"Layer {layer_idx}: no self_attn/attention among "
            f"{[n for n, _ in layer.named_children()]}"
        )
    raise ValueError(f"Unknown hook_point: {hook_point}")


def trim_model_for_hook_collection(model, cfg: TrainConfig) -> None:
    layers = find_layers(model)
    orig_n_layers = len(layers)
    keep_layers = cfg.hook_layer + 1
    if keep_layers < orig_n_layers:
        del layers[keep_layers:]
        print(f"  trimmed layers: keeping 0..{cfg.hook_layer} ({keep_layers}/{orig_n_layers})")

    model_cfg = getattr(model, "config", None)
    text_cfg = resolve_text_config(model_cfg) if model_cfg is not None else None
    for cfg_obj in (model_cfg, text_cfg):
        if cfg_obj is None:
            continue
        if hasattr(cfg_obj, "num_hidden_layers"):
            cfg_obj.num_hidden_layers = keep_layers
        if hasattr(cfg_obj, "layer_types") and getattr(cfg_obj, "layer_types", None):
            cfg_obj.layer_types = list(cfg_obj.layer_types[:keep_layers])

    for attr in ("visual", "vision_model", "vision_tower"):
        if hasattr(model, attr):
            setattr(model, attr, None)

    if hasattr(model, "lm_head"):
        model.lm_head = nn.Identity()


# ──────────────────────────────────────────────
# Activation store  (dataset → LLM → buffer → SAE)
# ──────────────────────────────────────────────

class ActivationStore:
    def __init__(self, model, tokenizer, cfg: TrainConfig, plan: dict[str, int | float], full_attn_layers: frozenset[int]):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.plan = plan
        self.full_attn_layers = full_attn_layers

        self.capacity: int = int(plan["target_size"])
        self.buffer = torch.empty((self.capacity, cfg.d_model), device=cfg.device, dtype=torch.float32)
        self.buffer.zero_()
        self.fill_ptr: int = 0
        self.train_ptr: int = 0
        self.num_buffered: int = 0
        self.perm: torch.Tensor | None = None
        self.tokens_seen: int = 0          # non-padding tokens fed to LLM
        self.refill_count: int = 0         # incremented each buffer refill
        self.activation_bytes: int = int(plan["activation_bytes"])
        self._prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sae-tokenize")

        # Dataset (loaded once, iterated cyclically)
        print(f"Loading dataset {cfg.dataset_name} …")
        self.dataset = load_dataset(cfg.dataset_name, split=cfg.dataset_split)
        self.data_idx = 0
        print(f"  {len(self.dataset):,} examples")

        # Hook
        self._current_mask: torch.Tensor | None = None
        layers = find_layers(model)
        target = get_hook_target(
            layers[cfg.hook_layer],
            cfg.hook_point,
            cfg.hook_layer,
            full_attn_layers=self.full_attn_layers,
        )
        self._handle = target.register_forward_hook(self._hook_fn)

    # ── hook ─────────────────────────────────

    def _hook_fn(self, _module, _input, output):
        remaining = self.capacity - self.fill_ptr
        if remaining <= 0:
            return

        h = output[0] if isinstance(output, tuple) else output
        if self._current_mask is not None:
            h = h[self._current_mask.bool()]          # drop padding positions
        else:
            h = h.reshape(-1, self.cfg.d_model)
        if h.numel() == 0:
            return

        h = h.detach().to(self.cfg.device, dtype=torch.float32)
        take = min(remaining, h.shape[0])
        self.buffer[self.fill_ptr : self.fill_ptr + take].copy_(h[:take])
        self.fill_ptr += take

    # ── data helpers ─────────────────────────

    def _next_texts(self) -> list[str]:
        texts = []
        for _ in range(self.cfg.model_batch_size):
            if self.data_idx >= len(self.dataset):
                self.data_idx = 0
            texts.append(self.dataset[self.data_idx][self.cfg.text_column])
            self.data_idx += 1
        return texts

    def _tokenize_texts(self, texts: list[str]):
        cpu_tokens = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=self.cfg.max_seq_len,
            padding=True,
        )
        for key, value in cpu_tokens.items():
            if isinstance(value, torch.Tensor):
                cpu_tokens[key] = value.pin_memory()
        return cpu_tokens

    def _render_refill_progress(self, done: int, total: int, t0: float) -> None:
        elapsed = max(time.time() - t0, 1e-6)
        shown = min(done, total)
        rate = done / elapsed
        eta = (total - shown) / rate if rate > 0 else 0.0
        print(
            f"\r\033[K{fmt.HEADER}{fmt.BOLD}── cycle collect {self.refill_count + 1}{fmt.RESET} "
            f"{fmt.bar(shown, total, 24)} "
            f"{shown:>8,}/{total:,} acts  "
            f"{fmt.MUTED}{rate:>8,.0f} act/s  "
            f"elapsed {fmt.format_duration(elapsed)}  "
            f"eta {fmt.format_duration(eta)}  "
            f"{human_bytes(shown * self.activation_bytes)}{fmt.RESET}\033[K",
            end="",
            flush=True,
        )

    # ── refill buffer ────────────────────────

    @torch.inference_mode()
    def refill(self):
        self.zero_buffer()
        refill_t0 = time.time()

        future: Future | None = self._prefetch_pool.submit(self._tokenize_texts, self._next_texts())

        while self.fill_ptr < self.capacity:
            cpu_tokens = future.result()

            if self.fill_ptr < self.capacity:
                future = self._prefetch_pool.submit(self._tokenize_texts, self._next_texts())
            else:
                future = None

            tokens = {
                key: value.to(self.cfg.device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                for key, value in cpu_tokens.items()
            }

            self._current_mask = tokens["attention_mask"]
            self.model(**tokens)
            self._current_mask = None

            self.tokens_seen += tokens["attention_mask"].sum().item()
            self._render_refill_progress(self.fill_ptr, self.capacity, refill_t0)

        print()

        self.num_buffered = self.fill_ptr
        self.train_ptr = 0
        self.perm = torch.randperm(self.num_buffered, device=self.buffer.device)
        self.refill_count += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elapsed = time.time() - refill_t0
        return {
            "elapsed_s": elapsed,
            "acts": self.num_buffered,
            "act_rate": self.num_buffered / max(elapsed, 1e-6),
            "llm_tokens_seen": self.tokens_seen,
            "refill": self.refill_count,
        }

    # ── get batch ────────────────────────────

    def next_batch(self) -> torch.Tensor:
        bs = self.cfg.sae_batch_size
        if not self.has_next_batch():
            raise RuntimeError("Activation buffer exhausted; refill before requesting the next batch.")
        batch_idx = self.perm[self.train_ptr : self.train_ptr + bs]
        self.train_ptr += bs
        return self.buffer.index_select(0, batch_idx)

    def has_next_batch(self) -> bool:
        return self.perm is not None and self.train_ptr + self.cfg.sae_batch_size <= self.num_buffered

    def steps_available(self) -> int:
        return self.num_buffered // self.cfg.sae_batch_size

    def zero_buffer(self) -> None:
        if self.num_buffered > 0:
            self.buffer[: self.num_buffered].zero_()
        self.fill_ptr = 0
        self.train_ptr = 0
        self.num_buffered = 0
        self.perm = None

    def state_dict(self) -> dict[str, int]:
        return {
            "data_idx": self.data_idx,
            "tokens_seen": self.tokens_seen,
            "refill_count": self.refill_count,
        }

    def load_state_dict(self, state: dict | None) -> None:
        if not state:
            return
        self.zero_buffer()
        self.data_idx = int(state.get("data_idx", self.data_idx))
        self.tokens_seen = int(state.get("tokens_seen", self.tokens_seen))
        self.refill_count = int(state.get("refill_count", self.refill_count))

    def close(self):
        if self._handle:
            self._handle.remove()
        self._prefetch_pool.shutdown(wait=False, cancel_futures=True)


# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────

def train(cfg: TrainConfig):
    # ── wandb ────────────────────────────────
    run_name = cfg.wandb_name or (
        f"L{cfg.hook_layer}_{cfg.hook_point}_x{cfg.expansion}_k{cfg.k}"
    )
    cfg.resume_from = resolve_resume_path(cfg.resume_from)
    log_path = build_log_path(cfg, run_name)
    json_logger = JsonEventLogger(log_path)
    wandb.init(
        project=cfg.wandb_project,
        name=run_name,
        config={**asdict(cfg), "d_sae": cfg.d_sae},
    )

    store = None
    current_step = 0
    raw_sae = None
    opt = None
    feature_acts = None
    dead_window_steps = 0
    last_refill = 0
    history_bounds, history_log_count = load_metric_bounds_from_logs(cfg, run_name)
    metric_bounds = {metric: bounds.copy() for metric, bounds in history_bounds.items()}
    metric_start_initialized = set(metric_bounds) if cfg.resume_from is not None else set()
    del history_bounds
    gc.collect()

    def enter_collection_phase(model, sae, optimizer):
        move_module(sae, "cpu")
        optimizer_to_device(optimizer, "cpu")
        clear_cuda_memory()
        move_module(model, cfg.device)

    def enter_training_phase(model, sae, optimizer):
        move_module(model, "cpu")
        clear_cuda_memory()
        move_module(sae, cfg.device)
        optimizer_to_device(optimizer, cfg.device)

    try:
        # ── model config / planning ──────────────────
        if not cfg.device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("This trainer now expects a CUDA device for the VRAM activation buffer.")

        model_cfg = AutoConfig.from_pretrained(cfg.model_id, trust_remote_code=True)
        text_cfg = resolve_text_config(model_cfg)
        model_d_model = int(getattr(text_cfg, "hidden_size", cfg.d_model))
        if model_d_model != cfg.d_model:
            print(f"  hidden_size: {cfg.d_model} → {model_d_model} (from model config)")
            cfg.d_model = model_d_model

        memory_plan = estimate_memory_plan(model_cfg, cfg)
        print_memory_plan(memory_plan, cfg)
        json_logger.log("memory_plan", plan=memory_plan)

        full_attn_layers = full_attn_layers_from_config(model_cfg)

        # ── model / tokenizer ────────────────────────
        _loaded_cfg, tokenizer, model = load_tokenizer_and_model(cfg)
        runtime_llm_bytes = calibrate_collection_llm_bytes(model, cfg)
        apply_runtime_memory_calibration(memory_plan, cfg, runtime_llm_bytes)
        print_runtime_calibration(memory_plan)
        json_logger.log("runtime_calibration", plan=memory_plan)

        # ── SAE ──────────────────────────────────
        raw_sae = SparseAutoencoder(cfg).to("cpu")
        n_params = sum(p.numel() for p in raw_sae.parameters())
        print(f"SAE: {cfg.d_model} → {cfg.d_sae}  (expansion={cfg.expansion}, k={cfg.k})")
        print(f"  params: {n_params:,}  ({n_params*4/1e6:.0f} MB float32)")

        # ── optimizer ────────────────────────────
        opt = torch.optim.Adam(raw_sae.parameters(), lr=cfg.lr, betas=(0.9, 0.999))

        # ── activation store ─────────────────────
        store = ActivationStore(model, tokenizer, cfg, memory_plan, full_attn_layers)

        # ── dead-feature tracker ─────────────────
        d_sae = cfg.d_sae
        feature_acts = torch.zeros(d_sae, device=cfg.device)
        dead_window_steps = 0
        aux_k_eff = cfg.aux_k or cfg.k        # 0 → same as k
        start_step = 0

        json_logger.log(
            "run_start",
            cfg={**asdict(cfg), "d_sae": cfg.d_sae},
            run_name=run_name,
            log_path=log_path,
            history_logs=history_log_count,
            history_metric_bounds=flatten_metric_bounds(metric_bounds),
        )

        if cfg.resume_from is not None:
            print(f"Resuming from {cfg.resume_from} …")
            ckpt = safe_torch_load(cfg.resume_from, map_location="cpu")
            validate_resume_config(cfg, ckpt.get("cfg"))
            raw_sae.load_state_dict(ckpt["state_dict"])
            if "optimizer" in ckpt:
                opt.load_state_dict(ckpt["optimizer"])
                optimizer_to_device(opt, cfg.device)
            store.load_state_dict(ckpt.get("store_state"))
            saved_feature_acts = ckpt.get("feature_acts")
            if isinstance(saved_feature_acts, torch.Tensor):
                feature_acts.copy_(saved_feature_acts.to(cfg.device))
            dead_window_steps = int(ckpt.get("dead_window_steps", dead_window_steps))
            last_refill = int(ckpt.get("last_refill", store.refill_count))
            start_step = int(ckpt.get("step", 0))
            print(f"  resume step: {start_step:,}")

        sae = raw_sae
        if cfg.compile_sae:
            print(f"  {fmt.WARN}torch.compile disabled for CPU/GPU phase swapping{fmt.RESET}")
        else:
            print("  torch.compile disabled")

        step = start_step

        steps_per_buffer = max(1, store.capacity // cfg.sae_batch_size)
        total_steps = cfg.total_tokens // cfg.sae_batch_size
        print_run_overview(
            cfg,
            run_name,
            log_path,
            total_steps,
            start_step,
            steps_per_buffer,
            aux_k_eff,
            cfg.resume_from,
        )

        acc_recon = acc_aux = acc_ev = acc_cos = 0.0
        acc_count = 0
        t0 = time.time()
        last_log_time = t0

        while step < total_steps:
            remaining_steps = total_steps - step
            cycle_steps = min(steps_per_buffer, remaining_steps)
            cycle_log_targets = build_cycle_log_targets(step, cycle_steps, cfg.log_cycle)
            cycle_log_idx = 0
            json_logger.log(
                "refill_start",
                refill=store.refill_count + 1,
                steps_remaining=remaining_steps,
                buffer_target=store.capacity,
            )
            enter_collection_phase(model, raw_sae, opt)
            refill_stats = store.refill()
            last_refill = store.refill_count
            json_logger.log("refill_complete", **refill_stats)

            fmt.kv("collection time", fmt.format_duration(refill_stats["elapsed_s"]))
            enter_training_phase(model, raw_sae, opt)

            while step < total_steps and store.has_next_batch():
                current_step = step + 1
                if current_step <= cfg.warmup_steps:
                    lr = cfg.lr * (current_step / cfg.warmup_steps)
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                elif current_step == cfg.warmup_steps + 1:
                    for pg in opt.param_groups:
                        pg["lr"] = cfg.lr

                x = store.next_batch()
                x_hat, acts, pre = sae(x)

                recon_loss = (x - x_hat).pow(2).sum(-1).mean()

                aux_loss_val = 0.0
                if cfg.aux_k_coeff > 0 and dead_window_steps > 0:
                    with torch.no_grad():
                        dead_mask = (feature_acts == 0)
                        n_dead = dead_mask.sum().item()
                    if n_dead > 0:
                        k_aux = min(aux_k_eff, n_dead)
                        aux_pre = pre.clone()
                        aux_pre[:, ~dead_mask] = -1e30
                        aux_pre[acts > 0] = -1e30
                        aux_topk_vals, aux_topk_idx = aux_pre.topk(k_aux, dim=-1)
                        aux_acts = torch.zeros_like(pre)
                        aux_acts.scatter_(-1, aux_topk_idx, F.relu(aux_topk_vals))
                        residual = (x - x_hat).detach()
                        aux_recon = aux_acts @ raw_sae.W_dec
                        aux_loss = (residual - aux_recon).pow(2).sum(-1).mean()
                        aux_loss_val = aux_loss.item()
                        total_loss = recon_loss + cfg.aux_k_coeff * aux_loss
                    else:
                        total_loss = recon_loss
                else:
                    total_loss = recon_loss

                opt.zero_grad(set_to_none=True)
                total_loss.backward()

                raw_sae.remove_parallel_grads()
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_sae.parameters(), 1.0).item()
                opt.step()
                raw_sae.normalize_decoder()

                with torch.no_grad():
                    loss_val = recon_loss.item()
                    x_var = (x - x.mean(0)).pow(2).sum(-1).mean().item()
                    ev = 1.0 - loss_val / (x_var + 1e-8)
                    cos = F.cosine_similarity(x, x_hat, dim=-1).mean().item()

                    feature_acts += (acts > 0).float().sum(0)
                    dead_window_steps += 1

                acc_recon += loss_val
                acc_aux += aux_loss_val
                acc_ev += ev
                acc_cos += cos
                acc_count += 1
                step = current_step

                should_log = cycle_log_idx < len(cycle_log_targets) and step >= cycle_log_targets[cycle_log_idx]
                if should_log:
                    n = max(acc_count, 1)
                    now = time.time()
                    elapsed = now - t0
                    completed_steps = max(step - start_step, 1)
                    steps_s = completed_steps / elapsed
                    toks_s = steps_s * cfg.sae_batch_size
                    interval_iter_s = (now - last_log_time) / n
                    last_log_time = now

                    acc_recon_print = acc_recon
                    acc_aux_print = acc_aux
                    acc_ev_print = acc_ev
                    acc_cos_print = acc_cos

                    loss_val_avg = acc_recon_print / n
                    aux_val_avg = acc_aux_print / n
                    ev_val = acc_ev_print / n
                    cos_val = acc_cos_print / n

                    metrics_for_bounds = {
                        "loss": loss_val_avg,
                        "ev": ev_val,
                        "cos": cos_val,
                        "gnorm": grad_norm,
                    }
                    if cfg.aux_k_coeff > 0:
                        metrics_for_bounds["aux"] = aux_val_avg

                    log_dict = {
                        "train/recon_loss":      acc_recon / n,
                        "train/aux_loss":        acc_aux / n,
                        "train/explained_var":   acc_ev / n,
                        "train/cos_sim":         acc_cos / n,
                        "train/grad_norm":       grad_norm,
                        "train/lr":              opt.param_groups[0]["lr"],
                        "perf/steps_per_sec":    steps_s,
                        "perf/tokens_per_sec":   toks_s,
                        "perf/llm_tokens_seen":  store.tokens_seen,
                        "progress/step":         step,
                        "progress/tokens":       step * cfg.sae_batch_size,
                        "progress/pct":          100 * step / total_steps,
                    }

                    with torch.no_grad():
                        dec_norms = raw_sae.W_dec.norm(dim=-1)
                        log_dict["weights/dec_norm_mean"] = dec_norms.mean().item()
                        log_dict["weights/dec_norm_max"]  = dec_norms.max().item()
                        log_dict["weights/enc_norm_mean"] = raw_sae.W_enc.norm(dim=0).mean().item()
                    metrics_for_bounds["enc"] = log_dict["weights/enc_norm_mean"]
                    ensure_metric_starts(metric_bounds, metrics_for_bounds, metric_start_initialized)
                    update_metric_bounds(metric_bounds, metrics_for_bounds)

                    wandb.log(log_dict, step=step)
                    enc_nm = log_dict["weights/enc_norm_mean"]
                    eta_s = (total_steps - step) / steps_s if steps_s > 0 else 0.0
                    cycle_steps_left = min(store.steps_available(), total_steps - step)
                    cycle_eta_s = cycle_steps_left / steps_s if steps_s > 0 else 0.0

                    json_logger.log(
                        "train_log",
                        step=step,
                        elapsed_s=elapsed,
                        iter_s=interval_iter_s,
                        eta_s=eta_s,
                        cycle_eta_s=cycle_eta_s,
                        steps_per_sec=steps_s,
                        tokens_per_sec=steps_s * cfg.sae_batch_size,
                        llm_tokens_seen=store.tokens_seen,
                        recon_loss=loss_val_avg,
                        aux_loss=aux_val_avg,
                        explained_var=ev_val,
                        cos_sim=cos_val,
                        grad_norm=grad_norm,
                        enc_norm=enc_nm,
                        metric_bounds=flatten_metric_bounds(metric_bounds),
                    )

                    aux_str = ""
                    if cfg.aux_k_coeff > 0:
                        aux_str = f"aux {metric_value_text('aux', aux_val_avg, metric_bounds, '.4f')} | "
                    print(
                        f"step {step:7d}/{total_steps}  "
                        f"{fmt.MUTED}{100 * step / total_steps:5.1f}%{fmt.RESET} | "
                        f"  loss {metric_value_text('loss', loss_val_avg, metric_bounds, '.4f')} | "
                        f"{aux_str}"
                        f"EV {metric_value_text('ev', ev_val, metric_bounds, '+.3f')} | "
                        f"cos {metric_value_text('cos', cos_val, metric_bounds, '.3f')} | "
                        f"gnorm {metric_value_text('gnorm', grad_norm, metric_bounds, '.2f')} | "
                        f"enc {metric_value_text('enc', enc_nm, metric_bounds, '.2f')}"
                    )
                    acc_recon = acc_aux = acc_ev = acc_cos = 0.0
                    acc_count = 0
                    cycle_log_idx += 1

                if step % cfg.hist_every == 0:
                    with torch.no_grad():
                        if dead_window_steps > 0:
                            freq = feature_acts / (dead_window_steps * cfg.sae_batch_size)
                            log_freq = torch.log10(freq.clamp(min=1e-8)).cpu().numpy()
                            wandb.log({
                                "histograms/log10_feature_freq": wandb.Histogram(log_freq),
                            }, step=step)

                if step % cfg.save_every == 0:
                    ckpt_path = checkpoint_path(cfg, f"step{step}")
                    save_checkpoint(
                        str(ckpt_path),
                        build_checkpoint(
                            cfg,
                            step,
                            raw_sae,
                            opt,
                            store,
                            feature_acts,
                            dead_window_steps,
                            last_refill,
                        ),
                    )
                    json_logger.log("checkpoint_saved", step=step, path=ckpt_path)

            if dead_window_steps > 0:
                with torch.no_grad():
                    total_samples = dead_window_steps * cfg.sae_batch_size
                    freq = feature_acts / total_samples
                    dead_frac = (feature_acts == 0).float().mean().item()
                    ultra_low = (freq < 1e-5).float().mean().item()

                    wandb.log({
                        "features/dead_frac":      dead_frac,
                        "features/ultra_low_frac": ultra_low,
                        "features/mean_freq":      freq.mean().item(),
                        "features/median_freq":    freq.median().item(),
                    }, step=step)

                    G = fmt.OK
                    R = fmt.ERR
                    Y = fmt.WARN
                    RST = fmt.RESET
                    dc = G if dead_frac < 0.1 else (R if dead_frac > 0.5 else Y)
                    uc = G if ultra_low < 0.2 else (R if ultra_low > 0.7 else Y)
                    print(
                        f"  ↳ dead: {dc}{dead_frac:.1%}{RST} | "
                        f"ultra-low: {uc}{ultra_low:.1%}{RST} | "
                        f"(window: {dead_window_steps} steps)"
                    )
                    json_logger.log(
                        "feature_window",
                        step=step,
                        dead_frac=dead_frac,
                        ultra_low_frac=ultra_low,
                        mean_freq=freq.mean().item(),
                        median_freq=freq.median().item(),
                        window_steps=dead_window_steps,
                    )

            feature_acts.zero_()
            dead_window_steps = 0
            store.zero_buffer()

        final_path = checkpoint_path(cfg, "final")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "step": total_steps,
            "cfg": cfg,
            "state_dict": raw_sae.state_dict(),
        }, final_path)

        elapsed = time.time() - t0
        print(f"\nDone - {total_steps:,} steps in {elapsed/60:.1f} min")
        print(f"  LLM tokens seen: {store.tokens_seen:,}")
        print(f"  Saved: {final_path}")
        json_logger.log(
            "run_complete",
            step=total_steps,
            elapsed_s=elapsed,
            llm_tokens_seen=store.tokens_seen,
            final_path=final_path,
            metric_bounds=flatten_metric_bounds(metric_bounds),
        )
    except KeyboardInterrupt:
        if raw_sae is not None and opt is not None and store is not None and feature_acts is not None:
            interrupt_path = checkpoint_path(cfg, f"interrupt_step{current_step}")
            save_checkpoint(
                str(interrupt_path),
                build_checkpoint(
                    cfg,
                    current_step,
                    raw_sae,
                    opt,
                    store,
                    feature_acts,
                    dead_window_steps,
                    last_refill,
                ),
            )
            json_logger.log("run_interrupted", step=current_step, path=interrupt_path)
            print(f"\nInterrupted at step {current_step:,}. Resume with resume_from={interrupt_path!r}")
        else:
            print("\nInterrupted before trainer state was ready.")
    finally:
        if store is not None:
            store.close()
        json_logger.close()
        wandb.finish()


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    cfg = TrainConfig(
        # Model
        model_id="Qwen/Qwen3.5-9B",#"Qwen/Qwen3.5-0.8B",

        # SAE
        d_model=D_MODEL,
        expansion=8, # h_size - 4096 so 32k
        k=32,

        # Hook
        hook_layer= 16,# 12,               # DeltaNet block — resid_post is fine
        hook_point="resid_post",

        # Training
        lr=3e-4,
        warmup_steps=1000,
        sae_batch_size=4096,
        total_tokens=64_000_000,
        resume_from="checkpoints/Qwen3.5-9B_sae_L16_resid_post_interrupt_step8479.pt",
        llm_load_in_8bit=True,
        llm_quant_type="int8_weight_only",

        # Collection
        #model_batch_size=32,
        model_batch_size=8, # 4
        #max_seq_len=512,
        max_seq_len=2048,
        buffer_size=1_048_576, #524_288, #1_048_576, # either that or whathever you can fit

        # Dataset
        dataset_name="timaeus/dsir-pile-1m-2",#"jannikbrinkmann/pile-100k",
        text_column='contents',#"text",

        # Logging
        wandb_project="sae-qwen35-9b",
        log_cycle=4,
        hist_every=500,
        save_every=5000,

        # Perf
        compile_sae=True,

    )
    train(cfg)