"""
SAE feature inspector — visualise which latent features fire for each token.

Usage:
    uv run python infer_sae.py -c sae_L12_resid_post_final.pt -p "The capital of France is"
    uv run python infer_sae.py -c sae_L12_resid_post_final.pt -p "The capital of France is" -l features.log
    uv run python infer_sae.py -c sae_L12_resid_post_final.pt -p "The capital of France is" -k 5
"""

import argparse
import re
import sys
from datetime import datetime

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

import cli_formatting as fmt

from train_sae import (
    TrainConfig,
    SparseAutoencoder,
    find_layers,
    get_hook_target,
)


# ──────────────────────────────────────────────
# ANSI helpers
# ──────────────────────────────────────────────

class C:
    RESET   = fmt.RESET
    BOLD    = fmt.BOLD
    DIM     = fmt.DIM
    HEADER  = fmt.HEADER
    TOKEN   = fmt.TOKEN
    ACT_HI  = fmt.ACT_HI
    ACT_MED = fmt.ACT_MED
    ACT_LO  = fmt.ACT_LO


def _act_color(value: float, max_val: float) -> str:
    return fmt.act_color(value, max_val)


def _bar(value: float, max_val: float, width: int = 15) -> str:
    if max_val <= 0:
        return " " * width
    filled = min(int(round(value / max_val * width)), width)
    return "█" * filled + "░" * (width - filled)


def _strip_ansi(text: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", text)


# ──────────────────────────────────────────────
# Loading
# ──────────────────────────────────────────────

def load_sae(path: str, device: str = "cuda"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg: TrainConfig = ckpt["cfg"]
    sae = SparseAutoencoder(cfg)
    sae.load_state_dict(ckpt["state_dict"])
    sae.to(device).eval()
    return sae, cfg


def load_model(model_id: str, device: str = "cuda", load_in_8bit: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "device_map": device,
        "dtype": torch.bfloat16,
    }
    if load_in_8bit:
        try:
            from transformers import TorchAoConfig
            model_kwargs["quantization_config"] = TorchAoConfig("int8_weight_only")
        except Exception as exc:
            raise RuntimeError(
                "8-bit loading requires torchao via Transformers TorchAoConfig. "
                "Install torchao, or call load_model(..., load_in_8bit=False)."
            ) from exc

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, **model_kwargs,
        )
    except (ValueError, KeyError):
        from transformers import AutoModel
        model = AutoModel.from_pretrained(
            model_id, **model_kwargs,
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


# ──────────────────────────────────────────────
# Analysis
# ──────────────────────────────────────────────

@torch.no_grad()
def analyze_prompt(
    prompt: str,
    model,
    tokenizer,
    sae: SparseAutoencoder,
    cfg: TrainConfig,
    device: str = "cuda",
):
    """Return ``(token_strings, token_ids, per_token_results)``."""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    token_ids = inputs.input_ids[0]
    tokens = [tokenizer.decode(tid) for tid in token_ids]

    collected: list[torch.Tensor] = []

    def hook_fn(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        collected.append(h[0].detach().float())       # [seq, d_model]

    layers = find_layers(model)
    target = get_hook_target(layers[cfg.hook_layer], cfg.hook_point, cfg.hook_layer)
    handle = target.register_forward_hook(hook_fn)

    model(**inputs)
    handle.remove()

    activations = collected[0]                          # [seq, d_model]
    x_hat, acts, _pre = sae(activations)

    recon_loss = (activations - x_hat).pow(2).sum(-1)   # per token
    cos_sim = F.cosine_similarity(activations, x_hat, dim=-1)

    results = []
    for i in range(len(tokens)):
        mask = acts[i] > 0
        idx  = mask.nonzero(as_tuple=True)[0]
        vals = acts[i][idx]
        order = vals.argsort(descending=True)
        results.append({
            "indices":    idx[order].cpu(),
            "values":     vals[order].cpu(),
            "l0":         mask.sum().item(),
            "recon_loss": recon_loss[i].item(),
            "cos_sim":    cos_sim[i].item(),
        })

    return tokens, token_ids.cpu(), results


# ──────────────────────────────────────────────
# Display
# ──────────────────────────────────────────────

def format_results(
    tokens: list[str],
    token_ids: torch.Tensor,
    results: list[dict],
    cfg: TrainConfig,
    prompt: str,
    top_k: int = 10,
) -> str:
    lines: list[str] = []

    # header
    lines.append("")
    lines.append(f"{C.HEADER}{'═' * 70}{C.RESET}")
    lines.append(f"{C.HEADER}  SAE Feature Analysis{C.RESET}")
    lines.append(f"{C.HEADER}{'═' * 70}{C.RESET}")
    lines.append(
        f"  {C.DIM}layer {cfg.hook_layer} · {cfg.hook_point} · "
        f"d_sae={cfg.d_sae:,} · k={cfg.k}{C.RESET}"
    )
    lines.append(f"  {C.DIM}prompt ({len(tokens)} tokens): {prompt[:80]}{C.RESET}")
    lines.append("")

    # summary
    avg_l0   = sum(r["l0"]         for r in results) / len(results)
    avg_cos  = sum(r["cos_sim"]    for r in results) / len(results)
    avg_loss = sum(r["recon_loss"] for r in results) / len(results)
    lines.append(f"  {C.BOLD}Summary{C.RESET}")
    lines.append(f"  avg L0           {avg_l0:.1f} / {cfg.k}")
    lines.append(f"  avg cos sim      {avg_cos:.4f}")
    lines.append(f"  avg recon loss   {avg_loss:.4f}")
    lines.append("")

    # global max for bar scaling
    global_max = max(
        (r["values"][0].item() if len(r["values"]) > 0 else 0) for r in results
    )

    # per-token
    lines.append(f"  {C.BOLD}Per-token features{C.RESET}  (top {top_k})")
    lines.append(f"  {C.DIM}{'─' * 66}{C.RESET}")

    for i, (tok, tid, res) in enumerate(zip(tokens, token_ids, results)):
        tok_disp = fmt.pad_display(fmt.fit_display(repr(tok)[1:-1], 20), 20)

        lines.append(
            f"\n  {C.TOKEN}[{i:3d}]{C.RESET} "
            f"{C.BOLD}{tok_disp}{C.RESET} "
            f"{C.DIM}id={tid.item():<6d}{C.RESET}  "
            f"L0={res['l0']:3.0f}  "
            f"cos={res['cos_sim']:.3f}  "
            f"loss={res['recon_loss']:.3f}"
        )

        n_show = min(top_k, len(res["indices"]))
        for j in range(n_show):
            feat_idx = res["indices"][j].item()
            feat_val = res["values"][j].item()
            color = _act_color(feat_val, global_max)
            lines.append(
                f"        {color}feat {feat_idx:>6d}  "
                f"{_bar(feat_val, global_max)}  "
                f"{feat_val:8.3f}{C.RESET}"
            )

        remaining = len(res["indices"]) - top_k
        if remaining > 0:
            lines.append(f"        {C.DIM}… +{remaining} more{C.RESET}")

    lines.append(f"\n  {C.DIM}{'─' * 66}{C.RESET}")
    lines.append("")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Inspect SAE features for a given prompt",
    )
    ap.add_argument("--checkpoint", "-c", required=True,
                    help="SAE checkpoint (.pt)")
    ap.add_argument("--prompt", "-p", required=True,
                    help="Text prompt to analyze")
    ap.add_argument("--log", "-l", default=None,
                    help="Save plain-text results to this file")
    ap.add_argument("--top-k", "-k", type=int, default=10,
                    help="Features shown per token (default: 10)")
    ap.add_argument("--device", "-d", default="cuda")
    args = ap.parse_args()

    # load
    print(f"\n  Loading SAE from {args.checkpoint} …")
    sae, cfg = load_sae(args.checkpoint, args.device)
    print(f"  SAE: {cfg.d_model} → {cfg.d_sae}  (k={cfg.k})")

    print(f"  Loading {cfg.model_id} …")
    model, tokenizer = load_model(cfg.model_id, args.device)

    # analyze
    print(f"  Analyzing …")
    tokens, token_ids, results = analyze_prompt(
        args.prompt, model, tokenizer, sae, cfg, device=args.device,
    )

    # display
    output = format_results(
        tokens, token_ids, results, cfg,
        prompt=args.prompt, top_k=args.top_k,
    )
    print(output)

    # log file
    if args.log:
        header = (
            f"SAE Feature Analysis Log\n"
            f"{'=' * 50}\n"
            f"Date       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Checkpoint : {args.checkpoint}\n"
            f"Model      : {cfg.model_id}\n"
            f"Prompt     : {args.prompt}\n"
            f"Layer      : {cfg.hook_layer} ({cfg.hook_point})\n"
            f"d_sae      : {cfg.d_sae}\n"
            f"k          : {cfg.k}\n"
            f"{'=' * 50}\n\n"
        )
        with open(args.log, "w") as f:
            f.write(header + _strip_ansi(output))
        print(f"  Log saved → {args.log}\n")


if __name__ == "__main__":
    main()
