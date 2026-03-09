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

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, asdict
from typing import Literal

import wandb
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# TF32 on Ampere+ — ~2-3× faster float32 matmuls, negligible precision loss
torch.set_float32_matmul_precision("high")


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
    log_every: int = 50
    hist_every: int = 500            # feature-frequency histogram interval
    save_every: int = 5000

    # ── Performance ──────────────────────────
    device: str = "cuda"
    compile_sae: bool = True



    @property
    def d_sae(self) -> int:
        return self.d_model * self.expansion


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


def get_hook_target(layer: nn.Module, hook_point: str, layer_idx: int):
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
        if layer_idx not in FULL_ATTN_LAYERS:
            raise ValueError(
                f"Layer {layer_idx} is linear_attention — no full attention. "
                f"Full-attn layers: {sorted(FULL_ATTN_LAYERS)}"
            )
        for name in ("self_attn", "attention"):
            if hasattr(layer, name):
                return getattr(layer, name)
        raise AttributeError(
            f"Layer {layer_idx}: no self_attn/attention among "
            f"{[n for n, _ in layer.named_children()]}"
        )
    raise ValueError(f"Unknown hook_point: {hook_point}")


# ──────────────────────────────────────────────
# Activation store  (dataset → LLM → buffer → SAE)
# ──────────────────────────────────────────────

class ActivationStore:
    def __init__(self, model, tokenizer, cfg: TrainConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg

        self.buffer: torch.Tensor | None = None
        self.buf_ptr: int = 0
        self.tokens_seen: int = 0          # non-padding tokens fed to LLM
        self.refill_count: int = 0         # incremented each buffer refill

        # Dataset (loaded once, iterated cyclically)
        print(f"Loading dataset {cfg.dataset_name} …")
        self.dataset = load_dataset(cfg.dataset_name, split=cfg.dataset_split)
        self.data_idx = 0
        print(f"  {len(self.dataset):,} examples")

        # Hook
        self._collected: list[torch.Tensor] = []
        self._current_mask: torch.Tensor | None = None
        layers = find_layers(model)
        target = get_hook_target(layers[cfg.hook_layer], cfg.hook_point, cfg.hook_layer)
        self._handle = target.register_forward_hook(self._hook_fn)

    # ── hook ─────────────────────────────────

    def _hook_fn(self, _module, _input, output):
        h = output[0] if isinstance(output, tuple) else output
        if self._current_mask is not None:
            h = h[self._current_mask.bool()]          # drop padding positions
        else:
            h = h.reshape(-1, self.cfg.d_model)
        self._collected.append(h.detach().float().cpu())

    # ── data helpers ─────────────────────────

    def _next_texts(self) -> list[str]:
        texts = []
        for _ in range(self.cfg.model_batch_size):
            if self.data_idx >= len(self.dataset):
                self.data_idx = 0
            texts.append(self.dataset[self.data_idx][self.cfg.text_column])
            self.data_idx += 1
        return texts

    # ── refill buffer ────────────────────────

    @torch.no_grad()
    def refill(self):
        self._collected.clear()
        n_collected = 0

        while n_collected < self.cfg.buffer_size:
            texts = self._next_texts()
            tokens = self.tokenizer(
                texts,
                return_tensors="pt",
                truncation=True,
                max_length=self.cfg.max_seq_len,
                padding=True,
            ).to(self.cfg.device)

            self._current_mask = tokens.attention_mask
            self.model(**tokens)
            self._current_mask = None

            self.tokens_seen += tokens.attention_mask.sum().item()
            n_collected = sum(c.shape[0] for c in self._collected)

        all_acts = torch.cat(self._collected, dim=0)
        perm = torch.randperm(all_acts.shape[0])
        self.buffer = all_acts[perm].pin_memory()
        self.buf_ptr = 0
        self.refill_count += 1
        self._collected.clear()
        torch.cuda.empty_cache()

    # ── get batch ────────────────────────────

    def next_batch(self) -> torch.Tensor:
        bs = self.cfg.sae_batch_size
        if self.buffer is None or self.buf_ptr + bs > self.buffer.shape[0]:
            self.refill()
        batch = self.buffer[self.buf_ptr : self.buf_ptr + bs]
        self.buf_ptr += bs
        return batch.to(self.cfg.device, non_blocking=True)

    def close(self):
        if self._handle:
            self._handle.remove()


# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────

def train(cfg: TrainConfig):
    # ── wandb ────────────────────────────────
    run_name = cfg.wandb_name or (
        f"L{cfg.hook_layer}_{cfg.hook_point}_x{cfg.expansion}_k{cfg.k}"
    )
    wandb.init(
        project=cfg.wandb_project,
        name=run_name,
        config={**asdict(cfg), "d_sae": cfg.d_sae},
    )

    # ── model ────────────────────────────────
    print(f"Loading {cfg.model_id} …")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id,
            torch_dtype=torch.bfloat16,
            device_map=cfg.device,
        )
    except (ValueError, KeyError):
        # Qwen3.5 is registered as ConditionalGeneration (VLM) —
        # fall back to AutoModel if CausalLM doesn't resolve
        from transformers import AutoModel
        model = AutoModel.from_pretrained(
            cfg.model_id,
            torch_dtype=torch.bfloat16,
            device_map=cfg.device,
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # ── SAE ──────────────────────────────────
    sae = SparseAutoencoder(cfg).to(cfg.device)
    raw_sae = sae                    # uncompiled reference for param ops
    n_params = sum(p.numel() for p in sae.parameters())
    print(f"SAE: {cfg.d_model} → {cfg.d_sae}  (expansion={cfg.expansion}, k={cfg.k})")
    print(f"  params: {n_params:,}  ({n_params*4/1e6:.0f} MB float32)")

    if cfg.compile_sae:
        sae = torch.compile(sae)
        print("  torch.compile enabled")

    # ── optimizer ────────────────────────────
    opt = torch.optim.Adam(raw_sae.parameters(), lr=cfg.lr, betas=(0.9, 0.999))

    # ── activation store ─────────────────────
    store = ActivationStore(model, tokenizer, cfg)

    # ── dead-feature tracker ─────────────────
    d_sae = cfg.d_sae
    feature_acts = torch.zeros(d_sae, device=cfg.device)
    dead_window_steps = 0
    last_refill = store.refill_count      # tracks buffer cycles
    aux_k_eff = cfg.aux_k or cfg.k        # 0 → same as k

    # ── training loop ────────────────────────
    total_steps = cfg.total_tokens // cfg.sae_batch_size
    steps_per_buffer = cfg.buffer_size // cfg.sae_batch_size
    print(f"Training for {total_steps:,} steps  ({cfg.total_tokens:,} tokens)")
    print(f"  buffer cycle every ~{steps_per_buffer} steps")
    if cfg.aux_k_coeff > 0:
        print(f"  aux-k loss: k_aux={aux_k_eff}, coeff={cfg.aux_k_coeff}")

    acc_recon = acc_aux = acc_l0 = acc_ev = acc_cos = 0.0
    t0 = time.time()

    for step in range(1, total_steps + 1):
        # — LR warmup —
        if step <= cfg.warmup_steps:
            lr = cfg.lr * (step / cfg.warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr
        elif step == cfg.warmup_steps + 1:
            for pg in opt.param_groups:
                pg["lr"] = cfg.lr

        # — forward —
        x = store.next_batch()

        # — dead feature report (each buffer cycle) —
        if store.refill_count > last_refill:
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

                    # gruvbox colors for dead feature report
                    G = "\033[38;5;106m"; R = "\033[38;5;167m"; Y = "\033[38;5;172m"; RST = "\033[0m"
                    dc = G if dead_frac < 0.1 else (R if dead_frac > 0.5 else Y)
                    uc = G if ultra_low < 0.2 else (R if ultra_low > 0.7 else Y)

                    print(
                        f"  ↳ dead: {dc}{dead_frac:.1%}{RST} | "
                        f"ultra-low: {uc}{ultra_low:.1%}{RST} | "
                        f"(window: {dead_window_steps} steps)"
                    )

            feature_acts.zero_()
            dead_window_steps = 0
            last_refill = store.refill_count

        x_hat, acts, pre = sae(x)

        # — reconstruction loss —
        recon_loss = (x - x_hat).pow(2).sum(-1).mean()

        # — aux-k loss (dead feature revival) —
        aux_loss_val = 0.0
        if cfg.aux_k_coeff > 0 and dead_window_steps > 0:
            with torch.no_grad():
                dead_mask = (feature_acts == 0)       # [d_sae]
                n_dead = dead_mask.sum().item()
            if n_dead > 0:
                k_aux = min(aux_k_eff, n_dead)
                # mask out alive features and current top-k
                aux_pre = pre.clone()
                aux_pre[:, ~dead_mask] = -1e30
                aux_pre[acts > 0] = -1e30
                # top-k among eligible dead features
                aux_topk_vals, aux_topk_idx = aux_pre.topk(k_aux, dim=-1)
                aux_acts = torch.zeros_like(pre)
                aux_acts.scatter_(-1, aux_topk_idx, F.relu(aux_topk_vals))
                # reconstruct the residual error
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

        # — metrics (no grad) —
        with torch.no_grad():
            loss_val = recon_loss.item()
            l0 = (acts > 0).float().sum(-1).mean().item()
            x_var = (x - x.mean(0)).pow(2).sum(-1).mean().item()
            ev = 1.0 - loss_val / (x_var + 1e-8)
            cos = F.cosine_similarity(x, x_hat, dim=-1).mean().item()

            # dead-feature bookkeeping
            feature_acts += (acts > 0).float().sum(0)
            dead_window_steps += 1

        acc_recon += loss_val
        acc_aux += aux_loss_val
        acc_l0 += l0
        acc_ev += ev
        acc_cos += cos

        # ── periodic logging ─────────────────
        if step % cfg.log_every == 0:
            n = cfg.log_every
            elapsed = time.time() - t0
            steps_s = step / elapsed
            toks_s = step * cfg.sae_batch_size / elapsed

            # snapshot accumulators before reset
            acc_recon_print = acc_recon
            acc_aux_print = acc_aux
            acc_l0_print = acc_l0
            acc_ev_print = acc_ev
            acc_cos_print = acc_cos

            log_dict = {
                "train/recon_loss":      acc_recon / n,
                "train/aux_loss":        acc_aux / n,
                "train/l0":              acc_l0 / n,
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

            # weight norms
            with torch.no_grad():
                dec_norms = raw_sae.W_dec.norm(dim=-1)
                log_dict["weights/dec_norm_mean"] = dec_norms.mean().item()
                log_dict["weights/dec_norm_max"]  = dec_norms.max().item()
                log_dict["weights/enc_norm_mean"] = raw_sae.W_enc.norm(dim=0).mean().item()

            wandb.log(log_dict, step=step)

            # ── color-coded CLI ────────────────────
            # gruvbox: green=#98971a  red=#cc241d  yellow=#d79921  dim=#928374  reset
            G = "\033[38;5;106m"   # green  — good direction
            R = "\033[38;5;167m"   # red    — bad / warning
            Y = "\033[38;5;172m"   # yellow — neutral metric
            D = "\033[38;5;243m"   # dim    — secondary info
            RST = "\033[0m"

            ev_val = acc_ev_print / n
            cos_val = acc_cos_print / n
            loss_val_avg = acc_recon_print / n
            aux_val_avg = acc_aux_print / n
            enc_nm = log_dict["weights/enc_norm_mean"]

            # loss: lower is better (green if <2, red if >4)
            lc = G if loss_val_avg < 2.0 else (R if loss_val_avg > 4.0 else Y)
            # EV: higher is better (green if >0.5, red if <0)
            ec = G if ev_val > 0.5 else (R if ev_val < 0 else Y)
            # cos: higher is better (green if >0.8, red if <0.5)
            cc = G if cos_val > 0.8 else (R if cos_val < 0.5 else Y)
            # gnorm: lower is better (green if <0.2, red if >1)
            gc = G if grad_norm < 0.2 else (R if grad_norm > 1.0 else Y)
            # enc_norm: ideally ~1, bad if growing (red if >2)
            enc_c = G if enc_nm < 1.5 else (R if enc_nm > 3.0 else Y)

            ev_str = f"{ev_val:+.3f}"
            aux_str = f"aux {Y}{aux_val_avg:.4f}{RST} | " if cfg.aux_k_coeff > 0 else ""
            print(
                f"step {step:7d}/{total_steps} | "
                f"loss {lc}{loss_val_avg:.4f}{RST} | "
                f"{aux_str}"
                f"EV {ec}{ev_str:>7s}{RST} | "
                f"L0 {acc_l0_print/n:.1f}/{cfg.k} | "
                f"cos {cc}{cos_val:.3f}{RST} | "
                f"gnorm {gc}{grad_norm:.2f}{RST} | "
                f"enc {enc_c}{enc_nm:.2f}{RST} | "
                f"{D}{toks_s:,.0f} tok/s{RST}"
            )
            acc_recon = acc_aux = acc_l0 = acc_ev = acc_cos = 0.0

        # ── feature frequency histogram ──────
        if step % cfg.hist_every == 0:
            with torch.no_grad():
                if dead_window_steps > 0:
                    freq = feature_acts / (dead_window_steps * cfg.sae_batch_size)
                    log_freq = torch.log10(freq.clamp(min=1e-8)).cpu().numpy()
                    wandb.log({
                        "histograms/log10_feature_freq":
                            wandb.Histogram(log_freq),
                    }, step=step)

        # ── checkpoint ───────────────────────
        if step % cfg.save_every == 0:
            ckpt_path = f"sae_L{cfg.hook_layer}_{cfg.hook_point}_step{step}.pt"
            torch.save({
                "step": step,
                "cfg": cfg,
                "state_dict": raw_sae.state_dict(),
                "optimizer": opt.state_dict(),
            }, ckpt_path)
            print(f"  ↳ saved {ckpt_path}")

    # ── final save ───────────────────────────
    final_path = f"sae_L{cfg.hook_layer}_{cfg.hook_point}_final.pt"
    torch.save({
        "step": total_steps,
        "cfg": cfg,
        "state_dict": raw_sae.state_dict(),
    }, final_path)

    elapsed = time.time() - t0
    print(f"\nDone — {total_steps:,} steps in {elapsed/60:.1f} min")
    print(f"  LLM tokens seen: {store.tokens_seen:,}")
    print(f"  Saved: {final_path}")

    store.close()
    wandb.finish()


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    cfg = TrainConfig(
        # Model
        model_id="Qwen/Qwen3.5-0.8B",

        # SAE
        d_model=D_MODEL,
        expansion=8,
        k=32,

        # Hook
        hook_layer=12,               # DeltaNet block — resid_post is fine
        hook_point="resid_post",

        # Training
        lr=3e-4,
        warmup_steps=1000,
        sae_batch_size=4096,
        #sae_batch_size=8192,
        total_tokens=32_000_000,

        # Collection
        model_batch_size=32,
        max_seq_len=512,
        buffer_size=524288, #1_048_576,

        # Dataset
        dataset_name="jannikbrinkmann/pile-100k",
        text_column="text",

        # Logging
        wandb_project="sae-qwen35",
        log_every=50,
        hist_every=500,
        save_every=5000,

        # Perf
        compile_sae=True,

    )
    train(cfg)