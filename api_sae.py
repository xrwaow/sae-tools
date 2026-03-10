"""
SAE inference API — load model + SAE once, serve over HTTP.

Endpoints:
    POST /analyze          — per-token feature activations
    POST /feature_context  — where a feature fires inside a specific text
    POST /steer            — generate text with a feature direction scaled in

Usage:
    uv run python api_sae.py -c sae_L12_resid_post_final.pt
    uv run python api_sae.py -c sae_L12_resid_post_final.pt --port 8000 --device cuda

Requires:
    uv add fastapi uvicorn
"""

import argparse
import asyncio
from contextlib import asynccontextmanager

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from infer_sae import load_sae, load_model
from train_sae import TrainConfig, SparseAutoencoder, find_layers, get_hook_target

# Max features per batched model.generate() call — tune to your VRAM
GPU_BATCH = 64 #512 #128


# ──────────────────────────────────────────────
# Request / response schemas
# ──────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    text: str
    top_k: int = Field(default=10, ge=1, le=200, description="Features per token to return")
    use_chat_template: bool = False
    enable_thinking: bool = False
    token_positions: bool = Field(default=False, description="Return per-feature token position breakdown")


class TokenResult(BaseModel):
    position: int
    token: str
    token_id: int
    l0: int
    cos_sim: float
    recon_loss: float
    top_features: list[dict]   # [{index, activation}, ...]


class AnalyzeResponse(BaseModel):
    tokens: list[str]
    num_tokens: int
    avg_l0: float
    avg_cos_sim: float
    avg_recon_loss: float
    per_token: list[TokenResult]


class SteerRequest(BaseModel):
    prompt: str
    feature: int = Field(ge=0, description="SAE feature index to amplify")
    scale: float = Field(default=5.0, description="Multiplier for the feature direction")
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    use_chat_template: bool = False
    enable_thinking: bool = False
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class SteerResponse(BaseModel):
    prompt: str
    generated: str
    full_text: str
    feature: int | None = None
    scale: float | None = None
    features: dict[int, float] | None = None


class MultiSteerRequest(BaseModel):
    prompt: str
    features: dict[int, float] = Field(description="Map of feature_index -> scale")
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    use_chat_template: bool = False
    enable_thinking: bool = False
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class ScanSteerRequest(BaseModel):
    prompt: str
    features: dict[int, float] = Field(description="Map of feature_index -> base_scale")
    scan_min: float = Field(default=-5.0, description="Minimum scale multiplier")
    scan_max: float = Field(default=5.0, description="Maximum scale multiplier")
    scan_steps: int = Field(default=11, ge=2, le=101, description="Number of steps")
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    use_chat_template: bool = False
    enable_thinking: bool = False
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class BatchSteerRequest(BaseModel):
    prompt: str
    features: list[int] = Field(description="List of feature indices to test")
    scale: float = Field(default=2.0, description="Steering scale for all features")
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    use_chat_template: bool = False
    enable_thinking: bool = False
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class BatchSteerResult(BaseModel):
    feature: int
    generated: str


class BatchSteerResponse(BaseModel):
    prompt: str
    scale: float
    results: list[BatchSteerResult]


class AnalyzeBatchRequest(BaseModel):
    texts: list[str]
    top_k: int = Field(default=10, ge=1, le=200)
    use_chat_template: bool = False
    enable_thinking: bool = False


class FeatureSimilarityRequest(BaseModel):
    feature: int = Field(ge=0, description="Source feature index")
    top_n: int = Field(default=20, ge=1, le=500, description="Number of nearest neighbors")


class ContrastRequest(BaseModel):
    text_a: str
    text_b: str
    top_k: int = Field(default=10, ge=1, le=200)
    threshold: float = Field(default=0.0, description="Min activation to count as firing")
    use_chat_template: bool = False
    enable_thinking: bool = False


class FeatureActivationsRequest(BaseModel):
    text: str
    features: list[int] = Field(description="Feature indices to check")
    use_chat_template: bool = False
    enable_thinking: bool = False


class FeatureContextRequest(BaseModel):
    text: str
    feature: int = Field(ge=0, description="Feature index to inspect")
    threshold: float = Field(default=0.0, description="Min activation to count as firing")
    window: int = Field(default=12, ge=0, le=200, description="Tokens of left/right context to include")
    max_contexts: int = Field(default=20, ge=1, le=200, description="Maximum firing contexts to return")
    use_chat_template: bool = False
    enable_thinking: bool = False


class TopActivatingRequest(BaseModel):
    feature: int = Field(ge=0, description="SAE feature index")
    top_k: int | None = Field(default=None, ge=1, le=500, description="Number of top tokens to return; defaults to SAE training k")


class ScanIndividualRequest(BaseModel):
    prompt: str
    features: list[int] = Field(description="Feature indices to sweep independently")
    scan_min: float = Field(default=-5.0, description="Minimum scale")
    scan_max: float = Field(default=5.0, description="Maximum scale")
    scan_steps: int = Field(default=11, ge=2, le=101, description="Number of steps")
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    use_chat_template: bool = False
    enable_thinking: bool = False
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


# ──────────────────────────────────────────────
# Global state filled at startup
# ──────────────────────────────────────────────

class State:
    model = None
    tokenizer = None
    sae = None
    cfg = None
    device: str = "cuda"
    layers = None
    hook_target = None
    steer_direction: torch.Tensor | None = None  # [d_model]
    dec_normed: torch.Tensor | None = None  # [d_sae, d_model] pre-normalized
    _gpu_lock: asyncio.Lock | None = None

    @property
    def gpu_lock(self) -> asyncio.Lock:
        if self._gpu_lock is None:
            self._gpu_lock = asyncio.Lock()
        return self._gpu_lock


S = State()


# ──────────────────────────────────────────────
# Lifespan: load everything once
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # loaded by cli before uvicorn.run
    yield
    # cleanup if needed
    pass


app = FastAPI(
    title="SAE Inference API",
    version="0.1.0",
    lifespan=lifespan,
)


def _resolve_chat_template_options(
    use_chat_template: bool,
    enable_thinking: bool,
    context: str = "request",
) -> tuple[bool, bool]:
    if enable_thinking and not use_chat_template:
        print(
            f"  [warn] {context}: enable_thinking=True requires use_chat_template=True; enabling chat template."
        )
        use_chat_template = True
    return use_chat_template, enable_thinking


def _prepare_text(text: str, use_chat_template: bool, enable_thinking: bool = False) -> str:
    use_chat_template, enable_thinking = _resolve_chat_template_options(
        use_chat_template,
        enable_thinking,
        context="prompt preparation",
    )
    if not use_chat_template:
        return text
    messages = [{"role": "user", "content": text}]
    rendered = S.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        chat_template_kwargs={"enable_thinking": enable_thinking},
    )
    if not enable_thinking:
        stripped = rendered.rstrip()
        if stripped.endswith("<think>"):
            return stripped + "  </think>\n"
        return rendered + "<think>  </think>\n"
    return rendered


def _collect_model_activations(text: str, use_chat_template: bool, enable_thinking: bool = False):
    device = S.device
    prepared_text = _prepare_text(text, use_chat_template, enable_thinking)
    inputs = S.tokenizer(prepared_text, return_tensors="pt").to(device)
    token_ids = inputs.input_ids[0]
    tokens = [S.tokenizer.decode(tid) for tid in token_ids]

    collected: list[torch.Tensor] = []

    def hook_fn(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        collected.append(h[0].detach().float())

    handle = S.hook_target.register_forward_hook(hook_fn)
    with torch.no_grad():
        S.model(**inputs)
    handle.remove()

    return token_ids, tokens, collected[0]


# ──────────────────────────────────────────────
# /analyze
# ──────────────────────────────────────────────

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    token_ids, tokens, activations = _collect_model_activations(
        req.text,
        req.use_chat_template,
        req.enable_thinking,
    )
    x_hat, acts, _pre = S.sae(activations)
    recon_loss = (activations - x_hat).pow(2).sum(-1)
    cos_sim = F.cosine_similarity(activations, x_hat, dim=-1)

    per_token: list[TokenResult] = []
    for i in range(len(tokens)):
        mask = acts[i] > 0
        idx = mask.nonzero(as_tuple=True)[0]
        vals = acts[i][idx]
        order = vals.argsort(descending=True)

        top_feats = []
        for j in range(min(req.top_k, len(order))):
            top_feats.append({
                "index": idx[order[j]].item(),
                "activation": round(vals[order[j]].item(), 5),
            })

        per_token.append(TokenResult(
            position=i,
            token=tokens[i],
            token_id=token_ids[i].item(),
            l0=mask.sum().item(),
            cos_sim=round(cos_sim[i].item(), 5),
            recon_loss=round(recon_loss[i].item(), 5),
            top_features=top_feats,
        ))

    # Optional: per-feature token position breakdown
    feature_positions = None
    if req.token_positions:
        fp: dict[int, list[dict]] = {}
        for tok_res in per_token:
            for feat in tok_res.top_features:
                fid = feat["index"]
                if fid not in fp:
                    fp[fid] = []
                fp[fid].append({"position": tok_res.position, "token": tok_res.token,
                                "activation": feat["activation"]})
        # sort each feature's positions by activation descending
        for fid in fp:
            fp[fid].sort(key=lambda x: -x["activation"])
        feature_positions = fp

    avg_l0 = sum(t.l0 for t in per_token) / len(per_token)
    avg_cos = sum(t.cos_sim for t in per_token) / len(per_token)
    avg_loss = sum(t.recon_loss for t in per_token) / len(per_token)

    resp = AnalyzeResponse(
        tokens=tokens,
        num_tokens=len(tokens),
        avg_l0=round(avg_l0, 3),
        avg_cos_sim=round(avg_cos, 5),
        avg_recon_loss=round(avg_loss, 5),
        per_token=per_token,
    )
    if feature_positions is not None:
        return JSONResponse(content={**resp.model_dump(), "feature_positions": feature_positions})
    return resp


# ──────────────────────────────────────────────
# /feature_context — inspect one feature in local token context
# ──────────────────────────────────────────────

@app.post("/feature_context")
async def feature_context(req: FeatureContextRequest):
    if req.feature >= S.cfg.d_sae:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature must be in [0, {S.cfg.d_sae})"},
        )

    _token_ids, tokens, activations = _collect_model_activations(
        req.text,
        req.use_chat_template,
        req.enable_thinking,
    )
    _x_hat, acts, _pre = S.sae(activations)

    feat_column = acts[:, req.feature]
    total_activation = float(feat_column.sum().item())
    max_activation = float(feat_column.max().item()) if len(tokens) else 0.0

    firing_positions = [
        pos for pos in range(len(tokens))
        if float(feat_column[pos].item()) > req.threshold
    ]
    firing_positions.sort(key=lambda pos: -float(feat_column[pos].item()))
    firing_positions = firing_positions[:req.max_contexts]

    contexts = []
    for pos in firing_positions:
        start = max(0, pos - req.window)
        end = min(len(tokens), pos + req.window + 1)
        context_tokens = []
        for idx in range(start, end):
            act = float(feat_column[idx].item())
            context_tokens.append({
                "position": idx,
                "token": tokens[idx],
                "activation": round(act, 5),
                "fires": act > req.threshold,
            })
        contexts.append({
            "position": pos,
            "token": tokens[pos],
            "activation": round(float(feat_column[pos].item()), 5),
            "start": start,
            "end": end,
            "snippet": "".join(tokens[start:end]),
            "tokens": context_tokens,
        })

    return {
        "text": req.text,
        "feature": req.feature,
        "num_tokens": len(tokens),
        "threshold": req.threshold,
        "window": req.window,
        "total_activation": round(total_activation, 5),
        "max_activation": round(max_activation, 5),
        "firing_tokens": int((feat_column > req.threshold).sum().item()),
        "contexts": contexts,
    }


# ──────────────────────────────────────────────
# /steer  — Golden-Gate-Claude-style generation
# ──────────────────────────────────────────────

@app.post("/steer", response_model=SteerResponse)
async def steer(req: SteerRequest):
    device = S.device
    cfg = S.cfg

    if req.feature >= cfg.d_sae:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature must be < d_sae ({cfg.d_sae})"},
        )

    # The decoder row for this feature IS its direction in residual-stream space.
    direction = S.dec_normed[req.feature] if S.dec_normed is not None else (
        S.sae.W_dec[req.feature].detach().float() / S.sae.W_dec[req.feature].detach().float().norm()
    )
    scale = req.scale

    def steer_hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        # add scaled direction to every position
        h = h + scale * direction.to(h.dtype)
        if isinstance(out, tuple):
            return (h,) + out[1:]
        return h

    prompt = _prepare_text(req.prompt, req.use_chat_template, req.enable_thinking)

    inputs = S.tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs.input_ids.shape[1]

    handle = S.hook_target.register_forward_hook(steer_hook)
    try:
        with torch.no_grad():
            out_ids = S.model.generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature if req.temperature > 0 else None,
                top_p=req.top_p if req.temperature > 0 else None,
                do_sample=req.temperature > 0,
            )
    finally:
        handle.remove()

    full_text = S.tokenizer.decode(out_ids[0], skip_special_tokens=True)
    generated = S.tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True)

    return SteerResponse(
        prompt=req.prompt,
        generated=generated,
        full_text=full_text,
        feature=req.feature,
        scale=scale,
    )


# ──────────────────────────────────────────────
# /steer_multi — steer with multiple features at once
# ──────────────────────────────────────────────

@app.post("/steer_multi", response_model=SteerResponse)
async def steer_multi(req: MultiSteerRequest):
    device = S.device

    # Validate all feature indices upfront
    bad = [i for i in req.features if i >= S.cfg.d_sae]
    if bad:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature indices must be < d_sae ({S.cfg.d_sae}), got: {bad}"},
        )

    # Pre-calculate the combined direction on device using cached normed directions
    combined_direction = torch.zeros(S.cfg.d_model, device=device, dtype=torch.float32)
    for feat_idx, scale in req.features.items():
        combined_direction += S.dec_normed[feat_idx] * scale

    def multi_steer_hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h + combined_direction.to(h.dtype)
        if isinstance(out, tuple):
            return (h,) + out[1:]
        return h

    prompt = _prepare_text(req.prompt, req.use_chat_template, req.enable_thinking)

    inputs = S.tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs.input_ids.shape[1]

    handle = S.hook_target.register_forward_hook(multi_steer_hook)
    try:
        with torch.no_grad():
            out_ids = S.model.generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature if req.temperature > 0 else None,
                top_p=req.top_p if req.temperature > 0 else None,
                do_sample=req.temperature > 0,
            )
    finally:
        handle.remove()

    full_text = S.tokenizer.decode(out_ids[0], skip_special_tokens=True)
    generated = S.tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True)

    return SteerResponse(
        prompt=req.prompt,
        generated=generated,
        full_text=full_text,
        features=req.features,
    )


# ──────────────────────────────────────────────
# /steer_multi/scan — sweep scale from -N to +N
# ──────────────────────────────────────────────

@app.post("/steer_multi/scan")
async def steer_multi_scan(req: ScanSteerRequest):
    """Vary a uniform scale multiplier across features from scan_min to scan_max."""
    device = S.device
    bad = [i for i in req.features if i >= S.cfg.d_sae]
    if bad:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature indices must be < d_sae ({S.cfg.d_sae}), got: {bad}"},
        )

    import numpy as np
    scales = [round(float(x), 4) for x in np.linspace(req.scan_min, req.scan_max, req.scan_steps)]

    prompt = _prepare_text(req.prompt, req.use_chat_template, req.enable_thinking)

    # Base direction: sum of feature directions weighted by their base scales
    base_direction = torch.zeros(S.cfg.d_model, device=device, dtype=torch.float32)
    for feat_idx, feat_scale in req.features.items():
        base_direction += S.dec_normed[feat_idx] * feat_scale

    results = []
    async with S.gpu_lock:
        single = S.tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = single.input_ids.shape[1]

        for multiplier in scales:
            direction = base_direction * multiplier

            def hook(_mod, _inp, out, _d=direction):
                h = out[0] if isinstance(out, tuple) else out
                h = h + _d.to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h

            handle = S.hook_target.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    out_ids = S.model.generate(
                        **single,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature if req.temperature > 0 else None,
                        top_p=req.top_p if req.temperature > 0 else None,
                        do_sample=req.temperature > 0,
                    )
            finally:
                handle.remove()

            generated = S.tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True)
            results.append({"scale_multiplier": multiplier, "generated": generated})

    return {"prompt": req.prompt, "features": req.features, "sweep": results}


# ──────────────────────────────────────────────
# /steer_multi/scan_individual — sweep each feature independently
# ──────────────────────────────────────────────

@app.post("/steer_multi/scan_individual")
async def steer_multi_scan_individual(req: ScanIndividualRequest):
    """Sweep each feature independently across the scale range, GPU-batched per step."""
    device = S.device
    bad = [i for i in req.features if i < 0 or i >= S.cfg.d_sae]
    if bad:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature indices must be in [0, {S.cfg.d_sae}), got: {bad}"},
        )

    import numpy as np
    scales = [round(float(x), 4) for x in np.linspace(req.scan_min, req.scan_max, req.scan_steps)]

    prompt = _prepare_text(req.prompt, req.use_chat_template, req.enable_thinking)

    feat_indices = req.features
    n_feats = len(feat_indices)
    feat_tensor = torch.tensor(feat_indices, dtype=torch.long, device=device)
    feat_dirs = S.dec_normed[feat_tensor]  # [n_feats, d_model]

    per_feature: dict[int, list[dict]] = {f: [] for f in feat_indices}

    async with S.gpu_lock:
        single = S.tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = single.input_ids.shape[1]

        for multiplier in scales:
            scaled = feat_dirs * multiplier  # [n_feats, d_model]

            # GPU-batch all features at this scale step
            for sub_start in range(0, n_feats, GPU_BATCH):
                sub_end = min(sub_start + GPU_BATCH, n_feats)
                sub_scaled = scaled[sub_start:sub_end]  # [sub_n, d_model]
                sub_feats = feat_indices[sub_start:sub_end]
                sub_n = sub_end - sub_start

                def hook(_mod, _inp, out, _s=sub_scaled):
                    h = out[0] if isinstance(out, tuple) else out
                    h = h + _s.unsqueeze(1).to(h.dtype)
                    return (h,) + out[1:] if isinstance(out, tuple) else h

                input_ids = single.input_ids.repeat(sub_n, 1)
                attn_mask = single.attention_mask.repeat(sub_n, 1)

                handle = S.hook_target.register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        out_ids = S.model.generate(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            max_new_tokens=req.max_new_tokens,
                            temperature=req.temperature if req.temperature > 0 else None,
                            top_p=req.top_p if req.temperature > 0 else None,
                            do_sample=req.temperature > 0,
                            pad_token_id=S.tokenizer.pad_token_id,
                        )
                finally:
                    handle.remove()

                for j, feat in enumerate(sub_feats):
                    gen = S.tokenizer.decode(out_ids[j][prompt_len:], skip_special_tokens=True)
                    per_feature[feat].append({"scale": multiplier, "generated": gen})

    return {"prompt": req.prompt, "features": feat_indices, "per_feature": per_feature}


# ──────────────────────────────────────────────
# /steer_batch — steer with many features in one HTTP call
# ──────────────────────────────────────────────

@app.post("/steer_batch", response_model=BatchSteerResponse)
async def steer_batch(req: BatchSteerRequest):
    """Batched steered generation — true GPU batching for throughput."""
    bad = [i for i in req.features if i < 0 or i >= S.cfg.d_sae]
    if bad:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature indices must be in [0, {S.cfg.d_sae}), got: {bad}"},
        )

    prompt = _prepare_text(req.prompt, req.use_chat_template, req.enable_thinking)

    results: list[BatchSteerResult] = []

    async with S.gpu_lock:
        single = S.tokenizer(prompt, return_tensors="pt").to(S.device)
        prompt_len = single.input_ids.shape[1]

        # Process in GPU-sized sub-batches for VRAM control
        for i in range(0, len(req.features), GPU_BATCH):
            sub_feats = req.features[i : i + GPU_BATCH]
            n = len(sub_feats)

            feat_idx = torch.tensor(sub_feats, dtype=torch.long, device=S.device)
            scaled = req.scale * S.dec_normed[feat_idx]  # [n, d_model]

            def hook(_mod, _inp, out, _s=scaled):
                h = out[0] if isinstance(out, tuple) else out
                h = h + _s.unsqueeze(1).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h

            input_ids = single.input_ids.repeat(n, 1)
            attn_mask = single.attention_mask.repeat(n, 1)

            handle = S.hook_target.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    out_ids = S.model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature if req.temperature > 0 else None,
                        top_p=req.top_p if req.temperature > 0 else None,
                        do_sample=req.temperature > 0,
                        pad_token_id=S.tokenizer.pad_token_id,
                    )
            finally:
                handle.remove()

            for j, fi in enumerate(sub_feats):
                gen = S.tokenizer.decode(out_ids[j][prompt_len:], skip_special_tokens=True)
                results.append(BatchSteerResult(feature=fi, generated=gen))

    return BatchSteerResponse(prompt=req.prompt, scale=req.scale, results=results)


# ──────────────────────────────────────────────
# /analyze_batch — analyze multiple texts in one call
# ──────────────────────────────────────────────

@app.post("/analyze_batch")
async def analyze_batch(req: AnalyzeBatchRequest):
    """Run /analyze on multiple texts in one HTTP call."""
    out = []
    async with S.gpu_lock:
        for text in req.texts:
            sub = AnalyzeRequest(
                text=text,
                top_k=req.top_k,
                use_chat_template=req.use_chat_template,
                enable_thinking=req.enable_thinking,
            )
            result = await analyze(sub)
            out.append(result)
    return out


# ──────────────────────────────────────────────
# /feature_similarity — nearest neighbors in W_dec cosine space
# ──────────────────────────────────────────────

@app.post("/feature_similarity")
async def feature_similarity(req: FeatureSimilarityRequest):
    if req.feature >= S.cfg.d_sae:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature must be < d_sae ({S.cfg.d_sae})"},
        )
    # dec_normed is already L2-normalized, so dot product = cosine sim
    sims = S.dec_normed @ S.dec_normed[req.feature]  # [d_sae]
    # exclude self
    sims[req.feature] = -1.0
    topk = sims.topk(req.top_n)
    neighbors = [
        {"feature": int(topk.indices[i].item()),
         "cosine_similarity": round(float(topk.values[i].item()), 5)}
        for i in range(req.top_n)
    ]
    return {"feature": req.feature, "neighbors": neighbors}


# ──────────────────────────────────────────────
# /contrast — diff features between two texts
# ──────────────────────────────────────────────

@app.post("/contrast")
async def contrast(req: ContrastRequest):
    """Run analyze on two texts and return the diff."""
    sub_a = AnalyzeRequest(text=req.text_a, top_k=req.top_k,
                           use_chat_template=req.use_chat_template,
                           enable_thinking=req.enable_thinking)
    sub_b = AnalyzeRequest(text=req.text_b, top_k=req.top_k,
                           use_chat_template=req.use_chat_template,
                           enable_thinking=req.enable_thinking)

    async with S.gpu_lock:
        res_a = await analyze(sub_a)
        res_b = await analyze(sub_b)

    # Collect per-feature max activation across all tokens
    def _feat_map(res) -> dict[int, float]:
        fm: dict[int, float] = {}
        per_token = res.per_token if hasattr(res, 'per_token') else res.get('per_token', [])
        for tok in per_token:
            feats = tok.top_features if hasattr(tok, 'top_features') else tok.get('top_features', [])
            for f in feats:
                idx = f.get('index') if isinstance(f, dict) else f['index']
                act = f.get('activation') if isinstance(f, dict) else f['activation']
                if act > req.threshold:
                    fm[idx] = max(fm.get(idx, 0.0), act)
        return fm

    map_a = _feat_map(res_a)
    map_b = _feat_map(res_b)

    all_feats = set(map_a) | set(map_b)
    a_only = []
    b_only = []
    shared = []

    for fid in all_feats:
        in_a = fid in map_a
        in_b = fid in map_b
        if in_a and not in_b:
            a_only.append({"feature": fid, "activation": round(map_a[fid], 5)})
        elif in_b and not in_a:
            b_only.append({"feature": fid, "activation": round(map_b[fid], 5)})
        else:
            shared.append({"feature": fid,
                           "activation_a": round(map_a[fid], 5),
                           "activation_b": round(map_b[fid], 5)})

    a_only.sort(key=lambda x: -x["activation"])
    b_only.sort(key=lambda x: -x["activation"])
    shared.sort(key=lambda x: -(x["activation_a"] + x["activation_b"]))

    return {
        "text_a": req.text_a,
        "text_b": req.text_b,
        "a_only": a_only,
        "b_only": b_only,
        "shared": shared,
    }


# ──────────────────────────────────────────────
# /feature_activations — check specific features on specific text
# ──────────────────────────────────────────────

@app.post("/feature_activations")
async def feature_activations(req: FeatureActivationsRequest):
    """Lightweight: run SAE on text, return activations only for the requested features."""
    bad = [i for i in req.features if i < 0 or i >= S.cfg.d_sae]
    if bad:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature indices must be in [0, {S.cfg.d_sae}), got: {bad}"},
        )

    _token_ids, tokens, activations = _collect_model_activations(
        req.text,
        req.use_chat_template,
        req.enable_thinking,
    )
    _x_hat, acts, _pre = S.sae(activations)

    feat_idx = torch.tensor(req.features, dtype=torch.long, device=S.device)
    selected = acts[:, feat_idx]  # [n_tokens, n_features]

    per_feature: dict[int, dict] = {}
    for j, fid in enumerate(req.features):
        col = selected[:, j]
        token_acts = []
        for i in range(len(tokens)):
            val = col[i].item()
            if val > 0:
                token_acts.append({"position": i, "token": tokens[i], "activation": round(val, 5)})
        token_acts.sort(key=lambda x: -x["activation"])
        per_feature[fid] = {
            "total_activation": round(col.sum().item(), 5),
            "max_activation": round(col.max().item(), 5),
            "firing_tokens": len(token_acts),
            "tokens": token_acts,
        }

    return {
        "text": req.text,
        "tokens": tokens,
        "num_tokens": len(tokens),
        "features": per_feature,
    }


# ──────────────────────────────────────────────
# /top_activating — top vocabulary tokens for a feature direction
# ──────────────────────────────────────────────

@app.post("/top_activating")
async def top_activating(req: TopActivatingRequest):
    """Find the vocabulary tokens whose embeddings most align with a feature's
    decoder direction. This is a logit-lens view of what the feature represents."""
    if req.feature >= S.cfg.d_sae:
        return JSONResponse(
            status_code=422,
            content={"detail": f"feature must be < d_sae ({S.cfg.d_sae})"},
        )

    top_k = req.top_k if req.top_k is not None else getattr(S.cfg, "k", 32)

    embeddings = S.model.get_input_embeddings().weight.detach()
    direction = S.dec_normed[req.feature].to(embeddings.device, dtype=torch.float32)
    vocab_size = embeddings.shape[0]
    chunk_size = 4096

    top_values = torch.empty(0, dtype=torch.float32)
    top_indices = torch.empty(0, dtype=torch.long)
    bottom_values = torch.empty(0, dtype=torch.float32)
    bottom_indices = torch.empty(0, dtype=torch.long)

    with torch.no_grad():
        for start in range(0, vocab_size, chunk_size):
            end = min(start + chunk_size, vocab_size)
            chunk = embeddings[start:end].float()
            chunk_normed = chunk / chunk.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            chunk_scores = (chunk_normed @ direction).cpu()
            chunk_indices = torch.arange(start, end, dtype=torch.long)

            local_top_values, local_top_pos = chunk_scores.topk(min(top_k, chunk_scores.numel()))
            local_top_indices = chunk_indices[local_top_pos]
            top_values = torch.cat([top_values, local_top_values])
            top_indices = torch.cat([top_indices, local_top_indices])
            if top_values.numel() > top_k:
                keep = top_values.topk(top_k)
                top_values = keep.values
                top_indices = top_indices[keep.indices]

            local_bottom_values, local_bottom_pos = chunk_scores.topk(min(top_k, chunk_scores.numel()), largest=False)
            local_bottom_indices = chunk_indices[local_bottom_pos]
            bottom_values = torch.cat([bottom_values, local_bottom_values])
            bottom_indices = torch.cat([bottom_indices, local_bottom_indices])
            if bottom_values.numel() > top_k:
                keep = bottom_values.topk(top_k, largest=False)
                bottom_values = keep.values
                bottom_indices = bottom_indices[keep.indices]

    top_order = top_values.argsort(descending=True)
    bottom_order = bottom_values.argsort()

    top_tokens = []
    for i in range(top_k):
        tid = top_indices[top_order[i]].item()
        top_tokens.append({
            "token_id": tid,
            "token": S.tokenizer.decode([tid]),
            "score": round(top_values[top_order[i]].item(), 5),
        })

    bottom_tokens = []
    for i in range(top_k):
        tid = bottom_indices[bottom_order[i]].item()
        bottom_tokens.append({
            "token_id": tid,
            "token": S.tokenizer.decode([tid]),
            "score": round(bottom_values[bottom_order[i]].item(), 5),
        })

    return {
        "feature": req.feature,
        "top_tokens": top_tokens,
        "bottom_tokens": bottom_tokens,
    }


# ──────────────────────────────────────────────
# /info
# ──────────────────────────────────────────────

@app.get("/info")
async def info():
    cfg = S.cfg
    return {
        "model_id": cfg.model_id,
        "hook_layer": cfg.hook_layer,
        "hook_point": cfg.hook_point,
        "d_model": cfg.d_model,
        "d_sae": cfg.d_sae,
        "k": getattr(cfg, "k", 32),
        "device": S.device,
    }


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="SAE inference API server")
    ap.add_argument("--checkpoint", "-c", required=True, help="SAE checkpoint (.pt)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", "-d", default="cuda")
    args = ap.parse_args()

    S.device = args.device

    print(f"\n  Loading SAE from {args.checkpoint} …")
    S.sae, S.cfg = load_sae(args.checkpoint, args.device)
    sae_k = getattr(S.cfg, "k", 32)
    print(f"  SAE: {S.cfg.d_model} → {S.cfg.d_sae}  (k={sae_k})")

    print(f"  Loading {S.cfg.model_id} in 8-bit …")
    S.model, S.tokenizer = load_model(S.cfg.model_id, args.device, load_in_8bit=True)

    S.layers = find_layers(S.model)
    S.hook_target = get_hook_target(
        S.layers[S.cfg.hook_layer], S.cfg.hook_point, S.cfg.hook_layer,
    )

    # Pre-compute normalized decoder directions — avoids per-request norm
    print(f"  Pre-caching {S.cfg.d_sae} normalized decoder directions …")
    with torch.no_grad():
        W = S.sae.W_dec.detach().float()            # [d_sae, d_model]
        S.dec_normed = W / W.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        S.dec_normed = S.dec_normed.to(S.device)

    print(f"  Hook: layer {S.cfg.hook_layer} / {S.cfg.hook_point}")
    print(f"  Ready — starting server on {args.host}:{args.port}\n")

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
