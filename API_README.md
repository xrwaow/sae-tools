# SAE Inference API

HTTP API for SAE feature analysis and steered generation.

## Quick Start

```bash
uv run python api_sae.py -c sae_L12_resid_post_final_01.pt
uv run python api_sae.py -c sae_L12_resid_post_final_01.pt --port 8000 --device cuda
```

### CLI Options

```
--checkpoint, -c   SAE checkpoint file (.pt) [required]
--host             Bind address (default: 0.0.0.0)
--port             Port (default: 8000)
--device, -d       Device (default: cuda)
```

## Common Parameters

**`use_chat_template`** (default `false`) — wraps the input as `role: user` in the model's chat template before processing. When `false`, the text is passed to the model as raw string. Use this when you want the model to process the input as a chat turn rather than as a continuation of plain text.

## Recommended Workflow

0. **Establish a baseline** — run `/analyze` on a neutral prompt (e.g. `"The following is a response:"`) to identify features that are always-on during normal generation. These are likely structural/positional and should be treated skeptically as concept candidates even if they fire on your target text. Use `POST /baseline_features` to cache this result and automatically subtract it from subsequent `/analyze` and `/contrast` outputs.

1. **Understand a feature** — `/top_activating` to see what vocab tokens align with a feature's decoder direction, `/feature_activations` to check specific features on specific texts.
2. **Sweep scales** — `/steer_multi/scan` (all features together) or `/steer_multi/scan_individual` (each feature independently) to find the right scale. Always include `scan_min: 0.0` to capture the unsteered baseline in the same response — seeing default behavior alongside steered output often reveals whether a feature is causing a change or just amplifying one that's already there. If a feature produces nearly identical output at scale 0 and scale 3, it is likely always-active and saturated — test with negative scale instead. **These replace manual shell loops** — use them instead of calling `/steer` in a loop.
3. **Bulk scan** — `/steer_batch` for throughput when testing many features at one scale.
4. **Analyze & contrast** — `/analyze`, `/contrast`, `/feature_similarity` for interpretability.

## Endpoints

### GET /info

Returns model and SAE configuration.

```json
{
  "model_id": "Qwen/Qwen3.5-0.8B",
  "hook_layer": 12,
  "hook_point": "resid_post",
  "d_model": 1024,
  "d_sae": 8192,
  "k": 32,
  "device": "cuda"
}
```

### POST /analyze

Run SAE on input text, return per-token feature activations.

Request:
```json
{
  "text": "The Golden Gate Bridge is beautiful",
  "top_k": 10,
  "use_chat_template": false,
  "token_positions": false
}
```

Response fields:
- `tokens` — tokenized input
- `num_tokens`, `avg_l0`, `avg_cos_sim`, `avg_recon_loss` — summary stats
- `per_token[]` — each token's `position`, `token`, `token_id`, `l0`, `cos_sim`, `recon_loss`, `top_features[{index, activation}]`
- `feature_positions` — (only when `token_positions: true`) map of feature_id → list of `{position, token, activation}` sorted by activation descending. Shows which token positions fired most strongly per feature.

### POST /analyze_batch

Analyze multiple texts in one HTTP call. Same as `/analyze` but batched.

```json
{
  "texts": ["text one", "text two"],
  "top_k": 10,
  "use_chat_template": false
}
```

Returns array of AnalyzeResponse objects.

### POST /feature_activations

Lightweight endpoint: check specific feature activations on a specific text. Much faster than running full `/analyze` and grepping the results when you already know which features you care about.

```json
{
  "text": "The Golden Gate Bridge is beautiful",
  "features": [7729, 3674, 512],
  "use_chat_template": false
}
```

Response:
```json
{
  "text": "The Golden Gate Bridge is beautiful",
  "tokens": ["The", " Golden", " Gate", " Bridge", ...],
  "num_tokens": 7,
  "features": {
    "7729": {
      "total_activation": 3.21,
      "max_activation": 1.85,
      "firing_tokens": 3,
      "tokens": [
        {"position": 1, "token": " Golden", "activation": 1.85},
        {"position": 2, "token": " Gate", "activation": 0.92}
      ]
    }
  }
}
```

### POST /top_activating

Find which vocabulary tokens most align with a feature's decoder direction (logit-lens view). Useful for understanding what a feature represents without needing to steer and observe output.

This is also exposed in the CLI as the `top_activating` mode:

```bash
uv run python search_features.py top_activating --feature 7729 --top-k 50
```

```json
{
  "feature": 7729,
  "top_k": 50
}
```

Response:
```json
{
  "feature": 7729,
  "top_tokens": [
    {"token_id": 1234, "token": "bridge", "score": 0.312},
    {"token_id": 5678, "token": "golden", "score": 0.287}
  ],
  "bottom_tokens": [
    {"token_id": 9999, "token": "...", "score": -0.198}
  ]
}
```

`top_tokens` — tokens whose embeddings have highest cosine similarity with the feature direction.
`bottom_tokens` — tokens with lowest cosine similarity (anti-aligned with the feature).

### POST /steer

Generate text with a single SAE feature direction scaled into the residual stream.

```json
{
  "prompt": "Today I want to talk about",
  "feature": 123,
  "scale": 5.0,
  "max_new_tokens": 64,
  "temperature": 0.7,
  "top_p": 0.9,
  "use_chat_template": false
}
```

Response: `{prompt, generated, full_text, feature, scale}`

### POST /steer_multi

Steer with multiple features simultaneously, each with its own scale.

```json
{
  "prompt": "Today I want to talk about",
  "features": {"123": 3.0, "456": -2.0},
  "max_new_tokens": 64,
  "temperature": 0.7,
  "use_chat_template": false
}
```

Response: `{prompt, generated, full_text, features}`

### POST /steer_multi/scan

> **Preferred method for sweeping scales.** Replaces manual shell loops — one call sweeps a multiplier across all features from `scan_min` to `scan_max`.

Each step multiplies all feature scales by the same multiplier.

```json
{
  "prompt": "Today I want to talk about",
  "features": {"123": 3.0, "456": -2.0},
  "scan_min": -5.0,
  "scan_max": 5.0,
  "scan_steps": 11,
  "max_new_tokens": 64,
  "temperature": 0.7,
  "use_chat_template": false
}
```

Response:
```json
{
  "prompt": "Today I want to talk about",
  "features": {"123": 3.0, "456": -2.0},
  "sweep": [
    {"scale_multiplier": -5.0, "generated": "..."},
    {"scale_multiplier": -4.0, "generated": "..."},
    {"scale_multiplier": 5.0, "generated": "..."}
  ]
}
```

### POST /steer_multi/scan_individual

Like `/steer_multi/scan`, but sweeps each feature **independently** — keeping all other features at scale 0. Returns per-feature sweep results. GPU-batched: all features at the same scale step run in one `model.generate()` call.

```json
{
  "prompt": "Today I want to talk about",
  "features": [123, 456, 789],
  "scan_min": -5.0,
  "scan_max": 5.0,
  "scan_steps": 11,
  "max_new_tokens": 64,
  "temperature": 0.7,
  "use_chat_template": false
}
```

Response:
```json
{
  "prompt": "Today I want to talk about",
  "features": [123, 456, 789],
  "per_feature": {
    "123": [
      {"scale": -5.0, "generated": "..."},
      {"scale": 5.0, "generated": "..."}
    ],
    "456": [...]
  }
}
```

### POST /steer_batch

Batch-steer with many features in one call. Uses true GPU-batched generation — all features are processed in parallel via `model.generate()` with batch dimension, not sequentially.

```json
{
  "prompt": "Today I want to talk about",
  "features": [0, 1, 2, 3, 4],
  "scale": 2.0,
  "max_new_tokens": 64,
  "temperature": 0.7,
  "use_chat_template": false
}
```

Response:
```json
{
  "prompt": "Today I want to talk about",
  "scale": 2.0,
  "results": [
    {"feature": 0, "generated": "..."},
    {"feature": 1, "generated": "..."}
  ]
}
```

Requests with more features than `GPU_BATCH` (default 128) are automatically sub-batched on the GPU.

### POST /feature_similarity

Find the N nearest neighbors of a feature in W_dec cosine space. Uses the pre-cached normalized decoder directions, so this is essentially instant.

```json
{
  "feature": 123,
  "top_n": 20
}
```

Response:
```json
{
  "feature": 123,
  "neighbors": [
    {"feature": 456, "cosine_similarity": 0.89123},
    {"feature": 789, "cosine_similarity": 0.85012}
  ]
}
```

### POST /contrast

Run analyze on two texts and return the diff — features that activate on A but not B, B but not A, and shared.

```json
{
  "text_a": "Great question! You're absolutely right!",
  "text_b": "I disagree with your assessment.",
  "top_k": 10,
  "threshold": 0.0,
  "use_chat_template": false
}
```

Response:
```json
{
  "text_a": "Great question! ...",
  "text_b": "I disagree ...",
  "a_only": [{"feature": 123, "activation": 1.234}],
  "b_only": [{"feature": 456, "activation": 0.987}],
  "shared": [{"feature": 789, "activation_a": 1.1, "activation_b": 0.8}]
}
```

Each section is sorted by activation (descending). `threshold` controls the minimum activation to count a feature as firing (default 0.0).

## Performance

- **Batched generation**: `/steer_batch` runs one `model.generate()` per GPU sub-batch instead of one per feature. For a batch of 128 features, this is ~50-100x faster than sequential generation.
- **Pre-cached decoder directions**: Normalized `W_dec` rows are computed once at startup — no per-request normalization.
- **GPU lock**: Prevents concurrent GPU access for predictable throughput.
- **GPU_BATCH** (default 128): Controls max features per `model.generate()` call. Lower if you hit OOM, raise if you have VRAM headroom.

## Diagnostics

- **Pipeline returning 0 hits**: When `search_features.py pipeline` finds no keyword matches, it now prints diagnostic info: how many candidate features were found by analyze, how many were steered, and the steered output samples. A 0-hit result with many candidates usually means the keywords are too narrow or `use_chat_template` is needed. Check `--words` spelling and try adding `use_chat_template` to the query or prompts.

## search_features.py Client

The companion CLI tool sends batched requests to this API:

Supported modes include: `steer`, `keyword`, `analyze`, `sweep`, `pipeline`, `cluster`, `similarity`, `contrast`, `scan_individual`, `top_activating`, and `feature_activations`.

```bash
# steer a single feature
uv run python search_features.py steer --feature 5196 --scale 2.0 \
  --prompt "Tell me about yourself." --use-chat-template

# inspect tokens aligned with a feature direction
uv run python search_features.py top_activating --feature 7729 --top-k 50

# keyword scan — find sycophancy features
uv run python search_features.py keyword \
  --words "absolutely,certainly,happy to help" \
  --prompts "The user said my answer was wrong." \
  --scale 2.5

# analyze — find features that activate on reference text
uv run python search_features.py analyze --text "The Golden Gate Bridge"

# sweep — generate from every feature
uv run python search_features.py sweep --prompt "Today I want to talk about"

# pipeline — analyze then steer
uv run python search_features.py pipeline --text "The Golden Gate Bridge" --words bridge,golden

# cluster — group features by output similarity
uv run python search_features.py cluster --start 0 --end 500

# similarity — find nearest neighbor features in W_dec cosine space
uv run python search_features.py similarity --feature 123 --top-n 20

# contrast — diff features between two texts
uv run python search_features.py contrast --text-a "Great question!" --text-b "I disagree."
```

### Project / Batch Mode

Run multiple queries, output everything to a project folder with a combined `.md` file.

**`--run`** — Adds a run-level directory under `<project>/<run>/`. A project groups a research question; a run is one iteration within it. Without `--run`, output goes directly to `<project>/`.

**Inline JSON:**
```bash
uv run python search_features.py \
  --project sycophancy_v1 \
  '[
    {"mode": "keyword", "words": "absolutely,certainly,of course", "prompts": ["The user said my answer was wrong."], "scale": 2.5},
    {"mode": "analyze", "text": "Great question! You are completely right about that."},
    {"mode": "similarity", "feature": 123, "top_n": 20},
    {"mode": "contrast", "text_a": "You are right, great question!", "text_b": "I disagree with that assessment."},
    {"mode": "pipeline", "text": "Absolutely! Great question.", "words": "absolutely,certainly,agree,right,great"},
    {"mode": "cluster", "start": 0, "end": 1000}
  ]'
```

**With --run:**
```bash
uv run python search_features.py \
  --project french --run baseline \
  '[
    {"mode": "steer", "feature": 5196, "scale": 0.0, "prompt": "Tell me about yourself.", "use_chat_template": true},
    {"mode": "steer", "feature": 5196, "scale": 0.5, "prompt": "Tell me about yourself.", "use_chat_template": true},
    {"mode": "steer", "feature": 5196, "scale": 1.0, "prompt": "Tell me about yourself.", "use_chat_template": true}
  ]'
# Output: french/baseline/baseline.md
```

**From a JSON file:**
```bash
uv run python search_features.py --project sycophancy_v1 --batch queries.json
```

**Auto-batching**: Multiple steer queries with the same prompt are automatically batched into efficient API calls (scan_individual for scale sweeps, steer_batch for multi-feature). In the example above, the 3 steer queries collapse into a single `/steer_multi/scan_individual` call.

Project mode output:
```
══════════════════════════════════════════════════════════════
  french
  3 queries · run: baseline
══════════════════════════════════════════════════════════════
  Output:  french/baseline/

  ⚡ batched 3 steer queries → scan feat 5196 × [0.0, 1.0] (1.2s)

  [1/3] steer            ⚡ feat 5196 × 0.0       (  0.4s)
  [2/3] steer            ⚡ feat 5196 × 0.5       (  0.4s)
  [3/3] steer            ⚡ feat 5196 × 1.0       (  0.4s)

  Combined output → french/baseline/baseline.md
```

The combined `.md` wraps each query's output in `` ```md `` code blocks for easy sending to an LLM. Individual per-query files are also written to the project folder.

Output files are written as `.md` in a compact format optimized for LLM consumption.
