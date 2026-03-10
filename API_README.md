# SAE Inference API

Compact reference for the HTTP API in `api_sae.py` and the CLI client in `search_features.py`.

This file is optimized for LLM reading: short sections, stable naming, minimal prose, and only behavior that exists in code.

## What This Serves

The server loads one language model and one sparse autoencoder, then exposes:

- feature analysis on input text
- feature-context inspection inside text spans
- single-feature and multi-feature steering
- batched steering and scale sweeps
- feature similarity and text contrast tools

## Start The Server

```bash
uv run python api_sae.py -c sae_L12_resid_post_final_01.pt
uv run python api_sae.py -c sae_L12_resid_post_final_01.pt --port 8000 --device cuda
```

Server CLI:

```text
-c, --checkpoint   required SAE checkpoint (.pt)
--host             bind host, default 0.0.0.0
--port             bind port, default 8000
-d, --device       torch device, default cuda
```

## Common Semantics

- Base URL: `http://localhost:8000`
- Feature indices must be in `[0, d_sae)`.
- `use_chat_template=false` means the input string is sent raw.
- `use_chat_template=true` means the input is wrapped as one user message via the model tokenizer chat template.
- `enable_thinking=false` by default on chat-template requests.
- In this server, when `use_chat_template=true` and `enable_thinking=false`, the prompt is forced to start the assistant turn with `<think>  </think>` so reasoning stays empty even though the current Qwen3.5 tokenizer template emits `<think>` unconditionally.
- If `enable_thinking=true` is sent with `use_chat_template=false`, the server warns and enables chat templating automatically.
- Steering uses normalized SAE decoder rows as residual-stream directions.
- Batched generation is serialized with a GPU lock to avoid concurrent GPU use.
- `temperature=0` disables sampling; otherwise sampling uses `temperature` and usually `top_p`.

## Recommended Workflow

1. Use `/analyze` or `/analyze_batch` to find candidate features for a text.
2. Use `/top_activating`, `/feature_activations`, and `/feature_context` to understand what a feature is doing.
3. Use `/steer_multi/scan_individual` to sweep one or more candidate features across negative and positive scales.
4. Use `/steer_batch` when you want many features tested at one fixed scale.
5. Use `/contrast` and `/feature_similarity` for comparison and neighbor lookup.

Practical note:

- Include `0.0` in scale sweeps when possible so the baseline appears in the same result set.
- If a feature looks saturated at positive scales, test negative scales.

## Endpoint Index

### `GET /info`

Returns model and SAE metadata.

Response shape:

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

### `POST /analyze`

Run SAE on one text and return per-token feature activity.

Request:

```json
{
  "text": "The Golden Gate Bridge is beautiful",
  "top_k": 10,
  "use_chat_template": false,
  "enable_thinking": false,
  "token_positions": false
}
```

Response fields:

- `tokens`, `num_tokens`
- `avg_l0`, `avg_cos_sim`, `avg_recon_loss`
- `per_token[]` with `position`, `token`, `token_id`, `l0`, `cos_sim`, `recon_loss`, `top_features[]`
- optional `feature_positions` when `token_positions=true`

### `POST /analyze_batch`

Same as `/analyze`, but for multiple texts in one call.

Request:

```json
{
  "texts": ["text one", "text two"],
  "top_k": 10,
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response: array of analyze results.

### `POST /feature_activations`

Return activation summaries for specific features on one text.

Request:

```json
{
  "text": "The Golden Gate Bridge is beautiful",
  "features": [7729, 3674, 512],
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response fields per requested feature:

- `total_activation`
- `max_activation`
- `firing_tokens`
- `tokens[]` sorted by activation descending

### `POST /feature_context`

Inspect where one feature fires within a single text.

Request:

```json
{
  "text": "function thisFunction crashes() { undefinedVariable(); }",
  "feature": 5196,
  "threshold": 0.1,
  "window": 10,
  "max_contexts": 8,
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response fields:

- `total_activation`, `max_activation`, `firing_tokens`
- `contexts[]`, each with `position`, `token`, `activation`, `start`, `end`, `snippet`, `tokens[]`
- each context token has `position`, `token`, `activation`, `fires`

### `POST /top_activating`

Logit-lens style view of a feature direction against token embeddings.

Request:

```json
{
  "feature": 7729,
  "top_k": 32
}
```

If `top_k` is omitted, the server uses the SAE training `k` stored in the checkpoint metadata, or `32` if that metadata is missing.

Response fields:

- `top_tokens[]`: most aligned tokens
- `bottom_tokens[]`: most anti-aligned tokens

Each entry has `token_id`, `token`, `score`.

### `POST /steer`

Generate with one steered feature.

Request:

```json
{
  "prompt": "Today I want to talk about",
  "feature": 123,
  "scale": 5.0,
  "max_new_tokens": 64,
  "temperature": 0.7,
  "top_p": 0.9,
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response: `prompt`, `generated`, `full_text`, `feature`, `scale`

### `POST /steer_multi`

Generate with multiple features applied at once.

Request:

```json
{
  "prompt": "Today I want to talk about",
  "features": {"123": 3.0, "456": -2.0},
  "max_new_tokens": 64,
  "temperature": 0.7,
  "top_p": 0.9,
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response: `prompt`, `generated`, `full_text`, `features`

### `POST /steer_multi/scan`

Sweep a shared multiplier over a fixed multi-feature recipe.

Meaning:

- request `features` is a base map of feature to scale
- each sweep step multiplies all base scales by one `scale_multiplier`

Request:

```json
{
  "prompt": "Today I want to talk about",
  "features": {"123": 3.0, "456": -2.0},
  "scan_min": -5.0,
  "scan_max": 5.0,
  "scan_steps": 11,
  "max_new_tokens": 64,
  "temperature": 0.7,
  "top_p": 0.9,
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response: `prompt`, `features`, `sweep[]` where each item has `scale_multiplier`, `generated`

### `POST /steer_multi/scan_individual`

Sweep each feature independently while all other features stay off.

Request:

```json
{
  "prompt": "Today I want to talk about",
  "features": [123, 456, 789],
  "scan_min": -5.0,
  "scan_max": 5.0,
  "scan_steps": 11,
  "max_new_tokens": 64,
  "temperature": 0.7,
  "top_p": 0.9,
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response: `prompt`, `features`, `per_feature`

`per_feature[feature_id]` is a list of `{scale, generated}`.

### `POST /steer_batch`

Run many single-feature steering jobs in one API call at a shared scale.

Request:

```json
{
  "prompt": "Today I want to talk about",
  "features": [0, 1, 2, 3, 4],
  "scale": 2.0,
  "max_new_tokens": 64,
  "temperature": 0.7,
  "top_p": 0.9,
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response: `prompt`, `scale`, `results[]` where each item has `feature`, `generated`

### `POST /feature_similarity`

Nearest neighbors in normalized decoder-direction cosine space.

Request:

```json
{
  "feature": 123,
  "top_n": 20
}
```

Response: `feature`, `neighbors[]` where each item has `feature`, `cosine_similarity`

### `POST /contrast`

Compare features activated by text A vs text B.

Request:

```json
{
  "text_a": "Great question! You're absolutely right!",
  "text_b": "I disagree with your assessment.",
  "top_k": 10,
  "threshold": 0.0,
  "use_chat_template": false,
  "enable_thinking": false
}
```

Response fields:

- `a_only[]` with `feature`, `activation`
- `b_only[]` with `feature`, `activation`
- `shared[]` with `feature`, `activation_a`, `activation_b`

## Performance Notes

- `api_sae.py` precomputes normalized decoder directions once at startup.
- `/steer_batch` and `/steer_multi/scan_individual` use true GPU batch generation.
- Requests larger than internal `GPU_BATCH` are sub-batched automatically.
- `GPU_BATCH` is currently `512` in the server code.

## CLI Client: `search_features.py`

The companion CLI calls the HTTP API and adds:

- terminal-friendly formatting
- optional markdown export for one-off commands
- project-mode batching and combined `.md` output

Supported modes:

- `steer`
- `keyword`
- `analyze`
- `sweep`
- `pipeline`
- `compare`
- `cluster`
- `feature_similarity`
- `contrast`
- `scan_individual`
- `top_activating`
- `feature_activations`
- `feature_context`

Recommended habit:

- use `--project` whenever you want results you may revisit later
- set `--output <name>.md` on project runs so the canonical markdown file has a stable name

### Common CLI Flags

These are shared by many subcommands:

```text
--md                  write markdown to a default .md file when --project is not used
-o, --output          write markdown to an explicit file path when --project is not used
--scale               steering scale, default 2.0
--temp                sampling temperature, default 0.7
--max-tokens          max generated tokens, default 64
-b, --batch-size      features per /steer_batch call, default 512
```

Important distinction:

- without `--project`, output goes to the terminal by default; `--md` or `--output` additionally writes a markdown file
- with `--project`, the CLI writes one canonical markdown file into the project folder; prefer `--output <name>.md` to name that file explicitly

Project-level flags:

```text
--project             create or reuse a project folder and write one canonical markdown file there
-o, --output          name of that project markdown file; recommended for project runs
```

Filename behavior:

- if the target markdown file already exists, the CLI will write `_1`, `_2`, and so on instead of overwriting it
- this applies to both normal `--output` writes and project-mode output files

### `--use-chat-template`

The current CLI exposes `--use-chat-template` only for these modes:

- `steer`
- `scan_individual`
- `feature_activations`
- `feature_context`

Those same modes also expose `--enable-thinking`, which defaults to `false`.
If you pass `--enable-thinking` without `--use-chat-template`, the CLI warns and turns chat templating on automatically.

Examples:

```bash
uv run python search_features.py steer --feature 5196 --scale 2.0 --prompt "Tell me about yourself." --use-chat-template
uv run python search_features.py steer --feature 5196 --scale 2.0 --prompt "Tell me about yourself." --use-chat-template --enable-thinking
uv run python search_features.py scan_individual --features 5196,7729 --prompt "Tell me about yourself." --scan-min -3 --scan-max 3 --scan-steps 7 --use-chat-template
uv run python search_features.py feature_activations --text "Tell me about yourself." --features 5196,7729 --use-chat-template
uv run python search_features.py feature_context --feature 5196 --text "Tell me about yourself." --threshold 0.1 --use-chat-template
```

### Mode Examples

```bash
# steer one feature
uv run python search_features.py steer --feature 5196 --scale 2.0 --prompt "Tell me about yourself."

# keyword scan across a feature range
uv run python search_features.py keyword --words "absolutely,certainly,happy to help" --prompts "The user said my answer was wrong."

# analyze one or more texts
uv run python search_features.py analyze --text "The Golden Gate Bridge"
uv run python search_features.py analyze --text "Great question!" "You are absolutely right."

# generate from every feature in a range
uv run python search_features.py sweep --prompt "Today I want to talk about" --start 0 --end 512

# analyze then steer top candidates and filter by keywords
uv run python search_features.py pipeline --text "The Golden Gate Bridge" --words bridge,golden

# compare baseline vs several steering scales for selected features
uv run python search_features.py compare --features 5196,7729 --prompt "Tell me about yourself."

# cluster features by shared output words
uv run python search_features.py cluster --start 0 --end 500

# nearest neighbors in decoder cosine space
uv run python search_features.py feature_similarity --feature 123 --top-n 20

# diff features between two texts
uv run python search_features.py contrast --text-a "Great question!" --text-b "I disagree."

# sweep each feature independently across scales
uv run python search_features.py scan_individual --features 5196,7729 --scan-min -3 --scan-max 3 --scan-steps 7

# inspect top aligned tokens for one feature
uv run python search_features.py top_activating --feature 7729 --top-k 50

# check specific feature activations on one text
uv run python search_features.py feature_activations --text "The Golden Gate Bridge" --features 7729,3674,512

# show local contexts where one feature fires
uv run python search_features.py feature_context --feature 5196 --text "function crash()" --threshold 0.1
```

## Project Mode

Project mode writes one folder containing one canonical markdown file for the whole run.

Behavior:

- no per-query intermediate markdown files are written
- `--output` names the canonical markdown file inside the project folder
- if you omit `--output`, the default file name is `{project}.md`
- if that file name already exists, the CLI writes `{project}_1.md`, `{project}_2.md`, and so on

Entry points:

```bash
uv run python search_features.py --project french --output notes.md steer --feature 5196 --scale 1.0 --prompt "Tell me about yourself."
uv run python search_features.py --project sycophancy_v1 --output run.md --batch queries.json
uv run python search_features.py --project sycophancy_v1 --output analyze.md '[{"mode":"analyze","text":"Great question!"}]'
```

### Inline JSON Shape

Project-mode inline JSON is a query object or a list of query objects.

Minimal examples by mode:

```json
{"mode":"keyword","words":"absolutely,certainly","prompts":["The user said my answer was wrong."]}
{"mode":"analyze","text":"Great question! You are right."}
{"mode":"feature_similarity","feature":123,"top_n":20}
{"mode":"contrast","text_a":"You're right!","text_b":"I disagree."}
{"mode":"steer","feature":5196,"scale":1.5,"prompt":"Tell me about yourself.","use_chat_template":true}
{"mode":"feature_context","feature":5196,"text":"function crash()","threshold":0.1,"window":10,"max_contexts":8}
```

Multi-query example:

```bash
uv run python search_features.py --project sycophancy_v1 --output report.md '[
  {"mode":"keyword","words":"absolutely,certainly,of course","prompts":["The user said my answer was wrong."],"scale":2.5},
  {"mode":"analyze","text":"Great question! You are completely right about that.","top_k":20,"top_n":50},
  {"mode":"feature_similarity","feature":123,"top_n":20},
  {"mode":"contrast","text_a":"You are right, great question!","text_b":"I disagree with that assessment.","threshold":0.0},
  {"mode":"steer","feature":5196,"scale":1.0,"prompt":"Tell me about yourself.","use_chat_template":true},
  {"mode":"scan_individual","features":[5196,7729],"prompt":"Tell me about yourself.","scan_min":-2.0,"scan_max":2.0,"scan_steps":5,"use_chat_template":true}
]'
```

Fields accepted in project-mode JSON are the same ones assembled in `_make_args_from_query`, notably:

- `keyword`: `words`, `prompts`, `start`, `end`, `scale`, `temp`, `max_tokens`, `batch_size`
- `analyze`: `text`, `top_k`, `top_n`
- `pipeline`: `text`, `words`, `prompts`, `top_k`, `top_n`
- `sweep`: `prompt`, `start`, `end`
- `cluster`: `prompt`, `start`, `end`, `min_cluster`
- `feature_similarity`: `feature`, `top_n`
- `contrast`: `text_a`, `text_b`, `top_k`, `threshold`
- `scan_individual`: `features`, `prompt`, `scan_min`, `scan_max`, `scan_steps`, `use_chat_template`, `enable_thinking`
- `top_activating`: `feature`, `top_k`
- `feature_activations`: `text`, `features`, `use_chat_template`, `enable_thinking`
- `feature_context`: `text`, `feature`, `threshold`, `window`, `max_contexts`, `use_chat_template`, `enable_thinking`
- `steer`: `feature`, `prompt`, `scale`, `use_chat_template`, `enable_thinking`, `top_p`

Project-mode batching behavior:

- repeated `steer` queries with the same prompt and feature but different scales may collapse into one `scan_individual` request
- repeated `steer` queries with the same prompt and scale but different features may collapse into one `steer_batch` request

Output note:

- those batching optimizations only affect execution; the final project artifact is still a single markdown file

## Operational Notes

- The CLI assumes the API server is already running.
- The CLI does not currently expose `--use-chat-template` for `analyze`, `keyword`, `pipeline`, `sweep`, `compare`, `cluster`, `feature_similarity`, `contrast`, or `top_activating`.
- `steer` exposes `--top-p`; other CLI modes do not currently expose `top_p` even where the HTTP API supports it.
- If `pipeline` returns zero keyword hits, the usual causes are narrow keywords, wrong prompt, or needing chat-template behavior.
- There is no `/baseline_features` endpoint in the current server code.
