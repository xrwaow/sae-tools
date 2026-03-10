# sae

Sparse autoencoder tooling for inspecting and steering language model activations.

This repo contains a small working stack:

- `train_sae.py`: train a TopK SAE on a hooked transformer activation stream.
- `infer_sae.py`: inspect which SAE features fire for each token in a prompt.
- `api_sae.py`: load a model and SAE once, then expose analysis and steering over HTTP.
- `search_features.py`: CLI for feature search, contrast, similarity, and report generation against the API.
- `dataset_utils.py`: small dataset inspection helper.

Most of the repo is centered on Qwen3.5 experiments, saved checkpoints, logs, and markdown notes from feature searches.

## Typical use

Train an SAE:

```bash
uv run python train_sae.py
```

Inspect a checkpoint on one prompt:

```bash
uv run python infer_sae.py -c checkpoints/<checkpoint>.pt -p "The Golden Gate Bridge is beautiful"
```

Run the API server:

```bash
uv run python api_sae.py -c checkpoints/<checkpoint>.pt
```

Query the server from the CLI:

```bash
uv run python search_features.py analyze --text "The Golden Gate Bridge is beautiful"
uv run python search_features.py feature_context --feature 7729 --text "The Golden Gate Bridge is beautiful"
```

## Files of note

- `API_README.md`: compact HTTP API reference.
- `checkpoints/`: saved SAE checkpoints.
- `logs/`: training logs.
- experiment folders (from `--project <name>`): saved markdown outputs from feature searches.