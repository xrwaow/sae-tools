"""
Automated SAE feature search — scan features to find ones that steer
generation toward specific topics, styles, or behaviors.

Uses /steer_batch for bulk operations — sends chunks of features in
one HTTP call so the GPU loop is tight with no network overhead.

Requires the API server running:
    uv run python api_sae.py -c sae_L12_resid_post_final_01.pt

Usage:
    # Single commands (unchanged)
    uv run python search_features.py keyword --words bridge,golden,francisco,orange
    uv run python search_features.py analyze --text "The Golden Gate Bridge is beautiful"
    uv run python search_features.py feature_context --feature 7729 --text "The Golden Gate Bridge is beautiful"
    uv run python search_features.py pipeline --text "The Golden Gate Bridge" --words bridge,golden
    uv run python search_features.py feature_similarity --feature 123 --top-n 20
    uv run python search_features.py contrast --text-a "Great question!" --text-b "I disagree."

        # Project mode: run multiple queries, write one combined .md in a folder
        uv run python search_features.py --project sycophancy_v1 --output report.md '[
      {"mode": "keyword", "words": "absolutely,certainly", "prompts": ["Tell me"], "scale": 2.5},
      {"mode": "analyze", "text": "Great question! You are right."},
    {"mode": "feature_similarity", "feature": 123},
      {"mode": "contrast", "text_a": "You're right!", "text_b": "I disagree."}
    ]'

    # Or from a JSON file
        uv run python search_features.py --project sycophancy_v1 --output report.md --batch queries.json
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

import cli_formatting as fmt

BASE = "http://localhost:8000"
TIMEOUT = 300
BATCH_SIZE = 64#8#64#128#256#512 # 256  # features per /steer_batch call — tune to your GPU VRAM / speed


# ─── API helpers ──────────────────────────────

_session: requests.Session | None = None


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        a = requests.adapters.HTTPAdapter(
            pool_connections=8, pool_maxsize=8, max_retries=2,
        )
        _session.mount("http://", a)
    return _session


def api_post(path: str, body: dict, timeout: int = TIMEOUT) -> dict | None:
    try:
        r = _get_session().post(f"{BASE}{path}", json=body, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        print(f"\n  {fmt.ERR}[ERROR]{fmt.RESET} Can't connect to {BASE}{path}")
        print(f"  {fmt.MUTED}Start the server:  uv run python api_sae.py -c <ckpt>{fmt.RESET}\n")
        sys.exit(1)
    except requests.HTTPError as e:
        try:
            detail = e.response.json()
        except Exception:
            detail = e.response.text[:200]
        print(f"\n  {fmt.WARN}[HTTP {e.response.status_code}]{fmt.RESET} {path}: {detail}")
        return None


def api_get(path: str) -> dict | None:
    try:
        r = _get_session().get(f"{BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def get_info() -> dict:
    info = api_get("/info")
    if not info:
        print(f"{fmt.ERR}[ERROR]{fmt.RESET} Can't reach /info — is the server running?")
        sys.exit(1)
    return info


def steer(prompt: str, feature: int, scale: float = 2.0,
                    max_tokens: int = 64, temp: float = 0.7,
                    use_chat_template: bool = False, enable_thinking: bool = False,
                    top_p: float = 0.9) -> str | None:
    data = api_post("/steer", {
        "prompt": prompt,
        "feature": feature,
        "scale": scale,
        "max_new_tokens": max_tokens,
        "temperature": temp,
                "use_chat_template": use_chat_template,
                "enable_thinking": enable_thinking,
                "top_p": top_p,
    })
    return data["generated"] if data else None


def steer_batch(prompt: str, features: list[int], scale: float = 2.0,
                max_tokens: int = 64, temp: float = 0.7) -> list[dict] | None:
    """Call /steer_batch — returns list of {feature, generated}."""
    data = api_post("/steer_batch", {
        "prompt": prompt,
        "features": features,
        "scale": scale,
        "max_new_tokens": max_tokens,
        "temperature": temp,
    })
    return data["results"] if data else None


def steer_multi(prompt: str, features: dict[int, float],
                max_tokens: int = 64, temp: float = 0.7) -> str | None:
    data = api_post("/steer_multi", {
        "prompt": prompt,
        "features": features,
        "max_new_tokens": max_tokens,
        "temperature": temp,
    })
    return data["generated"] if data else None


def analyze(text: str, top_k: int = 20) -> dict | None:
    return api_post("/analyze", {"text": text, "top_k": top_k})


def analyze_batch(texts: list[str], top_k: int = 20) -> list[dict] | None:
    return api_post("/analyze_batch", {"texts": texts, "top_k": top_k})


def feature_context_api(text: str, feature: int, threshold: float = 0.0,
                        window: int = 12, max_contexts: int = 20,
                        use_chat_template: bool = False,
                        enable_thinking: bool = False) -> dict | None:
    return api_post("/feature_context", {
        "text": text,
        "feature": feature,
        "threshold": threshold,
        "window": window,
        "max_contexts": max_contexts,
        "use_chat_template": use_chat_template,
        "enable_thinking": enable_thinking,
    })


def feature_similarity(feature: int, top_n: int = 20) -> dict | None:
    return api_post("/feature_similarity", {"feature": feature, "top_n": top_n})


def contrast_api(text_a: str, text_b: str, top_k: int = 20,
                 threshold: float = 0.0) -> dict | None:
    return api_post("/contrast", {"text_a": text_a, "text_b": text_b,
                                  "top_k": top_k, "threshold": threshold})


def _chunked(lst: list, n: int):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


# ─── Utilities ────────────────────────────────

def matches_any(text: str, words: list[str]) -> list[str]:
    """Return which keywords appear in text (case-insensitive)."""
    low = text.lower()
    return [w for w in words if w.lower() in low]


def progress(i: int, total: int, hits: int, width: int = 36, extra: str = ""):
    fmt.progress_line(i, total, hits, _t0, width=width, extra=extra)


_t0: float = 0  # set by each command


def _display_token(token: str) -> str:
    return token.replace("\n", "\\n").replace("\t", "\\t")


def _render_context_lines(tokens: list[dict], max_activation: float, width: int = 88) -> list[str]:
    """Wrap token snippets while preserving ANSI-highlighted activation spans."""
    lines: list[str] = []
    current = ""

    for tok in tokens:
        text = _display_token(tok["token"])
        piece = fmt.highlight_token(text, tok["activation"], max_activation) if tok["fires"] else text

        if current and fmt.display_width(current) + fmt.display_width(piece) > width:
            lines.append(current)
            current = piece
        else:
            current += piece

    if current:
        lines.append(current)
    return lines


def _context_hits(context_tokens: list[dict], threshold: float) -> list[str]:
    hits = []
    for tok in context_tokens:
        if tok["activation"] > threshold:
            hits.append(f"{tok['position']}:{repr(_display_token(tok['token']))}={tok['activation']:.3f}")
    return hits


def _resolve_chat_template_flags(
    use_chat_template: bool,
    enable_thinking: bool,
    mode: str,
) -> tuple[bool, bool]:
    if enable_thinking and not use_chat_template:
        print(
            f"  {fmt.WARN}[WARN]{fmt.RESET} {mode}: --enable-thinking requires --use-chat-template; enabling chat template."
        )
        use_chat_template = True
    return use_chat_template, enable_thinking


def _maybe_write_md(args, md_lines: list[str], stem: str) -> str | None:
    out_path = getattr(args, "output", None)
    if not out_path and not getattr(args, "md", False):
        return None
    if not out_path:
        out_path = f"{stem}_{int(time.time())}.md"
    path = _next_available_path(Path(out_path))
    _write_md(path, md_lines)
    return str(path)


def _next_available_path(path: Path) -> Path:
    if not path.exists():
        return path

    suffix = path.suffix
    stem = path.name[:-len(suffix)] if suffix else path.name
    counter = 1

    while True:
        candidate = path.with_name(f"{stem}_{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def _write_md(path: Path, md_lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(md_lines))


def _ensure_md_suffix(path: Path) -> Path:
    if path.suffix:
        return path
    return path.with_name(f"{path.name}.md")


def _project_output_path(project_name: str, out_dir: Path, output_name: str | None) -> Path:
    if output_name:
        path = Path(output_name)
        if not path.is_absolute():
            path = out_dir / path
    else:
        path = out_dir / project_name

    path = _ensure_md_suffix(path)
    return _next_available_path(path)


def _append_project_block(all_blocks: list[str], label: str, md_lines: list[str]) -> None:
    all_blocks.append(f"## {label}")
    all_blocks.append("")
    for line in md_lines:
        if line.startswith("#"):
            all_blocks.append(f"#{line}")
        else:
            all_blocks.append(line)
    all_blocks.append("")


def _extract_sample(md_lines: list[str]) -> str | None:
    if not md_lines:
        return None
    if md_lines[0] == "# steer" and md_lines:
        return fmt.trunc(md_lines[-1], 72)
    for line in md_lines:
        if line.startswith("> "):
            return fmt.trunc(line[2:], 72)
    return None


# ═══════════════════════════════════════════════
# MODE: keyword — steer with each feature, check for keywords
# ═══════════════════════════════════════════════

def cmd_keyword(args):
    """Returns (md_lines, summary_str) for project mode, or writes file directly."""
    global _t0
    info = get_info()
    d_sae = info["d_sae"]
    words = [w.strip() for w in args.words.split(",") if w.strip()]
    prompts = args.prompts or ["Today, I want to talk about"]
    scale = args.scale
    start = args.start
    end = args.end or d_sae
    end = min(end, d_sae)
    temp = args.temp
    max_tokens = args.max_tokens
    batch_sz = args.batch_size

    all_feats = list(range(start, end))
    total = len(all_feats)
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if not quiet:
        fmt.section(f"keyword scan · [{start}, {end})")
        fmt.kv("model", info['model_id'])
        fmt.kv("scale / temp", f"{scale} / {temp}")
        fmt.kv("keywords", ", ".join(words))
        for p in prompts:
            fmt.kv("prompt", fmt.trunc(p))
        fmt.kv("batch size", f"{batch_sz}  ({(total + batch_sz - 1) // batch_sz} batches)")
        print()

    hits: list[dict] = []
    done = 0
    n_batches = (total + batch_sz - 1) // batch_sz
    batch_num = 0
    _t0 = time.time()

    for prompt in prompts:
        for chunk in _chunked(all_feats, batch_sz):
            batch_num += 1
            if show_progress:
                print(f"\r  batch {batch_num}/{n_batches * len(prompts)}  feats [{chunk[0]}..{chunk[-1]}]  "
                      f"sending {len(chunk)} features ...", end="", flush=True)

            results = steer_batch(prompt, chunk, scale=scale,
                                  max_tokens=max_tokens, temp=temp)
            if results is None:
                done += len(chunk)
                continue

            for r in results:
                matched = matches_any(r["generated"], words)
                if matched:
                    rec = {
                        "feature": r["feature"],
                        "prompt": prompt,
                        "output": r["generated"].strip(),
                        "matched_words": matched,
                        "scale": scale,
                    }
                    hits.append(rec)
                    if not quiet:
                        print(f"\r  {fmt.OK}✓{fmt.RESET} {fmt.feat_label(r['feature'])}"
                              f"  matched={fmt.FEAT}{matched}{fmt.RESET}              ")
                        print(f"    {fmt.DIM}{r['generated'].strip()[:120]}{fmt.RESET}")

            done += len(chunk)
            if show_progress:
                progress(done, total * len(prompts), len(hits))

    elapsed = time.time() - _t0
    if show_progress:
        progress(total * len(prompts), total * len(prompts), len(hits))
        print(f"\n  Done in {elapsed:.1f}s  ({total * len(prompts) / elapsed:.1f} feat/s)")

    md = [
        "# keyword scan",
        f"model: {info['model_id']} | d_sae: {d_sae} | scale: {scale} | temp: {temp}",
        f"range: [{start}, {end})",
        f"keywords: {', '.join(words)}",
        "prompts:",
    ]
    for p in prompts:
        md.append(f"- {p}")
    md.append(f"total_scanned: {total * len(prompts)} | hits: {len(hits)}")
    md.append("")
    for h in hits:
        md.append(f"## feat {h['feature']} | matched: {', '.join(h['matched_words'])}")
        md.append(f"prompt: {h['prompt']}")
        md.append(f"> {' '.join(h['output'].split())}")
        md.append("")

    summary = f"{len(hits)} hits"

    if not quiet:
        if hits:
            fmt.section(f"{len(hits)} hits")
            print(f"  {'feat':>6s}  {'words':<30s}  output")
            print(f"  {fmt.DIM}{'─'*6}  {'─'*30}  {'─'*60}{fmt.RESET}")
            for h in hits:
                wds = ", ".join(h["matched_words"])
                print(f"  {fmt.FEAT}{h['feature']:>6d}{fmt.RESET}  {wds:<30s}  {fmt.DIM}{h['output'][:60]}{fmt.RESET}")
            out_path = _maybe_write_md(args, md, "keyword_hits")
            if out_path:
                print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}")
        else:
            print(f"\n  {fmt.WARN}No hits found.{fmt.RESET}")
        print()

    return md, summary


# ═══════════════════════════════════════════════
# MODE: analyze — find features that activate on reference text
# ═══════════════════════════════════════════════

def cmd_analyze(args):
    info = get_info()
    texts = args.text  # list from nargs="+"
    top_k = args.top_k
    quiet = getattr(args, '_quiet', False)

    if not quiet:
        fmt.section(f"analyze · {len(texts)} text(s)")
        fmt.kv("model", info['model_id'])
        fmt.kv("top_k", str(top_k))
        print()

    feat_score: defaultdict[int, float] = defaultdict(float)
    feat_count: defaultdict[int, int] = defaultdict(int)
    feat_texts: defaultdict[int, list] = defaultdict(list)

    # Batch all texts in one call if possible
    if len(texts) > 1:
        batch_results = analyze_batch(texts, top_k=top_k)
    else:
        batch_results = None

    for idx, text in enumerate(texts):
        if batch_results and idx < len(batch_results):
            data = batch_results[idx]
        else:
            data = analyze(text, top_k=top_k)

        if not data:
            if not quiet:
                print(f"  {fmt.WARN}[WARN]{fmt.RESET} analyze failed for: {text[:60]}")
            continue

        if not quiet:
            print(
                f"  {fmt.TOKEN}\"{text[:70]}\"{fmt.RESET}  {fmt.MUTED}→{fmt.RESET}  "
                f"{data['num_tokens']} tokens, avg_l0={data['avg_l0']:.1f}"
            )

        for tok_info in data["per_token"]:
            for feat in tok_info["top_features"]:
                fid = feat["index"]
                act = feat["activation"]
                feat_score[fid] += act
                feat_count[fid] += 1
                feat_texts[fid].append((text[:40], tok_info["token"], act))

    if not feat_score:
        if not quiet:
            print(f"  {fmt.WARN}No features found.{fmt.RESET}")
        return ["# analyze results", "No features found."], "0 feats"

    ranked = sorted(feat_score.items(), key=lambda x: -x[1])
    n_show = min(args.top_n, len(ranked))

    if not quiet:
        fmt.section(f"top {n_show} features by total activation")
        print(f"  {'feat':>6s}  {'total_act':>10s}  {'count':>5s}  sample tokens")
        print(f"  {fmt.DIM}{'─'*6}  {'─'*10}  {'─'*5}  {'─'*50}{fmt.RESET}")

        max_score = ranked[0][1]
        for fid, score in ranked[:n_show]:
            samples = feat_texts[fid][:4]
            sample_str = "  ".join(f"{repr(tok)}:{act:.2f}" for _, tok, act in samples)
            print(
                f"  {fmt.FEAT}{fid:>6d}{fmt.RESET}  {fmt.act_value(score, max_score, '>10.3f')}  "
                f"{feat_count[fid]:>5d}  {fmt.DIM}{sample_str[:60]}{fmt.RESET}"
            )

    md = [
        "# analyze results",
        f"model: {info['model_id']} | d_sae: {info['d_sae']}",
        f"top_k: {top_k} | total_features_found: {len(ranked)}",
        "texts:",
    ]
    for t in texts:
        md.append(f"- {t}")
    md.append("")
    md.append(f"## ranked features ({len(ranked)} total)")
    md.append("")
    for fid, score in ranked:
        md.append(f"feat {fid} | act: {score:.3f} | count: {feat_count[fid]}")

    summary = f"{len(ranked)} feats"

    if not quiet:
        out_path = _maybe_write_md(args, md, "analyze_hits")
        if out_path:
            print(f"\n  {fmt.DIM}Full ranking ({len(ranked)} features) → {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: sweep — generate from ALL features, save everything
# ═══════════════════════════════════════════════

def cmd_sweep(args):
    global _t0
    info = get_info()
    d_sae = info["d_sae"]
    prompt = args.prompt
    scale = args.scale
    start = args.start
    end = args.end or d_sae
    end = min(end, d_sae)
    batch_sz = args.batch_size
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    all_feats = list(range(start, end))
    total = len(all_feats)

    if not quiet:
        fmt.section(f"sweep · [{start}, {end})")
        fmt.kv("prompt", fmt.trunc(prompt))
        fmt.kv("scale", str(scale))
        fmt.kv("batch size", f"{batch_sz}  ({(total + batch_sz - 1) // batch_sz} batches)")
        print()

    done = 0
    _t0 = time.time()
    n_batches = (total + batch_sz - 1) // batch_sz
    batch_num = 0
    md_lines = [f"# sweep", f"prompt: {prompt} | scale: {scale} | range: [{start}, {end})", ""]

    for chunk in _chunked(all_feats, batch_sz):
        batch_num += 1
        if show_progress:
            print(f"\r  batch {batch_num}/{n_batches}  feats [{chunk[0]}..{chunk[-1]}] ...",
                  end="", flush=True)

        results = steer_batch(prompt, chunk, scale=scale,
                              max_tokens=args.max_tokens, temp=args.temp)
        if results:
            for r in results:
                md_lines.append(f"## {r['feature']}")
                md_lines.append(r['generated'].strip())
                md_lines.append("")

        done += len(chunk)
        if show_progress:
            progress(done, total, done)

    elapsed = time.time() - _t0
    if not quiet:
        out_path = _maybe_write_md(args, md_lines, "sweep")
        if out_path:
            print(f"\n\n  {fmt.OK}Done{fmt.RESET} — {total} outputs → {fmt.DIM}{out_path}{fmt.RESET}  ({elapsed:.1f}s, {total/elapsed:.1f} feat/s)\n")
        else:
            print(f"\n\n  {fmt.OK}Done{fmt.RESET} — {total} outputs  ({elapsed:.1f}s, {total/elapsed:.1f} feat/s)\n")

    return md_lines, f"{total} feats"


# ═══════════════════════════════════════════════
# MODE: pipeline — analyze reference texts, then steer with top features
# ═══════════════════════════════════════════════

def cmd_pipeline(args):
    """
    1. Analyze reference text(s) to find which features activate most.
    2. Steer generation with each top feature (batched).
    3. Optionally filter steered output by keywords.
    """
    global _t0
    info = get_info()
    texts = args.text
    words = [w.strip() for w in args.words.split(",")] if args.words else []
    top_k_analyze = args.top_k
    top_n_steer = args.top_n
    scale = args.scale
    prompts = args.prompts or ["Today, I want to talk about"]
    batch_sz = args.batch_size
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if not quiet:
        fmt.section(f"pipeline · {len(texts)} text(s)")
        fmt.kv("model", info['model_id'])
        fmt.kv("analyze top_k", str(top_k_analyze))
        if words:
            fmt.kv("steer top_n", f"{top_n_steer}, filter by: {', '.join(words)}")
        else:
            fmt.kv("steer top_n", f"{top_n_steer} (no keyword filter)")
        print()

    # ── Step 1: analyze (batched) ──
    if show_progress:
        print(f"  analyzing {len(texts)} text(s) ...", end="", flush=True)

    feat_score: defaultdict[int, float] = defaultdict(float)

    if len(texts) > 1:
        batch_results = analyze_batch(texts, top_k=top_k_analyze)
    else:
        batch_results = None

    for idx, text in enumerate(texts):
        data = batch_results[idx] if (batch_results and idx < len(batch_results)) else analyze(text, top_k=top_k_analyze)
        if not data:
            continue
        if not quiet:
            print(f"  analyzed: \"{text[:60]}\"  ({data['num_tokens']} tokens)")
        for tok_info in data["per_token"]:
            for feat in tok_info["top_features"]:
                feat_score[feat["index"]] += feat["activation"]

    ranked = sorted(feat_score.items(), key=lambda x: -x[1])
    candidate_feats = [fid for fid, _ in ranked[:top_n_steer]]
    if show_progress:
        print(f"\r  {len(candidate_feats)} candidate features from analyze          ")
    if not quiet:
        print(f"  Top {len(candidate_feats)} candidate features: {candidate_feats[:20]}{'...' if len(candidate_feats) > 20 else ''}\n")

    # ── Step 2: steer & filter (batched) ──
    hits: list[dict] = []
    steered_total = 0
    steered_samples: list[str] = []  # keep samples for diagnostics
    n_batches = (len(candidate_feats) + batch_sz - 1) // batch_sz
    batch_num = 0
    _t0 = time.time()

    for prompt in prompts:
        for chunk in _chunked(candidate_feats, batch_sz):
            batch_num += 1
            if show_progress:
                print(f"\r  steer batch {batch_num}/{n_batches * len(prompts)}  "
                      f"feats [{chunk[0]}..{chunk[-1]}] ...", end="", flush=True)

            results = steer_batch(prompt, chunk, scale=scale,
                                  max_tokens=args.max_tokens, temp=args.temp)
            if results is None:
                continue

            if not quiet:
                print()  # newline after batch status

            for r in results:
                out = r["generated"]
                steered_total += 1
                matched = matches_any(out, words) if words else []
                is_hit = not words or len(matched) > 0

                # Keep a few samples for diagnostics
                if len(steered_samples) < 5:
                    steered_samples.append((r["feature"], fmt.trunc(out, 92)))

                if not quiet:
                    tag = f"{fmt.OK}✓{fmt.RESET}" if is_hit else " "
                    print(f"  {tag} {fmt.feat_text(r['feature'], fmt.trunc(out, 80))}")

                if is_hit:
                    hits.append({
                        "feature": r["feature"],
                        "activation_score": round(feat_score[r["feature"]], 3),
                        "prompt": prompt,
                        "output": out.strip(),
                        "matched_words": matched,
                        "scale": scale,
                    })

            if show_progress:
                done = min(batch_num * batch_sz, len(candidate_feats) * len(prompts))
                progress(done, len(candidate_feats) * len(prompts), len(hits))

    elapsed = time.time() - _t0
    if show_progress:
        print(f"\n  Steering done in {elapsed:.1f}s")

    md = [
        "# pipeline results",
        f"model: {info['model_id']} | d_sae: {info['d_sae']} | scale: {scale}",
        "analyzed texts:",
    ]
    for t in texts:
        md.append(f"- {t}")
    if words:
        md.append(f"keywords: {', '.join(words)}")
    md.append(f"candidates: {len(candidate_feats)} | steered: {steered_total} | hits: {len(hits)}")
    md.append("")
    for h in hits:
        matched_str = f" | matched: {', '.join(h['matched_words'])}" if h['matched_words'] else ""
        md.append(f"## feat {h['feature']} | act_score: {h['activation_score']}{matched_str}")
        md.append(f"prompt: {h['prompt']}")
        md.append(f"> {' '.join(h['output'].split())}")
        md.append("")

    summary = f"{len(hits)} hits"

    if not quiet:
        if hits:
            out_path = _maybe_write_md(args, md, "pipeline_hits")
            if out_path:
                print(f"  {len(hits)} hits → {out_path}")
        else:
            fmt.section("pipeline diagnostics")
            fmt.kv("analyzed", f"{len(texts)} text(s), {len(ranked)} unique features")
            fmt.kv("selected", f"top {len(candidate_feats)} candidates for steering")
            fmt.kv("steered", f"{steered_total} (feature × prompt) combinations")
            if words:
                fmt.kv("keywords", str(words))
                print(f"  {fmt.WARN}None of the {steered_total} outputs matched any keyword.{fmt.RESET}")
            else:
                print(f"  {fmt.WARN}No keywords specified — all outputs counted as hits (still 0?).{fmt.RESET}")
            if steered_samples:
                print()
                print(f"  {fmt.DIM}sample outputs{fmt.RESET}")
                for feature_id, sample_text in steered_samples[:3]:
                    print(f"    {fmt.feat_text(feature_id, sample_text)}")
            print()
            if not candidate_feats:
                print(f"  {fmt.WARN}No features activated on the reference text.{fmt.RESET}")
                print(f"  {fmt.MUTED}Try different text or increase --top-k.{fmt.RESET}")
            else:
                print(f"  {fmt.MUTED}Try broader keywords, different prompts, higher scale,{fmt.RESET}")
                print(f"  {fmt.MUTED}or add use_chat_template to the query.{fmt.RESET}")
        print()

    # Also print diagnostics in quiet mode (project mode) when 0 hits
    if quiet and len(hits) == 0 and show_progress:
        print(f"\n    [diag] {len(ranked)} feats found, {len(candidate_feats)} candidates, "
              f"{steered_total} steered, 0 matched keywords={words[:5] if words else '(none)'}")
        if steered_samples:
            feature_id, sample_text = steered_samples[0]
            print(f"    [diag] feat {feature_id}: {sample_text}")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: compare — generate with vs. without each feature
# ═══════════════════════════════════════════════

def cmd_compare(args):
    """For each candidate feature, generate with and without steering to see the diff."""
    info = get_info()
    feats = args.features if isinstance(args.features, list) else [int(f.strip()) for f in args.features.split(",")]
    prompt = args.prompt
    scale = args.scale
    quiet = getattr(args, '_quiet', False)

    if not quiet:
        fmt.section(f"compare · {len(feats)} features")
        fmt.kv("prompt", fmt.trunc(prompt))
        fmt.kv("scale", str(scale))
        print()

    # Baseline (no steering, scale=0)
    baseline = steer(prompt, feats[0], scale=0.0,
                     max_tokens=args.max_tokens, temp=0.01)
    baseline_text = fmt.trunc(baseline, 100) if baseline else "(failed)"
    if not quiet:
        print(f"  {fmt.pad_display('BASELINE', 12)}  {baseline_text}\n")
        print(f"  {'─'*80}")

    md = [
        "# compare",
        f"model: {info['model_id']}",
        f"prompt: {repr(prompt)}",
        f"scale: {scale}",
        f"features: {', '.join(str(f) for f in feats)}",
        "",
        "## baseline",
        "",
        baseline if baseline else "(failed)",
        "",
    ]

    for feat_id in feats:
        md.append(f"## feat {feat_id}")
        md.append("")
        for s in [scale * 0.5, scale, scale * 2.0]:
            out = steer(prompt, feat_id, scale=s,
                        max_tokens=args.max_tokens, temp=args.temp)
            if out is None:
                md.append(f"scale {s}: (failed)")
                continue
            truncated = fmt.trunc(out, 100)
            md.append(f"scale {s}")
            md.append(out.strip())
            md.append("")
            if not quiet:
                print(f"  {fmt.feat_text(feat_id, f'×{s:<5.1f}  {truncated}')}")
        if md[-1] != "":
            md.append("")
        if not quiet:
            print()

    if not quiet:
        out_path = _maybe_write_md(args, md, "compare")
        if out_path:
            print(f"  {fmt.DIM}→ {out_path}{fmt.RESET}")
        print()

    return md, f"{len(feats)} feats"


# ═══════════════════════════════════════════════
# MODE: cluster — group features by output similarity
# ═══════════════════════════════════════════════

def cmd_cluster(args):
    """
    Quick-and-dirty clustering: generate with each feature in a range,
    group by shared keywords in the output.
    """
    global _t0
    info = get_info()
    d_sae = info["d_sae"]
    prompt = args.prompt
    scale = args.scale
    start = args.start
    end = args.end or min(start + 500, d_sae)
    end = min(end, d_sae)
    batch_sz = args.batch_size
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    all_feats = list(range(start, end))
    total = len(all_feats)

    if not quiet:
        fmt.section(f"cluster · [{start}, {end})")
        fmt.kv("prompt", fmt.trunc(prompt))
        fmt.kv("scale", str(scale))
        fmt.kv("batch size", str(batch_sz))
        print()

    word_feats: defaultdict[str, list[int]] = defaultdict(list)
    _stopwords = {"this", "that", "with", "from", "have", "been", "will",
                  "they", "them", "their", "there", "were", "what", "when",
                  "which", "would", "could", "about", "into", "more", "some",
                  "than", "just", "also", "very", "most", "only", "then",
                  "other", "after", "before", "between"}
    done = 0
    _t0 = time.time()
    n_batches = (total + batch_sz - 1) // batch_sz
    batch_num = 0

    for chunk in _chunked(all_feats, batch_sz):
        batch_num += 1
        if show_progress:
            print(f"\r  batch {batch_num}/{n_batches}  feats [{chunk[0]}..{chunk[-1]}] ...",
                  end="", flush=True)

        results = steer_batch(prompt, chunk, scale=scale,
                              max_tokens=args.max_tokens, temp=0.01)
        if results:
            for r in results:
                tokens = set(re.findall(r"[a-zA-Z]{4,}", r["generated"].lower()))
                tokens -= _stopwords
                for w in tokens:
                    word_feats[w].append(r["feature"])

        done += len(chunk)
        if show_progress:
            progress(done, total, sum(len(v) for v in word_feats.values()))

    elapsed = time.time() - _t0
    if show_progress:
        print(f"\n  Done in {elapsed:.1f}s  ({total/elapsed:.1f} feat/s)\n")

    # Show clusters with ≥ threshold features
    threshold = args.min_cluster
    clusters = {w: feats for w, feats in word_feats.items() if len(feats) >= threshold}
    clusters = dict(sorted(clusters.items(), key=lambda x: -len(x[1])))

    if not quiet:
        fmt.section(f"clusters ≥{threshold} features")
        print(f"  {fmt.pad_display('keyword', 20)}  {'count':>5s}  feature ids")
        print(f"  {fmt.DIM}{'─'*20}  {'─'*5}  {'─'*50}{fmt.RESET}")
        for word, feats in list(clusters.items())[:50]:
            feat_str = ", ".join(str(f) for f in feats[:15])
            if len(feats) > 15:
                feat_str += f", ... (+{len(feats)-15})"
            print(
                f"  {fmt.pad_display(fmt.fit_display(word, 20), 20)}  "
                f"{fmt.FEAT}{len(feats):>5d}{fmt.RESET}  {fmt.DIM}{feat_str}{fmt.RESET}"
            )

    md = [
        "# cluster results",
        f"range: [{start}, {end}) | prompt: {prompt} | scale: {scale}",
        f"min_cluster: {threshold} | clusters: {len(clusters)}",
        "",
    ]
    for word, feats in clusters.items():
        md.append(f"## {word} ({len(feats)})")
        md.append(", ".join(str(f) for f in feats))
        md.append("")

    summary = f"{len(clusters)} clusters"

    if not quiet:
        out_path = _maybe_write_md(args, md, "clusters")
        if out_path:
            print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: feature_similarity — nearest neighbors in W_dec cosine space
# ═══════════════════════════════════════════════

def cmd_feature_similarity(args):
    info = get_info()
    feature = args.feature
    top_n = args.top_n
    quiet = getattr(args, '_quiet', False)

    if not quiet:
        fmt.section(f"feature similarity · feat {feature}")
        fmt.kv("model", info['model_id'])
        fmt.kv("top_n", str(top_n))
        print()

    data = feature_similarity(feature, top_n=top_n)
    if not data:
        if not quiet:
            print(f"  {fmt.ERR}[ERROR] feature_similarity request failed{fmt.RESET}")
        return ["# feature similarity", "request failed"], "error"

    if not quiet:
        print(f"  {'rank':>4s}  {'feat':>6s}  {'cos_sim':>8s}")
        print(f"  {fmt.DIM}{'─'*4}  {'─'*6}  {'─'*8}{fmt.RESET}")
        for i, nb in enumerate(data["neighbors"]):
            print(f"  {i+1:>4d}  {fmt.FEAT}{nb['feature']:>6d}{fmt.RESET}  {nb['cosine_similarity']:>8.5f}")

    md = [
        "# feature similarity",
        f"source feature: {feature}",
        f"top_n: {top_n}",
        "",
        "## nearest neighbors",
        "",
    ]
    for i, nb in enumerate(data["neighbors"]):
        md.append(f"{i+1}. feat {nb['feature']} | cos_sim: {nb['cosine_similarity']:.5f}")

    summary = f"{len(data['neighbors'])} neighbors"

    if not quiet:
        out_path = _maybe_write_md(args, md, f"feature_similarity_{feature}")
        if out_path:
            print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: contrast — diff features between two texts
# ═══════════════════════════════════════════════

def cmd_contrast(args):
    info = get_info()
    text_a = args.text_a
    text_b = args.text_b
    top_k = args.top_k
    threshold = getattr(args, 'threshold', 0.0)
    quiet = getattr(args, '_quiet', False)

    if not quiet:
        fmt.section("contrast")
        fmt.kv("A", fmt.trunc(text_a, 72))
        fmt.kv("B", fmt.trunc(text_b, 72))
        fmt.kv("top_k / threshold", f"{top_k} / {threshold}")
        print()

    data = contrast_api(text_a, text_b, top_k=top_k, threshold=threshold)
    if not data:
        if not quiet:
            print(f"  {fmt.ERR}[ERROR] contrast request failed{fmt.RESET}")
        return ["# contrast", "request failed"], "error"

    a_only = data["a_only"]
    b_only = data["b_only"]
    shared = data["shared"]

    if not quiet:
        print(f"  A-only: {fmt.FEAT}{len(a_only)}{fmt.RESET} features")
        print(f"  B-only: {fmt.FEAT}{len(b_only)}{fmt.RESET} features")
        print(f"  Shared: {fmt.FEAT}{len(shared)}{fmt.RESET} features\n")

        if a_only:
            print(f"  {fmt.DIM}A-only (top 10):{fmt.RESET}")
            max_a = max(f["activation"] for f in a_only[:10])
            for f in a_only[:10]:
                print(f"    {fmt.feat_label(f['feature'])}  act={fmt.act_value(f['activation'], max_a, '.5f')}")
        if b_only:
            print(f"  {fmt.DIM}B-only (top 10):{fmt.RESET}")
            max_b = max(f["activation"] for f in b_only[:10])
            for f in b_only[:10]:
                print(f"    {fmt.feat_label(f['feature'])}  act={fmt.act_value(f['activation'], max_b, '.5f')}")

    md = [
        "# contrast results",
        f"text_a: {text_a}",
        f"text_b: {text_b}",
        "",
        f"## A-only ({len(a_only)} features)",
        "",
    ]
    for f in a_only:
        md.append(f"feat {f['feature']} | act: {f['activation']:.5f}")
    md.append("")
    md.append(f"## B-only ({len(b_only)} features)")
    md.append("")
    for f in b_only:
        md.append(f"feat {f['feature']} | act: {f['activation']:.5f}")
    md.append("")
    md.append(f"## shared ({len(shared)} features)")
    md.append("")
    for f in shared:
        md.append(f"feat {f['feature']} | act_a: {f['activation_a']:.5f} | act_b: {f['activation_b']:.5f}")

    summary = f"{len(a_only)}A {len(b_only)}B {len(shared)}sh"

    if not quiet:
        out_path = _maybe_write_md(args, md, "contrast")
        if out_path:
            print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: scan_individual — sweep each feature independently
# ═══════════════════════════════════════════════

def cmd_scan_individual(args):
    """Sweep each feature independently across a scale range."""
    info = get_info()
    features = args.features
    prompt = args.prompt
    scan_min = args.scan_min
    scan_max = args.scan_max
    scan_steps = args.scan_steps
    max_tokens = args.max_tokens
    temp = args.temp
    use_chat = getattr(args, 'use_chat_template', False)
    enable_thinking = getattr(args, 'enable_thinking', False)
    use_chat, enable_thinking = _resolve_chat_template_flags(use_chat, enable_thinking, "scan_individual")
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if not quiet:
        fmt.section(f"scan individual · {len(features)} features")
        fmt.kv("model", info['model_id'])
        fmt.kv("scale range", f"[{scan_min}, {scan_max}] in {scan_steps} steps")
        fmt.kv("prompt", fmt.trunc(prompt))
        fmt.kv("chat_template", "yes" if use_chat else "no")
        if use_chat:
            fmt.kv("enable_thinking", "yes" if enable_thinking else "no")
        print()

    SCAN_CHUNK = 32  # features per HTTP call for parallel pipelining
    per_feature: dict = {}

    if len(features) > SCAN_CHUNK:
        # Split into chunks and pipeline HTTP requests via threads
        chunks = list(_chunked(features, SCAN_CHUNK))
        if show_progress:
            print(f"  splitting into {len(chunks)} chunks of ≤{SCAN_CHUNK} features ...")

        body_template = {
            "prompt": prompt,
            "scan_min": scan_min,
            "scan_max": scan_max,
            "scan_steps": scan_steps,
            "max_new_tokens": max_tokens,
            "temperature": temp,
            "use_chat_template": use_chat,
            "enable_thinking": enable_thinking,
        }

        def _post_chunk(chunk):
            body = {**body_template, "features": chunk}
            return api_post("/steer_multi/scan_individual", body)

        done_chunks = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            future_to_chunk = {pool.submit(_post_chunk, c): c for c in chunks}
            for future in as_completed(future_to_chunk):
                done_chunks += 1
                chunk = future_to_chunk[future]
                data = future.result()
                if show_progress:
                    print(f"\r  chunk {done_chunks}/{len(chunks)} done  "
                          f"({len(chunk)} feats: [{chunk[0]}..{chunk[-1]}])       ",
                          end="", flush=True)
                if data:
                    per_feature.update(data["per_feature"])
        if show_progress:
            print()
    else:
        if show_progress:
            print(f"  requesting /steer_multi/scan_individual "
                  f"({len(features)} feats × {scan_steps} scales) ...",
                  end="", flush=True)

        data = api_post("/steer_multi/scan_individual", {
            "prompt": prompt,
            "features": features,
            "scan_min": scan_min,
            "scan_max": scan_max,
            "scan_steps": scan_steps,
            "max_new_tokens": max_tokens,
            "temperature": temp,
            "use_chat_template": use_chat,
            "enable_thinking": enable_thinking,
        })

        if show_progress:
            print(" done")

        if not data:
            if not quiet:
                print(f"  {fmt.ERR}[ERROR] scan_individual request failed{fmt.RESET}")
            return ["# scan_individual", "request failed"], "error"
        per_feature = data["per_feature"]

    if not per_feature:
        if not quiet:
            print(f"  {fmt.ERR}[ERROR] scan_individual returned no results{fmt.RESET}")
        return ["# scan_individual", "no results"], "error"

    md = [
        "# scan_individual results",
        f"model: {info['model_id']} | d_sae: {info['d_sae']}",
        f"prompt: {prompt}",
        f"scale_range: [{scan_min}, {scan_max}] steps={scan_steps}",
        f"use_chat_template: {use_chat}",
        f"enable_thinking: {enable_thinking}",
        "",
    ]

    for feat_str, sweeps in per_feature.items():
        feat = feat_str  # JSON keys are strings
        md.append(f"## feat {feat}")
        md.append("")
        if not quiet:
            print(f"  {fmt.feat_label(int(feat) if feat.isdigit() else feat)}:")
        for entry in sweeps:
            scale = entry["scale"]
            gen = entry["generated"].strip().replace("\n", " ")
            md.append(f"scale {scale}: {gen}")
            if not quiet:
                print(f"    {fmt.DIM}×{scale:<6.1f}{fmt.RESET}  {gen[:100]}")
        md.append("")
        if not quiet:
            print()

    summary = f"{len(per_feature)} feats × {scan_steps} scales"

    if not quiet:
        out_path = _maybe_write_md(args, md, "scan_individual")
        if out_path:
            print(f"  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: steer — single-feature steering
# ═══════════════════════════════════════════════

def cmd_steer(args):
    """Generate text with a single feature steered."""
    info = get_info()
    feature = args.feature
    scale = getattr(args, 'scale', 2.0)
    prompt = getattr(args, 'prompt', 'Today, I want to talk about')
    max_tokens = getattr(args, 'max_tokens', 64)
    temp = getattr(args, 'temp', 0.7)
    use_chat = getattr(args, 'use_chat_template', False)
    enable_thinking = getattr(args, 'enable_thinking', False)
    use_chat, enable_thinking = _resolve_chat_template_flags(use_chat, enable_thinking, "steer")
    top_p = getattr(args, 'top_p', 0.9)
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if not quiet:
        fmt.section(f"steer · {fmt.feat_label(feature, scale)}")
        fmt.kv("model", info['model_id'])
        fmt.kv("prompt", fmt.trunc(prompt))
        fmt.kv("chat_template", "yes" if use_chat else "no")
        if use_chat:
            fmt.kv("enable_thinking", "yes" if enable_thinking else "no")
        fmt.kv("temp / top_p", f"{temp} / {top_p}")
        print()

    if show_progress:
        print(f"  {fmt.DIM}requesting /steer {fmt.feat_label(feature, scale)} ...{fmt.RESET}",
              end="", flush=True)

    data = api_post("/steer", {
        "prompt": prompt,
        "feature": feature,
        "scale": scale,
        "max_new_tokens": max_tokens,
        "temperature": temp,
        "use_chat_template": use_chat,
        "enable_thinking": enable_thinking,
        "top_p": top_p,
    })

    if show_progress:
        print(f" {fmt.OK}done{fmt.RESET}")

    if not data:
        if not quiet:
            print(f"  {fmt.ERR}[ERROR] steer request failed{fmt.RESET}")
        return ["# steer", "request failed"], "error"

    generated = data["generated"]

    if not quiet:
        fmt.section("output")
        if getattr(args, "output", None) or getattr(args, "md", False):
            print(f"  {generated[:300]}")
        else:
            print(generated)

    md = [
        "# steer",
        f"feature: {feature}",
        f"scale: {scale}",
        f"prompt: {repr(prompt)}",
        f"use_chat_template: {use_chat}",
        f"enable_thinking: {enable_thinking}",
        f"model: {info['model_id']}",
        "",
        "## output",
        "",
        generated,
    ]

    summary = f"feat {feature} × {scale}"

    if not quiet:
        out_path = _maybe_write_md(args, md, f"steer_{feature}")
        if out_path:
            print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: top_activating — logit-lens view of a feature
# ═══════════════════════════════════════════════

def cmd_top_activating(args):
    """Find vocabulary tokens most aligned with a feature's decoder direction."""
    info = get_info()
    feature = args.feature
    top_k = args.top_k if args.top_k is not None else info.get("k", 32)
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if not quiet:
        fmt.section(f"top activating · feat {feature}")
        fmt.kv("model", info['model_id'])
        fmt.kv("top_k", str(top_k))
        print()

    if show_progress:
        print(f"  {fmt.DIM}requesting /top_activating for feat {feature} ...{fmt.RESET}",
              end="", flush=True)

    data = api_post("/top_activating", {"feature": feature, "top_k": top_k})

    if show_progress:
        print(f" {fmt.OK}done{fmt.RESET}")

    if not data:
        if not quiet:
            print(f"  {fmt.ERR}[ERROR] top_activating request failed{fmt.RESET}")
        return ["# top_activating", "request failed"], "error"

    top_tokens = data["top_tokens"]

    if not quiet:
        print(f"  {fmt.OK}Top aligned tokens:{fmt.RESET}")
        max_score = max((t["score"] for t in top_tokens[:top_k]), default=0.0)
        for i, t in enumerate(top_tokens[:top_k]):
            token_label = fmt.pad_display(fmt.fit_display(repr(t["token"]), 20), 20)
            print(
                f"    {i+1:>3d}. {fmt.TOKEN}{token_label}{fmt.RESET}  "
                f"score={fmt.act_value(t['score'], max_score, '.5f')}"
            )

    md = [
        "# top_activating",
        f"feature: {feature}",
        f"model: {info['model_id']}",
        "",
        "## top tokens (most aligned)",
        "",
    ]
    for i, t in enumerate(top_tokens):
        md.append(f"{i+1}. {repr(t['token'])} | score: {t['score']:.5f}")

    summary = f"{len(top_tokens)} top"

    if not quiet:
        out_path = _maybe_write_md(args, md, f"top_activating_{feature}")
        if out_path:
            print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: feature_activations — check specific features on specific text
# ═══════════════════════════════════════════════

def cmd_feature_activations(args):
    """Check activations of specific features on specific text."""
    info = get_info()
    text = args.text
    features = args.features
    use_chat = getattr(args, 'use_chat_template', False)
    enable_thinking = getattr(args, 'enable_thinking', False)
    use_chat, enable_thinking = _resolve_chat_template_flags(use_chat, enable_thinking, "feature_activations")
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if not quiet:
        fmt.section(f"feature activations · {len(features)} features")
        fmt.kv("model", info['model_id'])
        fmt.kv("text", fmt.trunc(text, 72))
        fmt.kv("chat_template", "yes" if use_chat else "no")
        print()

    if show_progress:
        print(f"  {fmt.DIM}requesting /feature_activations ({len(features)} feats) ...{fmt.RESET}",
              end="", flush=True)

    data = api_post("/feature_activations", {
        "text": text,
        "features": features,
        "use_chat_template": use_chat,
        "enable_thinking": enable_thinking,
    })

    if show_progress:
        print(f" {fmt.OK}done{fmt.RESET}")

    if not data:
        if not quiet:
            print(f"  {fmt.ERR}[ERROR] feature_activations request failed{fmt.RESET}")
        return ["# feature_activations", "request failed"], "error"

    feat_data = data["features"]

    if not quiet:
        print(f"  {'feat':>6s}  {'total':>8s}  {'max':>8s}  {'firing':>6s}  top tokens")
        print(f"  {fmt.DIM}{'─'*6}  {'─'*8}  {'─'*8}  {'─'*6}  {'─'*40}{fmt.RESET}")

    md = [
        "# feature_activations",
        f"text: {text}",
        f"model: {info['model_id']}",
        f"use_chat_template: {use_chat}",
        f"enable_thinking: {enable_thinking}",
        "",
    ]

    for feat_str, finfo in feat_data.items():
        total = finfo["total_activation"]
        mx = finfo["max_activation"]
        firing = finfo["firing_tokens"]
        top_toks = finfo["tokens"][:5]
        tok_str = "  ".join(f"{repr(t['token'])}:{t['activation']:.2f}" for t in top_toks)

        if not quiet:
            row_max = max(total, mx)
            print(
                f"  {fmt.FEAT}{feat_str:>6s}{fmt.RESET}  {fmt.act_value(total, row_max, '>8.3f')}  "
                f"{fmt.act_value(mx, row_max, '>8.3f')}  {firing:>6d}  {fmt.DIM}{tok_str[:60]}{fmt.RESET}"
            )

        md.append(f"## feat {feat_str}")
        md.append(f"total: {total:.5f} | max: {mx:.5f} | firing_tokens: {firing}")
        for t in finfo["tokens"]:
            md.append(f"  pos {t['position']}: {repr(t['token'])} act={t['activation']:.5f}")
        md.append("")

    summary = f"{len(feat_data)} feats checked"

    if not quiet:
        out_path = _maybe_write_md(args, md, "feature_activations")
        if out_path:
            print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: feature_context — show where one feature fires in context
# ═══════════════════════════════════════════════

def cmd_feature_context(args):
    """Inspect where a single feature fires within a specific text context."""
    info = get_info()
    text = args.text
    feature = args.feature
    threshold = args.threshold
    window = args.window
    max_contexts = args.max_contexts
    use_chat = getattr(args, 'use_chat_template', False)
    enable_thinking = getattr(args, 'enable_thinking', False)
    use_chat, enable_thinking = _resolve_chat_template_flags(use_chat, enable_thinking, "feature_context")
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if show_progress:
        print(f"  {fmt.DIM}requesting /feature_context for feat {feature} ...{fmt.RESET}",
              end="", flush=True)

    data = feature_context_api(
        text=text,
        feature=feature,
        threshold=threshold,
        window=window,
        max_contexts=max_contexts,
        use_chat_template=use_chat,
        enable_thinking=enable_thinking,
    )

    if show_progress:
        print(f" {fmt.OK}done{fmt.RESET}")

    if not data:
        if not quiet:
            print(f"  {fmt.ERR}[ERROR] feature_context request failed{fmt.RESET}")
        return ["# feature_context", "request failed"], "error"

    contexts = data["contexts"]
    max_activation = max((ctx["activation"] for ctx in contexts), default=data["max_activation"])

    if not quiet:
        fmt.kv("total activation", f"{data['total_activation']:.5f}")
        fmt.kv("max activation", f"{data['max_activation']:.5f}")
        fmt.kv("firing tokens", str(data['firing_tokens']))
        print()

        if not contexts:
            print(f"  {fmt.WARN}No tokens exceeded threshold {threshold:.3f}.{fmt.RESET}")
        else:
            grouped: dict[str, dict] = {}
            order: list[str] = []
            for i, ctx in enumerate(contexts, start=1):
                key = ctx["snippet"]
                if key not in grouped:
                    grouped[key] = {"tokens": ctx["tokens"], "hits": []}
                    order.append(key)
                grouped[key]["hits"].append((i, ctx))

            for key in order:
                group = grouped[key]
                for line in _render_context_lines(group["tokens"], max_activation):
                    print(f"  {line}")
                for i, ctx in group["hits"]:
                    print(
                        f"    hit {i:>2d}  pos={ctx['position']:>4d}  "
                        f"act={fmt.act_value(ctx['activation'], max_activation, '.5f')}  "
                        f"tok={fmt.TOKEN}{repr(_display_token(ctx['token']))}{fmt.RESET}"
                    )
                print()

    md = [
        "# feature_context",
        f"feature: {feature}",
        f"text: {text}",
        f"model: {info['model_id']}",
        f"threshold: {threshold}",
        f"window: {window}",
        f"max_contexts: {max_contexts}",
        f"use_chat_template: {use_chat}",
        f"enable_thinking: {enable_thinking}",
        f"total_activation: {data['total_activation']:.5f}",
        f"max_activation: {data['max_activation']:.5f}",
        f"firing_tokens: {data['firing_tokens']}",
        "",
    ]

    if not contexts:
        md.append(f"no contexts above threshold {threshold:.5f}")
    else:
        md.append(f"## contexts ({len(contexts)} shown)")
        md.append("")
        grouped: dict[str, list[tuple[int, dict]]] = {}
        order: list[str] = []
        for i, ctx in enumerate(contexts, start=1):
            key = ctx["snippet"]
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append((i, ctx))
        for key in order:
            first_ctx = grouped[key][0][1]
            md.append(f"snippet: {key.replace(chr(10), '\\n').replace(chr(9), '\\t')}")
            hits = _context_hits(first_ctx["tokens"], threshold)
            if hits:
                md.append(f"firing: {'; '.join(hits)}")
            for i, ctx in grouped[key]:
                md.append(
                    f"  {i}. pos {ctx['position']} | act: {ctx['activation']:.5f} | token: {repr(_display_token(ctx['token']))}"
                )
            md.append("")

    summary = f"{data['firing_tokens']} fires / {len(contexts)} shown"

    if not quiet:
        out_path = _maybe_write_md(args, md, f"feature_context_{feature}")
        if out_path:
            print(f"  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# Project / batch mode
# ═══════════════════════════════════════════════

def _make_args_from_query(query: dict, defaults: argparse.Namespace) -> argparse.Namespace:
    """Build an argparse.Namespace from a batch query dict, filling defaults."""
    args = argparse.Namespace()
    # Copy common defaults
    args.output = None
    args.md = False
    args.scale = query.get("scale", defaults.scale if hasattr(defaults, 'scale') else 2.0)
    args.temp = query.get("temp", defaults.temp if hasattr(defaults, 'temp') else 0.7)
    args.max_tokens = query.get("max_tokens", defaults.max_tokens if hasattr(defaults, 'max_tokens') else 64)
    args.batch_size = query.get("batch_size", defaults.batch_size if hasattr(defaults, 'batch_size') else BATCH_SIZE)
    args._quiet = True  # suppress verbose per-step output in project mode
    args._show_progress = True  # but still show progress bars and batch counters

    mode = query["mode"]

    if mode == "keyword":
        args.words = query["words"]
        args.prompts = query.get("prompts", None)
        args.start = query.get("start", 0)
        args.end = query.get("end", None)
    elif mode == "analyze":
        text = query.get("text", "")
        args.text = [text] if isinstance(text, str) else text
        args.top_k = query.get("top_k", 20)
        args.top_n = query.get("top_n", 50)
    elif mode == "pipeline":
        text = query.get("text", "")
        args.text = [text] if isinstance(text, str) else text
        args.words = query.get("words", None)
        args.prompts = query.get("prompts", None)
        args.top_k = query.get("top_k", 20)
        args.top_n = query.get("top_n", 50)
    elif mode == "sweep":
        args.prompt = query.get("prompt", "Today, I want to talk about")
        args.start = query.get("start", 0)
        args.end = query.get("end", None)
    elif mode == "cluster":
        args.prompt = query.get("prompt", "Today, I want to talk about")
        args.start = query.get("start", 0)
        args.end = query.get("end", None)
        args.min_cluster = query.get("min_cluster", 3)
    elif mode == "feature_similarity":
        args.feature = query["feature"]
        args.top_n = query.get("top_n", 20)
    elif mode == "contrast":
        args.text_a = query["text_a"]
        args.text_b = query["text_b"]
        args.top_k = query.get("top_k", 20)
        args.threshold = query.get("threshold", 0.0)
    elif mode == "scan_individual":
        args.features = query["features"]
        args.prompt = query.get("prompt", "Today, I want to talk about")
        args.scan_min = query.get("scan_min", -5.0)
        args.scan_max = query.get("scan_max", 5.0)
        args.scan_steps = query.get("scan_steps", 11)
        args.use_chat_template = query.get("use_chat_template", False)
        args.enable_thinking = query.get("enable_thinking", False)
    elif mode == "compare":
        features = query["features"]
        args.features = features if isinstance(features, list) else str(features)
        args.prompt = query.get("prompt", "Today, I want to talk about")
    elif mode == "top_activating":
        args.feature = query["feature"]
        args.top_k = query.get("top_k")
    elif mode == "feature_activations":
        args.text = query["text"]
        args.features = query["features"]
        args.use_chat_template = query.get("use_chat_template", False)
        args.enable_thinking = query.get("enable_thinking", False)
    elif mode == "feature_context":
        args.text = query["text"]
        args.feature = query["feature"]
        args.threshold = query.get("threshold", 0.0)
        args.window = query.get("window", 12)
        args.max_contexts = query.get("max_contexts", 20)
        args.use_chat_template = query.get("use_chat_template", False)
        args.enable_thinking = query.get("enable_thinking", False)
    elif mode == "steer":
        args.feature = query["feature"]
        args.prompt = query.get("prompt", "Today, I want to talk about")
        args.scale = query.get("scale", 2.0)
        args.use_chat_template = query.get("use_chat_template", False)
        args.enable_thinking = query.get("enable_thinking", False)
        args.top_p = query.get("top_p", 0.9)

    return args


_MODE_FN = {
    "keyword": cmd_keyword,
    "analyze": cmd_analyze,
    "pipeline": cmd_pipeline,
    "sweep": cmd_sweep,
    "compare": cmd_compare,
    "cluster": cmd_cluster,
    "feature_similarity": cmd_feature_similarity,
    "contrast": cmd_contrast,
    "scan_individual": cmd_scan_individual,
    "top_activating": cmd_top_activating,
    "feature_activations": cmd_feature_activations,
    "feature_context": cmd_feature_context,
    "steer": cmd_steer,
}


# ═══════════════════════════════════════════════
# Steer auto-batching helpers
# ═══════════════════════════════════════════════

def _is_linspace(scales: list[float]) -> bool:
    """Check if scales can be represented as np.linspace(min, max, n)."""
    if len(scales) < 2:
        return False
    scales = sorted(scales)
    n = len(scales)
    step = (scales[-1] - scales[0]) / (n - 1)
    return all(abs(scales[i] - (scales[0] + i * step)) < 1e-6 for i in range(n))


def _build_steer_md(feature, scale, prompt, use_chat, enable_thinking, info, generated):
    """Build markdown output for a single steer result."""
    return [
        "# steer",
        f"feature: {feature}",
        f"scale: {scale}",
        f"prompt: {repr(prompt)}",
        f"use_chat_template: {use_chat}",
        f"enable_thinking: {enable_thinking}",
        f"model: {info['model_id']}",
        "",
        "## output",
        "",
        generated,
    ]


def _batch_steer_queries(queries, info):
    """
    Detect batchable steer queries and return a plan.

    Returns dict: query_index → (md_lines, summary) for queries handled in batch.
    Queries not in the dict should be run individually.

    Batching strategies:
    1. Same (prompt, feature, shared_params) + different scales → scan_individual
    2. Same (prompt, scale, shared_params) + different features → steer_batch
    """
    steer_indices = [i for i, q in enumerate(queries) if q.get("mode") == "steer"]
    if len(steer_indices) <= 1:
        return {}, []

    results: dict[int, tuple] = {}  # index → (md_lines, summary, elapsed)
    batch_log: list[str] = []       # log lines for batch operations
    used: set[int] = set()

    def _shared_key(q):
        return (
            q.get("use_chat_template", False),
            q.get("enable_thinking", False),
            q.get("max_tokens", 64),
            q.get("temp", 0.7),
            q.get("top_p", 0.9),
        )

    # Strategy 1: group by (prompt, feature, shared) → sweep different scales
    sweep_groups: dict[tuple, list[tuple[int, float]]] = defaultdict(list)
    for i in steer_indices:
        q = queries[i]
        key = (q.get("prompt", "Today, I want to talk about"), q["feature"]) + _shared_key(q)
        sweep_groups[key].append((i, q.get("scale", 2.0)))

    for key, entries in sweep_groups.items():
        if len(entries) < 2:
            continue
        scales = [s for _, s in entries]
        if not _is_linspace(scales):
            continue  # can't represent as linspace, skip

        prompt, feature = key[0], key[1]
        use_chat, enable_thinking, max_tokens, temp, top_p = key[2:]
        sorted_scales = sorted(scales)
        indices = [idx for idx, _ in entries]

        t0 = time.time()
        data = api_post("/steer_multi/scan_individual", {
            "prompt": prompt,
            "features": [feature],
            "scan_min": sorted_scales[0],
            "scan_max": sorted_scales[-1],
            "scan_steps": len(sorted_scales),
            "max_new_tokens": max_tokens,
            "temperature": temp,
            "use_chat_template": use_chat,
            "enable_thinking": enable_thinking,
            "top_p": top_p,
        })
        elapsed = time.time() - t0

        if not data:
            continue

        per_feat = data.get("per_feature", {})
        feat_results = per_feat.get(str(feature), per_feat.get(feature, []))
        scale_to_gen = {round(r["scale"], 6): r["generated"] for r in feat_results}

        per_elapsed = elapsed / len(entries)
        for idx, scale in entries:
            generated = scale_to_gen.get(round(scale, 6), "(failed)")
            md = _build_steer_md(feature, scale, prompt, use_chat, enable_thinking, info, generated)
            results[idx] = (md, f"feat {feature} × {scale}", per_elapsed)
            used.add(idx)

        batch_log.append(
            f"  {fmt.BLUE}⚡{fmt.RESET} batched {len(entries)} steer queries → "
            f"scan feat {feature} × [{sorted_scales[0]}, {sorted_scales[-1]}] "
            f"{fmt.DIM}({elapsed:.1f}s){fmt.RESET}"
        )

    # Strategy 2: group by (prompt, scale, shared) → batch different features
    batch_groups: dict[tuple, list[tuple[int, int]]] = defaultdict(list)
    for i in steer_indices:
        if i in used:
            continue
        q = queries[i]
        key = (q.get("prompt", "Today, I want to talk about"), q.get("scale", 2.0)) + _shared_key(q)
        batch_groups[key].append((i, q["feature"]))

    for key, entries in batch_groups.items():
        if len(entries) < 2:
            continue

        prompt, scale = key[0], key[1]
        use_chat, enable_thinking, max_tokens, temp, top_p = key[2:]
        features = [f for _, f in entries]
        indices = [i for i, _ in entries]

        t0 = time.time()
        data = api_post("/steer_batch", {
            "prompt": prompt,
            "features": features,
            "scale": scale,
            "max_new_tokens": max_tokens,
            "temperature": temp,
            "use_chat_template": use_chat,
            "enable_thinking": enable_thinking,
            "top_p": top_p,
        })
        elapsed = time.time() - t0

        if not data:
            continue

        feat_to_gen = {r["feature"]: r["generated"] for r in data["results"]}
        per_elapsed = elapsed / len(entries)
        for idx, feature in entries:
            generated = feat_to_gen.get(feature, "(failed)")
            md = _build_steer_md(feature, scale, prompt, use_chat, enable_thinking, info, generated)
            results[idx] = (md, f"feat {feature} × {scale}", per_elapsed)
            used.add(idx)

        batch_log.append(
            f"  {fmt.BLUE}⚡{fmt.RESET} batched {len(entries)} steer queries → "
            f"steer_batch {len(features)} feats × {scale} "
            f"{fmt.DIM}({elapsed:.1f}s){fmt.RESET}"
        )

    return results, batch_log


def run_project(project_name: str, queries: list[dict], defaults: argparse.Namespace):
    """Run multiple queries and write one combined markdown file to a project folder."""
    out_dir = Path(project_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    project_output = getattr(defaults, "project_output", None) or getattr(defaults, "output", None)
    combined_path = _project_output_path(project_name, out_dir, project_output)

    total_q = len(queries)
    all_blocks: list[str] = []

    subtitle = f"{total_q} queries"
    fmt.header_box(project_name, subtitle)
    print(f"  {fmt.DIM}Project: {out_dir}/{fmt.RESET}")
    print(f"  {fmt.DIM}Output:  {combined_path}{fmt.RESET}\n")

    # ── Pre-process: batch steer queries ──
    info = get_info()
    batched_results, batch_log = _batch_steer_queries(queries, info)
    if batch_log:
        for line in batch_log:
            print(line)
        print()

    step_num = 0
    for i, query in enumerate(queries):
        mode = query.get("mode", "unknown")
        step_num += 1

        if i in batched_results:
            # Already computed in batch — use cached result
            md_lines, summary, elapsed = batched_results[i]
            label = f"query {i+1}: {mode}"
            _append_project_block(all_blocks, label, md_lines)

            fmt.step_batch(step_num, total_q, mode, summary, elapsed, _extract_sample(md_lines))
            continue

        fn = _MODE_FN.get(mode)
        if not fn:
            fmt.step_err(step_num, total_q, mode)
            continue

        args = _make_args_from_query(query, defaults)
        args.output = None

        t0 = time.time()
        md_lines, summary = fn(args)
        elapsed = time.time() - t0

        label = f"query {i+1}: {mode}"
        _append_project_block(all_blocks, label, md_lines)

        fmt.step_ok(step_num, total_q, mode, summary, elapsed, _extract_sample(md_lines))

    combined = [f"# {project_name}"]
    combined.extend([f"queries: {total_q}", ""])
    combined.extend(all_blocks)
    _write_md(combined_path, combined)

    print(f"\n  {fmt.DIM}Combined output → {combined_path}{fmt.RESET}\n")


def _query_from_args(args: argparse.Namespace) -> dict:
    query = {"mode": args.mode}

    if args.mode == "steer":
        query.update({
            "feature": args.feature,
            "prompt": args.prompt,
            "scale": args.scale,
            "use_chat_template": args.use_chat_template,
            "enable_thinking": args.enable_thinking,
            "top_p": args.top_p,
        })
    elif args.mode == "keyword":
        query.update({
            "words": args.words,
            "prompts": args.prompts,
            "start": args.start,
            "end": args.end,
            "scale": args.scale,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
            "batch_size": args.batch_size,
        })
    elif args.mode == "analyze":
        query.update({
            "text": args.text,
            "top_k": args.top_k,
            "top_n": args.top_n,
        })
    elif args.mode == "sweep":
        query.update({
            "prompt": args.prompt,
            "start": args.start,
            "end": args.end,
            "scale": args.scale,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
            "batch_size": args.batch_size,
        })
    elif args.mode == "pipeline":
        query.update({
            "text": args.text,
            "words": args.words,
            "prompts": args.prompts,
            "top_k": args.top_k,
            "top_n": args.top_n,
            "scale": args.scale,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
            "batch_size": args.batch_size,
        })
    elif args.mode == "compare":
        query.update({
            "features": [int(f.strip()) for f in args.features.split(",")],
            "prompt": args.prompt,
            "scale": args.scale,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
        })
    elif args.mode == "cluster":
        query.update({
            "prompt": args.prompt,
            "start": args.start,
            "end": args.end,
            "min_cluster": args.min_cluster,
            "scale": args.scale,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
            "batch_size": args.batch_size,
        })
    elif args.mode == "feature_similarity":
        query.update({
            "feature": args.feature,
            "top_n": args.top_n,
        })
    elif args.mode == "contrast":
        query.update({
            "text_a": args.text_a,
            "text_b": args.text_b,
            "top_k": args.top_k,
            "threshold": args.threshold,
        })
    elif args.mode == "scan_individual":
        query.update({
            "features": [int(f.strip()) for f in args.features.split(",")],
            "prompt": args.prompt,
            "scan_min": args.scan_min,
            "scan_max": args.scan_max,
            "scan_steps": args.scan_steps,
            "use_chat_template": args.use_chat_template,
            "enable_thinking": args.enable_thinking,
            "temp": args.temp,
            "max_tokens": args.max_tokens,
        })
    elif args.mode == "top_activating":
        query.update({
            "feature": args.feature,
            "top_k": args.top_k,
        })
    elif args.mode == "feature_activations":
        query.update({
            "text": args.text,
            "features": [int(f.strip()) for f in args.features.split(",")],
            "use_chat_template": args.use_chat_template,
            "enable_thinking": args.enable_thinking,
        })
    elif args.mode == "feature_context":
        query.update({
            "text": args.text,
            "feature": args.feature,
            "threshold": args.threshold,
            "window": args.window,
            "max_contexts": args.max_contexts,
            "use_chat_template": args.use_chat_template,
            "enable_thinking": args.enable_thinking,
        })

    return query


# ═══════════════════════════════════════════════
# CLI adapters (parse comma-separated features → lists)
# ═══════════════════════════════════════════════

def _cli_scan_individual(args):
    """CLI adapter: parse --features string into list[int]."""
    args.features = [int(f.strip()) for f in args.features.split(",")]
    return cmd_scan_individual(args)


def _cli_feature_activations(args):
    """CLI adapter: parse --features string into list[int]."""
    args.features = [int(f.strip()) for f in args.features.split(",")]
    return cmd_feature_activations(args)


# ═══════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════

def main():
    # ── Pre-scan: extract inline JSON from argv when --project is used ──
    # argparse subparsers would interpret the JSON blob as a subcommand name,
    # so we pull it out before argparse ever sees it.
    argv = sys.argv[1:]
    inline_json = None

    if "--project" in argv and "--batch" not in argv:
        new_argv = []
        i = 0
        while i < len(argv):
            arg = argv[i]
            # keep flag + value pairs together
            if arg == "--project" and i + 1 < len(argv):
                new_argv.extend([arg, argv[i + 1]])
                i += 2
            elif not arg.startswith("-") and inline_json is None:
                # Try to parse as JSON
                try:
                    parsed = json.loads(arg)
                    if isinstance(parsed, (list, dict)):
                        inline_json = parsed
                        i += 1
                        continue
                except (json.JSONDecodeError, ValueError):
                    pass
                new_argv.append(arg)
                i += 1
            else:
                new_argv.append(arg)
                i += 1
        argv = new_argv

    p = argparse.ArgumentParser(
        description="Automated SAE feature search",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Project / batch args (top-level, before subcommand)
    p.add_argument("--project", help="Project folder for grouped or saved runs; recommended when writing markdown")
    p.add_argument("--batch", help="Path to JSON file with query array")
    p.add_argument("--output", "-o", dest="project_output",
                   help="Project markdown filename inside the project folder (recommended with --project)")

    sub = p.add_subparsers(dest="mode")

    # ── shared args ──
    def add_common(sp):
        sp.add_argument("--md", action="store_true", default=False,
                        help="Write markdown output to a default .md file; for grouped runs prefer --project")
        sp.add_argument("--output", "-o", help="Output file path; for grouped runs prefer --project --output")
        sp.add_argument("--scale", type=float, default=2.0, help="Steering scale (default: 2.0)")
        sp.add_argument("--temp", type=float, default=0.7, help="Sampling temperature")
        sp.add_argument("--max-tokens", type=int, default=64, help="Max tokens to generate")
        sp.add_argument("--batch-size", "-b", type=int, default=BATCH_SIZE,
                        help=f"Features per /steer_batch call (default: {BATCH_SIZE})")

    # ── steer ──
    sp = sub.add_parser("steer", help="Generate with a single feature steered")
    add_common(sp)
    sp.add_argument("--feature", "-f", type=int, required=True, help="Feature index")
    sp.add_argument("--prompt", default="Today, I want to talk about")
    sp.add_argument("--use-chat-template", action="store_true", default=False)
    sp.add_argument("--enable-thinking", action="store_true", default=False,
                    help="Pass enable_thinking=true into the tokenizer chat template")
    sp.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling (default: 0.9)")
    sp.set_defaults(func=cmd_steer)

    # ── keyword ──
    sp = sub.add_parser("keyword", help="Steer with each feature, check output for keywords")
    add_common(sp)
    sp.add_argument("--words", "-w", required=True, help="Comma-separated keywords to match")
    sp.add_argument("--prompts", "-p", nargs="+", default=None,
                    help="Prompts to use (default: 'Today, I want to talk about')")
    sp.add_argument("--start", type=int, default=0, help="Start feature index")
    sp.add_argument("--end", type=int, default=None, help="End feature index (exclusive)")
    sp.set_defaults(func=cmd_keyword)

    # ── analyze ──
    sp = sub.add_parser("analyze", help="Find features that activate on reference text(s)")
    add_common(sp)
    sp.add_argument("--text", "-t", nargs="+", required=True, help="Reference text(s)")
    sp.add_argument("--top-k", type=int, default=20, help="Features per token to retrieve")
    sp.add_argument("--top-n", type=int, default=50, help="Top features to show")
    sp.set_defaults(func=cmd_analyze)

    # ── sweep ──
    sp = sub.add_parser("sweep", help="Generate from every feature, save all outputs")
    add_common(sp)
    sp.add_argument("--prompt", default="Today, I want to talk about",
                    help="Prompt for generation")
    sp.add_argument("--start", type=int, default=0)
    sp.add_argument("--end", type=int, default=None)
    sp.set_defaults(func=cmd_sweep)

    # ── pipeline ──
    sp = sub.add_parser("pipeline",
                        help="Analyze reference text → steer with top features → filter by keywords")
    add_common(sp)
    sp.add_argument("--text", "-t", nargs="+", required=True, help="Reference text(s)")
    sp.add_argument("--words", "-w", default=None, help="Comma-separated keywords to filter steered output")
    sp.add_argument("--prompts", "-p", nargs="+", default=None,
                    help="Prompts for steering (default: 'Today, I want to talk about')")
    sp.add_argument("--top-k", type=int, default=20, help="Features per token in analyze")
    sp.add_argument("--top-n", type=int, default=50, help="Top features to steer with")
    sp.set_defaults(func=cmd_pipeline)

    # ── compare ──
    sp = sub.add_parser("compare", help="Compare generation with vs. without specific features")
    add_common(sp)
    sp.add_argument("--features", "-f", required=True, help="Comma-separated feature IDs")
    sp.add_argument("--prompt", default="Today, I want to talk about")
    sp.set_defaults(func=cmd_compare)

    # ── cluster ──
    sp = sub.add_parser("cluster", help="Cluster features by output similarity")
    add_common(sp)
    sp.add_argument("--prompt", default="Today, I want to talk about")
    sp.add_argument("--start", type=int, default=0)
    sp.add_argument("--end", type=int, default=None)
    sp.add_argument("--min-cluster", type=int, default=3,
                    help="Min features per cluster to show")
    sp.set_defaults(func=cmd_cluster)

    # ── feature_similarity ──
    sp = sub.add_parser("feature_similarity", help="Find nearest neighbor features in W_dec cosine space")
    add_common(sp)
    sp.add_argument("--feature", "-f", type=int, required=True, help="Source feature index")
    sp.add_argument("--top-n", type=int, default=20, help="Number of neighbors to return")
    sp.set_defaults(func=cmd_feature_similarity)

    # ── contrast ──
    sp = sub.add_parser("contrast", help="Diff features between two texts (A-only, B-only, shared)")
    add_common(sp)
    sp.add_argument("--text-a", "-a", required=True, help="Text A")
    sp.add_argument("--text-b", "-B", required=True, help="Text B")
    sp.add_argument("--top-k", type=int, default=20, help="Features per token")
    sp.add_argument("--threshold", type=float, default=0.0, help="Min activation to count")
    sp.set_defaults(func=cmd_contrast)

    # ── scan_individual ──
    sp = sub.add_parser("scan_individual",
                        help="Sweep each feature independently across a scale range")
    add_common(sp)
    sp.add_argument("--features", "-f", required=True,
                    help="Comma-separated feature IDs")
    sp.add_argument("--prompt", default="Today, I want to talk about")
    sp.add_argument("--scan-min", type=float, default=-5.0)
    sp.add_argument("--scan-max", type=float, default=5.0)
    sp.add_argument("--scan-steps", type=int, default=11)
    sp.add_argument("--use-chat-template", action="store_true", default=False)
    sp.add_argument("--enable-thinking", action="store_true", default=False,
                    help="Pass enable_thinking=true into the tokenizer chat template")
    sp.set_defaults(func=lambda a: _cli_scan_individual(a))

    # ── top_activating ──
    sp = sub.add_parser("top_activating",
                        help="Find vocabulary tokens most aligned with a feature direction")
    add_common(sp)
    sp.add_argument("--feature", "-f", type=int, required=True, help="Feature index")
    sp.add_argument("--top-k", type=int, default=None,
                    help="Number of tokens to return (default: SAE training k from checkpoint, else 32)")
    sp.set_defaults(func=cmd_top_activating)

    # ── feature_activations ──
    sp = sub.add_parser("feature_activations",
                        help="Check specific feature activations on specific text")
    add_common(sp)
    sp.add_argument("--text", "-t", required=True, help="Input text")
    sp.add_argument("--features", "-f", required=True,
                    help="Comma-separated feature IDs")
    sp.add_argument("--use-chat-template", action="store_true", default=False)
    sp.add_argument("--enable-thinking", action="store_true", default=False,
                    help="Pass enable_thinking=true into the tokenizer chat template")
    sp.set_defaults(func=lambda a: _cli_feature_activations(a))

    # ── feature_context ──
    sp = sub.add_parser("feature_context",
                        help="Show local context windows where one feature fires")
    add_common(sp)
    sp.add_argument("--text", "-t", required=True, help="Input text")
    sp.add_argument("--feature", "-f", type=int, required=True, help="Feature ID")
    sp.add_argument("--threshold", type=float, default=0.0,
                    help="Min activation to count as firing")
    sp.add_argument("--window", type=int, default=12,
                    help="Tokens of left/right context to display")
    sp.add_argument("--max-contexts", type=int, default=20,
                    help="Max firing contexts to return")
    sp.add_argument("--use-chat-template", action="store_true", default=False)
    sp.add_argument("--enable-thinking", action="store_true", default=False,
                    help="Pass enable_thinking=true into the tokenizer chat template")
    sp.set_defaults(func=cmd_feature_context)

    # ── Parse ──
    args = p.parse_args(argv)

    if args.project and getattr(args, "project_output", None) and not getattr(args, "output", None):
        args.output = args.project_output

    if args.project:
        # Project mode — load queries from --batch file or inline JSON
        queries = None

        if args.batch:
            batch_path = Path(args.batch)
            if not batch_path.exists():
                print(f"[ERROR] Batch file not found: {args.batch}")
                sys.exit(1)
            queries = json.loads(batch_path.read_text())
        elif inline_json is not None:
            queries = inline_json

        if queries is not None:
            if not isinstance(queries, list):
                queries = [queries]
            run_project(args.project, queries, args)
        elif args.mode:
            run_project(args.project, [_query_from_args(args)], args)
        else:
            print("[ERROR] --project requires either a subcommand, inline JSON, or --batch <file>")
            sys.exit(1)
    elif args.mode:
        args.func(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
