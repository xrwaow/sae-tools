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
    uv run python search_features.py pipeline --text "The Golden Gate Bridge" --words bridge,golden
    uv run python search_features.py similarity --feature 123 --top-n 20
    uv run python search_features.py contrast --text-a "Great question!" --text-b "I disagree."

    # Project mode: run multiple queries, output to a folder
    uv run python search_features.py --project sycophancy_v1 '[
      {"mode": "keyword", "words": "absolutely,certainly", "prompts": ["Tell me"], "scale": 2.5},
      {"mode": "analyze", "text": "Great question! You are right."},
      {"mode": "similarity", "feature": 123},
      {"mode": "contrast", "text_a": "You're right!", "text_b": "I disagree."}
    ]'

    # Or from a JSON file
    uv run python search_features.py --project sycophancy_v1 --batch queries.json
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
BATCH_SIZE = 512 # 256  # features per /steer_batch call — tune to your GPU VRAM / speed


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
        print(f"\n[ERROR] Can't connect to {BASE}{path}")
        print("  Start the server:  uv run python api_sae.py -c <ckpt>\n")
        sys.exit(1)
    except requests.HTTPError as e:
        try:
            detail = e.response.json()
        except Exception:
            detail = e.response.text[:200]
        print(f"\n  [HTTP {e.response.status_code}] {path}: {detail}")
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
        print("[ERROR] Can't reach /info — is the server running?")
        sys.exit(1)
    return info


def steer(prompt: str, feature: int, scale: float = 2.0,
          max_tokens: int = 64, temp: float = 0.7) -> str | None:
    data = api_post("/steer", {
        "prompt": prompt,
        "feature": feature,
        "scale": scale,
        "max_new_tokens": max_tokens,
        "temperature": temp,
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
            out_path = args.output or f"keyword_hits_{int(time.time())}.md"
            Path(out_path).write_text("\n".join(md))
            fmt.section(f"{len(hits)} hits")
            print(f"  {'feat':>6s}  {'words':<30s}  output")
            print(f"  {fmt.DIM}{'─'*6}  {'─'*30}  {'─'*60}{fmt.RESET}")
            for h in hits:
                wds = ", ".join(h["matched_words"])
                print(f"  {fmt.FEAT}{h['feature']:>6d}{fmt.RESET}  {wds:<30s}  {fmt.DIM}{h['output'][:60]}{fmt.RESET}")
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
                print(f"  [WARN] analyze failed for: {text[:60]}")
            continue

        if not quiet:
            print(f"  \"{text[:70]}\"  →  {data['num_tokens']} tokens, avg_l0={data['avg_l0']:.1f}")

        for tok_info in data["per_token"]:
            for feat in tok_info["top_features"]:
                fid = feat["index"]
                act = feat["activation"]
                feat_score[fid] += act
                feat_count[fid] += 1
                feat_texts[fid].append((text[:40], tok_info["token"], act))

    if not feat_score:
        if not quiet:
            print("  No features found.")
        return ["# analyze results", "No features found."], "0 feats"

    ranked = sorted(feat_score.items(), key=lambda x: -x[1])
    n_show = min(args.top_n, len(ranked))

    if not quiet:
        fmt.section(f"top {n_show} features by total activation")
        print(f"  {'feat':>6s}  {'total_act':>10s}  {'count':>5s}  sample tokens")
        print(f"  {fmt.DIM}{'─'*6}  {'─'*10}  {'─'*5}  {'─'*50}{fmt.RESET}")

        for fid, score in ranked[:n_show]:
            samples = feat_texts[fid][:4]
            sample_str = "  ".join(f"{repr(tok)}:{act:.2f}" for _, tok, act in samples)
            print(f"  {fmt.FEAT}{fid:>6d}{fmt.RESET}  {score:>10.3f}  {feat_count[fid]:>5d}  {fmt.DIM}{sample_str[:60]}{fmt.RESET}")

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
        out_path = args.output or f"analyze_hits_{int(time.time())}.md"
        Path(out_path).write_text("\n".join(md))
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

    out_path = args.output or f"sweep_{int(time.time())}.md"
    all_feats = list(range(start, end))
    total = len(all_feats)

    if not quiet:
        fmt.section(f"sweep · [{start}, {end})")
        fmt.kv("prompt", fmt.trunc(prompt))
        fmt.kv("scale", str(scale))
        fmt.kv("batch size", f"{batch_sz}  ({(total + batch_sz - 1) // batch_sz} batches)")
        fmt.kv("output", out_path)
        print()

    done = 0
    _t0 = time.time()
    n_batches = (total + batch_sz - 1) // batch_sz
    batch_num = 0
    md_lines = [f"# sweep", f"prompt: {prompt} | scale: {scale} | range: [{start}, {end})", ""]

    with open(out_path, "w") as fout:
        fout.write(f"# sweep\nprompt: {prompt} | scale: {scale} | range: [{start}, {end})\n\n")
        for chunk in _chunked(all_feats, batch_sz):
            batch_num += 1
            if show_progress:
                print(f"\r  batch {batch_num}/{n_batches}  feats [{chunk[0]}..{chunk[-1]}] ...",
                      end="", flush=True)

            results = steer_batch(prompt, chunk, scale=scale,
                                  max_tokens=args.max_tokens, temp=args.temp)
            if results:
                for r in results:
                    fout.write(f"## {r['feature']}\n{r['generated'].strip()}\n\n")
                    md_lines.append(f"## {r['feature']}")
                    md_lines.append(r['generated'].strip())
                    md_lines.append("")
                fout.flush()

            done += len(chunk)
            if show_progress:
                progress(done, total, done)

    elapsed = time.time() - _t0
    if not quiet:
        print(f"\n\n  {fmt.OK}Done{fmt.RESET} — {total} outputs → {fmt.DIM}{out_path}{fmt.RESET}  ({elapsed:.1f}s, {total/elapsed:.1f} feat/s)\n")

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
                    steered_samples.append(f"feat {r['feature']}: {out.strip()[:100]}")

                if not quiet:
                    tag = "✓" if is_hit else " "
                    truncated = out.strip().replace("\n", " ")[:80]
                    print(f"  {tag} feat {r['feature']:>5d}  {truncated}")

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
            out_path = args.output or f"pipeline_hits_{int(time.time())}.md"
            Path(out_path).write_text("\n".join(md))
            print(f"  {len(hits)} hits → {out_path}")
        else:
            # ── Diagnostic output for 0 hits ──
            print(f"\n  ┌─ Pipeline Diagnostics ──────────────────────────────")
            print(f"  │ Analyzed {len(texts)} text(s), found {len(ranked)} unique features")
            print(f"  │ Selected top {len(candidate_feats)} candidates for steering")
            print(f"  │ Steered {steered_total} (feature × prompt) combinations")
            if words:
                print(f"  │ Keywords checked: {words}")
                print(f"  │ None of the {steered_total} outputs matched any keyword.")
            else:
                print(f"  │ No keywords specified — all outputs counted as hits (still 0?).")
            if steered_samples:
                print(f"  │")
                print(f"  │ Sample outputs:")
                for s in steered_samples[:3]:
                    print(f"  │   {s}")
            print(f"  │")
            if not candidate_feats:
                print(f"  │ → No features activated on the reference text.")
                print(f"  │   Try different text or increase --top-k.")
            else:
                print(f"  │ → Try broader keywords, different prompts, higher scale,")
                print(f"  │   or add use_chat_template to the query.")
            print(f"  └────────────────────────────────────────────────────")
        print()

    # Also print diagnostics in quiet mode (project mode) when 0 hits
    if quiet and len(hits) == 0 and show_progress:
        print(f"\n    [diag] {len(ranked)} feats found, {len(candidate_feats)} candidates, "
              f"{steered_total} steered, 0 matched keywords={words[:5] if words else '(none)'}")
        if steered_samples:
            print(f"    [diag] sample: {steered_samples[0][:100]}")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: compare — generate with vs. without each feature
# ═══════════════════════════════════════════════

def cmd_compare(args):
    """For each candidate feature, generate with and without steering to see the diff."""
    info = get_info()
    feats = [int(f.strip()) for f in args.features.split(",")]
    prompt = args.prompt
    scale = args.scale

    fmt.section(f"compare · {len(feats)} features")
    fmt.kv("prompt", fmt.trunc(prompt))
    fmt.kv("scale", str(scale))
    print()

    # Baseline (no steering, scale=0)
    baseline = steer(prompt, feats[0], scale=0.0,
                     max_tokens=args.max_tokens, temp=0.01)
    print(f"  {'BASELINE':<12s}  {baseline.strip()[:100] if baseline else '(failed)'}\n")
    print(f"  {'─'*80}")

    for feat_id in feats:
        for s in [scale * 0.5, scale, scale * 2.0]:
            out = steer(prompt, feat_id, scale=s,
                        max_tokens=args.max_tokens, temp=args.temp)
            if out is None:
                continue
            truncated = out.strip().replace("\n", " ")[:100]
            print(f"  feat {feat_id:>5d} ×{s:<5.1f}  {truncated}")
        print()

    print()
    return [], f"{len(feats)} feats"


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
        print(f"  {'keyword':<20s}  {'count':>5s}  feature ids")
        print(f"  {fmt.DIM}{'─'*20}  {'─'*5}  {'─'*50}{fmt.RESET}")
        for word, feats in list(clusters.items())[:50]:
            feat_str = ", ".join(str(f) for f in feats[:15])
            if len(feats) > 15:
                feat_str += f", ... (+{len(feats)-15})"
            print(f"  {word:<20s}  {fmt.FEAT}{len(feats):>5d}{fmt.RESET}  {fmt.DIM}{feat_str}{fmt.RESET}")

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
        out_path = args.output or f"clusters_{int(time.time())}.md"
        Path(out_path).write_text("\n".join(md))
        print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: similarity — nearest neighbors in W_dec cosine space
# ═══════════════════════════════════════════════

def cmd_similarity(args):
    info = get_info()
    feature = args.feature
    top_n = args.top_n
    quiet = getattr(args, '_quiet', False)

    if not quiet:
        fmt.section(f"similarity · feat {feature}")
        fmt.kv("model", info['model_id'])
        fmt.kv("top_n", str(top_n))
        print()

    data = feature_similarity(feature, top_n=top_n)
    if not data:
        if not quiet:
            print(f"  {fmt.ERR}[ERROR] feature_similarity request failed{fmt.RESET}")
        return ["# similarity", "request failed"], "error"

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
        out_path = args.output or f"similarity_{feature}_{int(time.time())}.md"
        Path(out_path).write_text("\n".join(md))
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
            for f in a_only[:10]:
                print(f"    {fmt.feat_label(f['feature'])}  act={f['activation']:.5f}")
        if b_only:
            print(f"  {fmt.DIM}B-only (top 10):{fmt.RESET}")
            for f in b_only[:10]:
                print(f"    {fmt.feat_label(f['feature'])}  act={f['activation']:.5f}")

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
        out_path = args.output or f"contrast_{int(time.time())}.md"
        Path(out_path).write_text("\n".join(md))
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
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if not quiet:
        fmt.section(f"scan individual · {len(features)} features")
        fmt.kv("model", info['model_id'])
        fmt.kv("scale range", f"[{scan_min}, {scan_max}] in {scan_steps} steps")
        fmt.kv("prompt", fmt.trunc(prompt))
        fmt.kv("chat_template", "yes" if use_chat else "no")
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
        out_path = args.output or f"scan_individual_{int(time.time())}.md"
        Path(out_path).write_text("\n".join(md))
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
    top_p = getattr(args, 'top_p', 0.9)
    quiet = getattr(args, '_quiet', False)
    show_progress = not quiet or getattr(args, '_show_progress', False)

    if not quiet:
        fmt.section(f"steer · {fmt.feat_label(feature, scale)}")
        fmt.kv("model", info['model_id'])
        fmt.kv("prompt", fmt.trunc(prompt))
        fmt.kv("chat_template", "yes" if use_chat else "no")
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
        print(f"  {generated[:300]}")

    md = [
        "# steer",
        f"feature: {feature}",
        f"scale: {scale}",
        f"prompt: {repr(prompt)}",
        f"use_chat_template: {use_chat}",
        f"model: {info['model_id']}",
        "",
        "## output",
        "",
        generated,
    ]

    summary = f"feat {feature} × {scale}"

    if not quiet:
        out_path = args.output or f"steer_{feature}_{int(time.time())}.md"
        Path(out_path).write_text("\n".join(md))
        print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# MODE: top_activating — logit-lens view of a feature
# ═══════════════════════════════════════════════

def cmd_top_activating(args):
    """Find vocabulary tokens most aligned with a feature's decoder direction."""
    info = get_info()
    feature = args.feature
    top_k = args.top_k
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
        for i, t in enumerate(top_tokens[:top_k]):
            print(f"    {i+1:>3d}. {fmt.FEAT}{repr(t['token']):<20s}{fmt.RESET}  score={t['score']:.5f}")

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
        out_path = args.output or f"top_activating_{feature}_{int(time.time())}.md"
        Path(out_path).write_text("\n".join(md))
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
        "",
    ]

    for feat_str, finfo in feat_data.items():
        total = finfo["total_activation"]
        mx = finfo["max_activation"]
        firing = finfo["firing_tokens"]
        top_toks = finfo["tokens"][:5]
        tok_str = "  ".join(f"{repr(t['token'])}:{t['activation']:.2f}" for t in top_toks)

        if not quiet:
            print(f"  {fmt.FEAT}{feat_str:>6s}{fmt.RESET}  {total:>8.3f}  {mx:>8.3f}  {firing:>6d}  {fmt.DIM}{tok_str[:60]}{fmt.RESET}")

        md.append(f"## feat {feat_str}")
        md.append(f"total: {total:.5f} | max: {mx:.5f} | firing_tokens: {firing}")
        for t in finfo["tokens"]:
            md.append(f"  pos {t['position']}: {repr(t['token'])} act={t['activation']:.5f}")
        md.append("")

    summary = f"{len(feat_data)} feats checked"

    if not quiet:
        out_path = args.output or f"feature_activations_{int(time.time())}.md"
        Path(out_path).write_text("\n".join(md))
        print(f"\n  {fmt.DIM}→ {out_path}{fmt.RESET}\n")

    return md, summary


# ═══════════════════════════════════════════════
# Project / batch mode
# ═══════════════════════════════════════════════

def _make_args_from_query(query: dict, defaults: argparse.Namespace) -> argparse.Namespace:
    """Build an argparse.Namespace from a batch query dict, filling defaults."""
    args = argparse.Namespace()
    # Copy common defaults
    args.output = None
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
    elif mode == "similarity":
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
    elif mode == "top_activating":
        args.feature = query["feature"]
        args.top_k = query.get("top_k", 50)
    elif mode == "feature_activations":
        args.text = query["text"]
        args.features = query["features"]
        args.use_chat_template = query.get("use_chat_template", False)
    elif mode == "steer":
        args.feature = query["feature"]
        args.prompt = query.get("prompt", "Today, I want to talk about")
        args.scale = query.get("scale", 2.0)
        args.use_chat_template = query.get("use_chat_template", False)
        args.top_p = query.get("top_p", 0.9)

    return args


_MODE_FN = {
    "keyword": cmd_keyword,
    "analyze": cmd_analyze,
    "pipeline": cmd_pipeline,
    "sweep": cmd_sweep,
    "cluster": cmd_cluster,
    "similarity": cmd_similarity,
    "contrast": cmd_contrast,
    "scan_individual": cmd_scan_individual,
    "top_activating": cmd_top_activating,
    "feature_activations": cmd_feature_activations,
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


def _build_steer_md(feature, scale, prompt, use_chat, info, generated):
    """Build markdown output for a single steer result."""
    return [
        "# steer",
        f"feature: {feature}",
        f"scale: {scale}",
        f"prompt: {repr(prompt)}",
        f"use_chat_template: {use_chat}",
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
        use_chat, max_tokens, temp, top_p = key[2:]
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
            md = _build_steer_md(feature, scale, prompt, use_chat, info, generated)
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
        use_chat, max_tokens, temp, top_p = key[2:]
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
        })
        elapsed = time.time() - t0

        if not data:
            continue

        feat_to_gen = {r["feature"]: r["generated"] for r in data["results"]}
        per_elapsed = elapsed / len(entries)
        for idx, feature in entries:
            generated = feat_to_gen.get(feature, "(failed)")
            md = _build_steer_md(feature, scale, prompt, use_chat, info, generated)
            results[idx] = (md, f"feat {feature} × {scale}", per_elapsed)
            used.add(idx)

        batch_log.append(
            f"  {fmt.BLUE}⚡{fmt.RESET} batched {len(entries)} steer queries → "
            f"steer_batch {len(features)} feats × {scale} "
            f"{fmt.DIM}({elapsed:.1f}s){fmt.RESET}"
        )

    return results, batch_log


def run_project(project_name: str, queries: list[dict], defaults: argparse.Namespace,
                run_name: str | None = None):
    """Run multiple queries and write all outputs to a project folder."""
    if run_name:
        out_dir = Path(project_name) / run_name
    else:
        out_dir = Path(project_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_q = len(queries)
    all_blocks: list[str] = []  # for the combined .md

    subtitle = f"{total_q} queries"
    if run_name:
        subtitle += f" · run: {run_name}"
    fmt.header_box(project_name, subtitle)
    print(f"  {fmt.DIM}Output:  {out_dir}/{fmt.RESET}\n")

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
            out_path = str(out_dir / f"{i+1:02d}_{mode}.md")
            Path(out_path).write_text("\n".join(md_lines))

            label = f"query {i+1}: {mode}"
            all_blocks.append(f"## {label}")
            all_blocks.append("")
            all_blocks.append("```md")
            all_blocks.extend(md_lines)
            all_blocks.append("```")
            all_blocks.append("")

            fmt.step_batch(step_num, total_q, mode, summary, elapsed)
            continue

        fn = _MODE_FN.get(mode)
        if not fn:
            fmt.step_err(step_num, total_q, mode)
            continue

        args = _make_args_from_query(query, defaults)
        args.output = str(out_dir / f"{i+1:02d}_{mode}.md")

        t0 = time.time()
        md_lines, summary = fn(args)
        elapsed = time.time() - t0

        Path(args.output).write_text("\n".join(md_lines))

        label = f"query {i+1}: {mode}"
        all_blocks.append(f"## {label}")
        all_blocks.append("")
        all_blocks.append("```md")
        all_blocks.extend(md_lines)
        all_blocks.append("```")
        all_blocks.append("")

        fmt.step_ok(step_num, total_q, mode, summary, elapsed)

    # Write combined project file
    stem = run_name or project_name
    combined = [f"# {project_name}"]
    if run_name:
        combined.append(f"run: {run_name}")
    combined.extend([f"queries: {total_q}", ""])
    combined.extend(all_blocks)
    combined_path = out_dir / f"{stem}.md"
    combined_path.write_text("\n".join(combined))

    print(f"\n  {fmt.DIM}Combined output → {combined_path}{fmt.RESET}\n")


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
            if arg in ("--project", "--run") and i + 1 < len(argv):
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
    p.add_argument("--project", help="Project name — outputs go to a folder")
    p.add_argument("--run", help="Run name within a project (outputs to runs/<project>/<run>/)")
    p.add_argument("--batch", help="Path to JSON file with query array")

    sub = p.add_subparsers(dest="mode")

    # ── shared args ──
    def add_common(sp):
        sp.add_argument("--output", "-o", help="Output file path")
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

    # ── similarity ──
    sp = sub.add_parser("similarity", help="Find nearest neighbor features in W_dec cosine space")
    add_common(sp)
    sp.add_argument("--feature", "-f", type=int, required=True, help="Source feature index")
    sp.add_argument("--top-n", type=int, default=20, help="Number of neighbors to return")
    sp.set_defaults(func=cmd_similarity)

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
    sp.set_defaults(func=lambda a: _cli_scan_individual(a))

    # ── top_activating ──
    sp = sub.add_parser("top_activating",
                        help="Find vocabulary tokens most aligned with a feature direction")
    add_common(sp)
    sp.add_argument("--feature", "-f", type=int, required=True, help="Feature index")
    sp.add_argument("--top-k", type=int, default=50, help="Number of tokens to return")
    sp.set_defaults(func=cmd_top_activating)

    # ── feature_activations ──
    sp = sub.add_parser("feature_activations",
                        help="Check specific feature activations on specific text")
    add_common(sp)
    sp.add_argument("--text", "-t", required=True, help="Input text")
    sp.add_argument("--features", "-f", required=True,
                    help="Comma-separated feature IDs")
    sp.add_argument("--use-chat-template", action="store_true", default=False)
    sp.set_defaults(func=lambda a: _cli_feature_activations(a))

    # ── Parse ──
    args = p.parse_args(argv)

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

        if not queries:
            print("[ERROR] --project requires either inline JSON or --batch <file>")
            sys.exit(1)

        if not isinstance(queries, list):
            queries = [queries]

        run_project(args.project, queries, args, run_name=getattr(args, 'run', None))
    elif args.mode:
        args.func(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
