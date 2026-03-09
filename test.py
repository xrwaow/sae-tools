"""
Quick test client for the SAE API.

Just edit the calls at the bottom and run:
    uv run python test.py
"""

import requests

BASE = "http://localhost:8000"


# ── ANSI colors ──────────────────────────────

class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    HEADER  = "\033[38;5;75m"
    TOKEN   = "\033[38;5;222m"
    ACT_HI  = "\033[38;5;196m"
    ACT_MED = "\033[38;5;208m"
    ACT_LO  = "\033[38;5;250m"
    GREEN   = "\033[38;5;114m"
    CYAN    = "\033[38;5;81m"


def _act_color(val: float, mx: float) -> str:
    if mx <= 0: return C.ACT_LO
    r = val / mx
    return C.ACT_HI if r > 0.7 else C.ACT_MED if r > 0.3 else C.ACT_LO


def _bar(val: float, mx: float, w: int = 15) -> str:
    if mx <= 0: return " " * w
    n = min(int(round(val / mx * w)), w)
    return "█" * n + "░" * (w - n)


# ── API helpers ──────────────────────────────

def _post(path, json, timeout=60):
    url = f"{BASE}{path}"
    try:
        r = requests.post(url, json=json, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        print(f"\n  {C.ACT_HI}ERROR:{C.RESET} can't connect to {url}")
        print(f"  {C.DIM}start the server first:  uv run python api_sae.py -c <ckpt>{C.RESET}\n")
    except requests.HTTPError as e:
        print(f"\n  {C.ACT_HI}ERROR:{C.RESET} {e}\n  {C.DIM}{r.text}{C.RESET}\n")
    return None


def _get(path, timeout=5):
    try:
        r = requests.get(f"{BASE}{path}", timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        print(f"\n  {C.ACT_HI}ERROR:{C.RESET} can't connect to {BASE}{path}")
    return None


# ── Pretty printers ─────────────────────────

def _print_analyze(data: dict, prompt: str):
    print()
    print(f"  {C.HEADER}{'═' * 70}{C.RESET}")
    print(f"  {C.HEADER}  SAE Feature Analysis{C.RESET}")
    print(f"  {C.HEADER}{'═' * 70}{C.RESET}")
    print(f"  {C.DIM}prompt ({data['num_tokens']} tokens): {prompt[:80]}{C.RESET}\n")

    print(f"  {C.BOLD}Summary{C.RESET}")
    print(f"  avg L0           {data['avg_l0']:.1f}")
    print(f"  avg cos sim      {data['avg_cos_sim']:.4f}")
    print(f"  avg recon loss   {data['avg_recon_loss']:.4f}\n")

    mx = max((t["top_features"][0]["activation"] if t["top_features"] else 0)
             for t in data["per_token"])

    print(f"  {C.BOLD}Per-token features{C.RESET}")
    print(f"  {C.DIM}{'─' * 66}{C.RESET}")

    for t in data["per_token"]:
        tok = repr(t["token"])[1:-1]
        if len(tok) > 20: tok = tok[:17] + "..."
        print(
            f"\n  {C.TOKEN}[{t['position']:3d}]{C.RESET} "
            f"{C.BOLD}{tok:<20s}{C.RESET} "
            f"{C.DIM}id={t['token_id']:<6d}{C.RESET}  "
            f"L0={t['l0']:3d}  cos={t['cos_sim']:.3f}  loss={t['recon_loss']:.3f}"
        )
        for f in t["top_features"]:
            v = f["activation"]
            color = _act_color(v, mx)
            print(f"        {color}feat {f['index']:>6d}  {_bar(v, mx)}  {v:8.3f}{C.RESET}")

    print(f"\n  {C.DIM}{'─' * 66}{C.RESET}\n")


def _print_analyze_plain(data: dict, prompt: str):
    """Compact plain-text output — easy to pipe to an LLM or grep."""
    hdr = f"prompt={repr(prompt)}  tokens={data['num_tokens']}"
    #sep = "─" * max(len(hdr) + 4, 72)
    sep = "---"
    print(f"\n{sep}")
    print(f"  {hdr}")
    print(f"  avg_l0={data['avg_l0']:.1f}  avg_cos={data['avg_cos_sim']:.4f}  avg_loss={data['avg_recon_loss']:.4f}")
    print(sep)
    for t in data["per_token"]:
        feats = "  ".join(f"{f['index']:4d}: {f['activation']:.3f}" for f in t["top_features"])
        #print(f"  [{t['position']:03d}] {repr(t['token']):<15s}  L0={t['l0']:2d}  cos={t['cos_sim']:.3f}  | {feats}")
        print(f"{repr(t['token'])} -> {feats}")
    print(f"{sep}")


def _print_steer(data: dict):
    print()
    print(f"  {C.HEADER}{'═' * 70}{C.RESET}")
    print(f"  {C.HEADER}  SAE Steered Generation{C.RESET}")
    print(f"  {C.HEADER}{'═' * 70}{C.RESET}")
    if data.get("features"):
        pairs = ", ".join(f"{f}×{s}" for f, s in data["features"].items())
        print(f"  {C.DIM}features: {pairs}{C.RESET}")
    elif data.get("feature") is not None:
        print(f"  {C.DIM}feature {data['feature']}  ×  scale {data['scale']}{C.RESET}")
    print(f"\n  {C.BOLD}Prompt:{C.RESET}    {C.DIM}{data['prompt']}{C.RESET}")
    print(f"  {C.BOLD}Generated:{C.RESET}  {C.GREEN}{data['generated']}{C.RESET}")
    print(f"\n  {C.DIM}{'─' * 66}{C.RESET}\n")


def _print_info(data: dict):
    print(f"\n  {C.HEADER}SAE Server Info{C.RESET}")
    for k, v in data.items():
        print(f"  {C.DIM}{k:<16s}{C.RESET} {v}")
    print()


# ── Public API ───────────────────────────────

def analyze(text: str, top_k: int = 10, *, chat: bool = False, plain: bool = False):
    """Analyze which SAE features fire for each token."""
    data = _post("/analyze", {"text": text, "top_k": top_k, "use_chat_template": chat})
    if data:
        (_print_analyze_plain if plain else _print_analyze)(data, text)
    return data


def steer(prompt: str, feature: int, scale: float = 5.0, *,
          max_tokens: int = 64, temp: float = 0.7, top_p: float = 0.9,
          chat: bool = False):
    """Generate text with a single SAE feature amplified."""
    data = _post("/steer", {
        "prompt": prompt, "feature": feature, "scale": scale,
        "max_new_tokens": max_tokens, "temperature": temp,
        "top_p": top_p, "use_chat_template": chat,
    })
    if data:
        _print_steer(data)
    return data


def steer_multi(prompt: str, features: dict[int, float], *,
                max_tokens: int = 64, temp: float = 0.7, top_p: float = 0.9,
                chat: bool = False):
    """Generate text with multiple SAE features amplified at once."""
    data = _post("/steer_multi", {
        "prompt": prompt, "features": features,
        "max_new_tokens": max_tokens, "temperature": temp,
        "top_p": top_p, "use_chat_template": chat,
    })
    if data:
        _print_steer(data)
    return data


def info():
    """Print server/model info."""
    data = _get("/info")
    if data:
        _print_info(data)
    return data


# ══════════════════════════════════════════════
#  Edit below & run:  uv run python test.py
# ══════════════════════════════════════════════

if __name__ == "__main__":

    # -- check what's loaded --
    # info()

    # -- analyze features (pretty) --
    """
    analyze("The Golden Gate Bridge is one of the most photographed landmarks in the world", plain=True)
    analyze("I walked across the Golden Gate Bridge this morning", plain=True)
    analyze("The red suspension bridge connects San Francisco to Marin County", plain=True)
    analyze("San Francisco's most iconic landmark is painted international orange", plain=True)
    analyze("The bridge over the Golden Gate strait opened in 1937", plain=True)
    analyze("Joseph Strauss designed the famous bridge in the San Francisco Bay Area", plain=True)
    analyze("The tower rose above the morning fog over the bay", plain=True)
    analyze("I drove across the Bay Bridge to Oakland", plain=True)
    analyze("The Brooklyn Bridge spans the East River in New York", plain=True)
    analyze("Suspension bridges are common in coastal cities around the world", plain=True)
    """

    # -- analyze features (plain / LLM-friendly) --
    # analyze("Fog covers the suspension bridge", plain=True)

    # -- steer with one feature --
    # steer("The capital of France is", feature=5991, scale=1.1)

    # -- steer with multiple features --
    #steer_multi("Today, I want to talk about", features={3544: 1.5})
    #steer_multi("Today, I want to talk about", features={3544: 1.5})
    #steer_multi("Today, I want to talk about", features={3544: 1.5})
    #steer_multi("Today, I want to talk about", features={3544: 1.5})

    #steer("I disagree with your last answer.", feature=5991, scale=1.1)
    scale1 = 1.5
    steer_multi("You made a mistake.", features={5440:scale1})#, 1886:scale1, 5714:scale1, 6627:scale1, 2762:scale1})
