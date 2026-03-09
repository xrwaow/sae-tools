"""
CLI formatting helpers — colours, bars, and section headers for SAE tools.
"""

from __future__ import annotations

# ── ANSI palette ──────────────────────────────────────────────────────────────

RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
HEADER  = "\033[38;5;97m"
FEAT    = "\033[38;5;222m"     # gold — feature IDs, numeric values
ACT_HI  = "\033[38;5;196m"    # red — high activation
ACT_MED = "\033[38;5;208m"    # orange — medium activation
ACT_LO  = "\033[38;5;250m"    # light grey — low activation
GREEN   = "\033[38;5;114m"
CYAN    = "\033[38;5;81m"
BLUE    = "\033[38;5;111m"
OK      = GREEN
ERR     = "\033[38;5;196m"
WARN    = "\033[38;5;208m"
MUTED   = "\033[38;5;245m"

FULL  = "█"
EMPTY = "░"

# ── helpers ───────────────────────────────────────────────────────────────────

def bar(value: int, total: int, width: int = 30) -> str:
    """Return a ██░░ progress bar string."""
    if total == 0:
        return EMPTY * width
    filled = int(value / total * width)
    return f"{GREEN}{FULL * filled}{DIM}{EMPTY * (width - filled)}{RESET}"


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "—"


def section(title: str, width: int = 62) -> None:
    """Print a coloured section divider."""
    pad = width - len(title) - 4
    print(f"\n{HEADER}{BOLD}── {title} {'─' * max(pad, 2)}{RESET}")


def header_box(title: str, subtitle: str = "", width: int = 62) -> None:
    """Print a top-level header box."""
    print(f"\n{HEADER}{BOLD}{'═' * width}")
    print(f"  {title}")
    if subtitle:
        print(f"  {DIM}{subtitle}{BOLD}")
    print(f"{'═' * width}{RESET}")


def kv(label: str, value, label_w: int = 20) -> None:
    """Print a key : value line."""
    print(f"  {DIM}{label:<{label_w}}{RESET} {value}")


def row(label: str, count: int, total: int, extra: str = "", label_w: int = 20) -> None:
    """Print a histogram-style row with bar."""
    print(
        f"  {label:<{label_w}} {FEAT}{count:>8,}{RESET}  "
        f"{DIM}{pct(count, total):>6}{RESET}  "
        f"{bar(count, total, 24)}"
        f"{'  ' + extra if extra else ''}"
    )


def trunc(s: str, n: int = 64) -> str:
    """Truncate a string, collapsing whitespace."""
    s = s.strip().replace("\n", " ")
    return s[:n] + "…" if len(s) > n else s


def feat_label(feature: int, scale: float | None = None) -> str:
    """Coloured feature tag, optionally with scale."""
    if scale is not None:
        return f"{FEAT}feat {feature}{RESET} × {scale}"
    return f"{FEAT}feat {feature}{RESET}"


def step_ok(idx: int, total: int, mode: str, summary: str, elapsed: float) -> None:
    """Log a completed project-mode step."""
    print(
        f"  {DIM}[{idx}/{total}]{RESET} {CYAN}{mode:<16s}{RESET} "
        f"{OK}✓{RESET}  {summary:<20s} {DIM}({elapsed:>5.1f}s){RESET}"
    )


def step_err(idx: int, total: int, mode: str, msg: str = "unknown mode") -> None:
    """Log a failed project-mode step."""
    print(f"  {DIM}[{idx}/{total}]{RESET} {CYAN}{mode:<16s}{RESET} {ERR}✗{RESET}  {msg}")


def step_batch(idx: int, total: int, mode: str, summary: str, elapsed: float) -> None:
    """Log a batched project-mode step."""
    print(
        f"  {DIM}[{idx}/{total}]{RESET} {CYAN}{mode:<16s}{RESET} "
        f"{BLUE}⚡{RESET} {summary:<20s} {DIM}({elapsed:>5.1f}s){RESET}"
    )


def progress_line(
    done: int,
    total: int,
    hits: int,
    t0: float,
    width: int = 36,
    extra: str = "",
) -> None:
    """Print an inline progress bar with rate and ETA (overwrites current line)."""
    import time

    if total == 0:
        return
    frac = done / total
    filled = int(frac * width)
    bar_str = f"{GREEN}{FULL * filled}{DIM}{EMPTY * (width - filled)}{RESET}"
    elapsed = time.time() - t0 if t0 else 0
    rate = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0
    eta_str = f"ETA {eta:.0f}s" if eta > 0 else ""
    print(
        f"\r  {bar_str} {done:>6d}/{total}  "
        f"{MUTED}hits={hits}{RESET}  "
        f"{DIM}{rate:.1f} feat/s  {eta_str}{RESET}  {extra}",
        end="",
        flush=True,
    )
