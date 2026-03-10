"""
CLI formatting helpers — colours, bars, and section headers for SAE tools.
"""

from __future__ import annotations

import re
import unicodedata

# ── ANSI palette ──────────────────────────────────────────────────────────────

RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[38;2;120;120;120m"
#HEADER  = "\033[38;5;97m"
HEADER    = "\033[38;2;139;107;157m"  # #8b6b9d
FEAT    = "\033[38;2;155;123;181m"  # #9b7bb5 — feature IDs, numeric accents
TOKEN   = "\033[38;2;181;137;0m"    # #b58900 — token text / aligned token labels
ACT_HI  = "\033[38;2;204;36;29m"    # #cc241d — high activation / hard errors
ACT_MED = "\033[38;2;215;153;33m"   # #d79921 — medium activation / warnings
ACT_LO  = "\033[38;2;131;148;150m"  # #839496 — low activation / de-emphasized values
GREEN   = "\033[38;2;133;153;0m"    # #859900
CYAN    = "\033[38;2;42;161;152m"   # #2aa198
BLUE    = "\033[38;2;38;139;210m"   # #268bd2
#BLUE    = "\033[38;2;139;107;157m"  # #8b6b9d
OK      = GREEN
ERR     = ACT_HI
WARN    = ACT_MED
MUTED   = DIM
DARK_FG = "\033[38;2;28;24;18m"
BG_HI   = "\033[48;2;232;177;74m"
BG_MED  = "\033[48;2;214;146;60m"
BG_LO   = "\033[48;2;176;117;45m"

FULL  = "█"
EMPTY = "░"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# ── helpers ───────────────────────────────────────────────────────────────────


def strip_ansi(s: str) -> str:
    """Remove ANSI escape codes from a string."""
    return ANSI_RE.sub("", s)


def collapse_ws(s: str) -> str:
    """Collapse all whitespace runs into single spaces."""
    return " ".join(s.split())


def _char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    if unicodedata.category(ch) in {"Cc", "Cf"}:
        return 0
    if unicodedata.east_asian_width(ch) in {"W", "F"}:
        return 2
    return 1


def display_width(s: str) -> int:
    """Return terminal display width, accounting for wide Unicode chars."""
    return sum(_char_width(ch) for ch in strip_ansi(s))


def fit_display(s: str, width: int, ellipsis: str = "…") -> str:
    """Truncate text to terminal width, preserving readable Unicode layout."""
    s = str(s)
    if width <= 0:
        return ""
    if display_width(s) <= width:
        return s

    ellipsis_w = display_width(ellipsis)
    if ellipsis_w >= width:
        return ellipsis

    out: list[str] = []
    current = 0
    limit = width - ellipsis_w
    for ch in s:
        ch_w = _char_width(ch)
        if current + ch_w > limit:
            break
        out.append(ch)
        current += ch_w
    return "".join(out) + ellipsis


def pad_display(s: str, width: int, align: str = "left") -> str:
    """Pad text using terminal display width instead of Python string length."""
    pad = max(width - display_width(s), 0)
    if align == "right":
        return " " * pad + s
    if align == "center":
        left = pad // 2
        return " " * left + s + " " * (pad - left)
    return s + " " * pad

def bar(value: int, total: int, width: int = 30) -> str:
    """Return a ██░░ progress bar string."""
    if total == 0:
        return EMPTY * width
    filled = int(value / total * width)
    return f"{GREEN}{FULL * filled}{DIM}{EMPTY * (width - filled)}{RESET}"


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "—"


def format_duration(seconds: float) -> str:
    """Format a duration in a compact human-readable form."""
    total_seconds = max(int(seconds), 0)
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def section(title: str, width: int = 62) -> None:
    """Print a coloured section divider."""
    pad = width - display_width(title) - 4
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
    print(f"  {DIM}{pad_display(label, label_w)}{RESET} {value}")


def row(label: str, count: int, total: int, extra: str = "", label_w: int = 20) -> None:
    """Print a histogram-style row with bar."""
    print(
        f"  {pad_display(label, label_w)} {FEAT}{count:>8,}{RESET}  "
        f"{DIM}{pct(count, total):>6}{RESET}  "
        f"{bar(count, total, 24)}"
        f"{'  ' + extra if extra else ''}"
    )


def trunc(s: str, n: int = 64) -> str:
    """Truncate a string, collapsing whitespace."""
    return fit_display(collapse_ws(s.strip()), n)


def act_color(value: float, max_value: float) -> str:
    """Colour activation-like values relative to a local maximum."""
    if max_value <= 0:
        return ACT_LO
    ratio = value / max_value
    if ratio > 0.7:
        return ACT_HI
    if ratio > 0.3:
        return ACT_MED
    return ACT_LO


def act_value(value: float, max_value: float, fmt_spec: str = ".3f") -> str:
    """Return a coloured numeric string for activation-like values."""
    return f"{act_color(value, max_value)}{format(value, fmt_spec)}{RESET}"


def act_bg_color(value: float, max_value: float) -> str:
    """Background colour for token-level activation heatmaps."""
    if max_value <= 0 or value <= 0:
        return ""
    ratio = value / max_value
    if ratio > 0.7:
        return BG_HI
    if ratio > 0.3:
        return BG_MED
    return BG_LO


def highlight_token(token: str, value: float, max_value: float) -> str:
    """Render a token with a heatmap-style background."""
    bg = act_bg_color(value, max_value)
    if not bg:
        return token
    return f"{DARK_FG}{bg}{token}{RESET}"


def feat_label(feature: int, scale: float | None = None) -> str:
    """Coloured feature tag, optionally with scale."""
    if scale is not None:
        return f"{FEAT}feat {feature}{RESET} × {scale}"
    return f"{FEAT}feat {feature}{RESET}"


def feat_text(feature: int | str, text: str, feature_w: int = 5) -> str:
    """Return a coloured `feat N` prefix followed by uncoloured text."""
    return f"{FEAT}feat {str(feature):>{feature_w}}{RESET}  {text}"


def step_ok(idx: int, total: int, mode: str, summary: str, elapsed: float,
            sample: str | None = None) -> None:
    """Log a completed project-mode step."""
    summary = fit_display(summary, 20)
    print(
        f"  {DIM}[{idx}/{total}]{RESET} {CYAN}{mode:<16s}{RESET} "
        f"{OK}✓{RESET}  {pad_display(summary, 20)} {DIM}({elapsed:>5.1f}s){RESET}"
    )
    if sample:
        print(f"      {DIM}{fit_display(sample, 72)}{RESET}")


def step_err(idx: int, total: int, mode: str, msg: str = "unknown mode") -> None:
    """Log a failed project-mode step."""
    print(f"  {DIM}[{idx}/{total}]{RESET} {CYAN}{mode:<16s}{RESET} {ERR}✗{RESET}  {msg}")


def step_batch(idx: int, total: int, mode: str, summary: str, elapsed: float,
               sample: str | None = None) -> None:
    """Log a batched project-mode step."""
    summary = fit_display(summary, 20)
    print(
        f"  {DIM}[{idx}/{total}]{RESET} {CYAN}{mode:<16s}{RESET} "
        f"{BLUE}⚡{RESET} {pad_display(summary, 20)} {DIM}({elapsed:>5.1f}s){RESET}"
    )
    if sample:
        print(f"      {DIM}{fit_display(sample, 72)}{RESET}")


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
