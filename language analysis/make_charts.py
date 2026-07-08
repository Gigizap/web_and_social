"""
Render the language-split PNG charts from ./out/summary.json (posts) and
./out/comments_summary.json (comments), into ./out/charts/.

Usage:  py "language analysis/make_charts.py"
"""

import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(THIS_DIR, "out")
CHARTS = os.path.join(OUT, "charts")
os.makedirs(CHARTS, exist_ok=True)

# dataviz reference palette (light mode); English/mother-tongue are CVD-safe.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
C_EN = "#2a78d6"
C_NATIVE = "#eb6834"
C_UNK = "#b8b6b0"

LANG_COLOR = {"english": C_EN, "native": C_NATIVE, "unknown": C_UNK}
LANG_LABEL = {"english": "English", "native": "Mother-tongue", "unknown": "Unknown / too short"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": SECONDARY,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _text_on(hexcolor):
    """(text_color, halo_color) legible on `hexcolor`: dark ink on light fills,
    white on dark fills."""
    r, g, b = (int(hexcolor[i:i + 2], 16) for i in (1, 3, 5))
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum > 150:
        return INK, "#ffffff"
    return "#ffffff", "#000000"


def _seg_label(ax, x, base, seg_h, count, frac, fill):
    """Count (+ pct) centered in a stacked segment, skipped when too thin."""
    if count <= 0 or frac < 0.05:
        return
    txt = f"{count}" if frac < 0.13 else f"{count}\n{100*frac:.0f}%"
    color, halo = _text_on(fill)
    ax.text(x, base + seg_h / 2, txt, ha="center", va="center",
            color=color, fontsize=12, fontweight="bold", linespacing=1.0,
            path_effects=[pe.withStroke(linewidth=2.4, foreground=halo)])


def stacked_by_group(groups, data, order, title, subtitle, fname, ylabel,
                     normalize=False):
    """Stacked bar per group. normalize=True scales each bar to 100% and prints
    the absolute total N above it."""
    fig, ax = plt.subplots(figsize=(7.2, 5))
    xs = range(len(groups))
    width = 0.62
    for xi, g in zip(xs, groups):
        total = sum(data[g].get(l, 0) for l in order)
        base = 0.0
        for lang in order:
            count = data[g].get(lang, 0)
            frac = (count / total) if total else 0
            seg_h = frac if normalize else count
            ax.bar(xi, seg_h, width, bottom=base, color=LANG_COLOR[lang],
                   edgecolor=SURFACE, linewidth=2, zorder=3)
            _seg_label(ax, xi, base, seg_h, count, frac, LANG_COLOR[lang])
            base += seg_h
        cap = f"N = {total}" if normalize else f"{total}"
        ax.text(xi, base + (0.02 if normalize else total * 0.02), cap,
                ha="center", va="bottom", color=INK, fontsize=11, fontweight="bold")

    ax.set_xticks(list(xs))
    ax.set_xticklabels(groups, color=INK, fontsize=11)
    if normalize:
        ax.set_ylim(0, 1.15)          # headroom for the N labels above each bar
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
        ax.set_ylabel("share of " + ylabel, fontsize=10)
    else:
        ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, color=INK, fontsize=14, fontweight="bold", loc="left", pad=18)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=SECONDARY,
            fontsize=10, ha="left", va="bottom")
    ax.margins(y=0.14)
    handles = [Patch(facecolor=LANG_COLOR[l], label=LANG_LABEL[l]) for l in order]
    ax.legend(handles=handles, frameon=False, ncol=len(order), loc="upper center",
              bbox_to_anchor=(0.5, -0.06), fontsize=10, handlelength=1.1)
    _style(ax)
    fig.tight_layout()
    path = os.path.join(CHARTS, fname)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def load(name):
    with open(os.path.join(OUT, name), "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    # posts by subreddit
    posts = load("summary.json")["subreddits"]
    pdata = {f"r/{s['subreddit']}": s["by_language"] for s in posts}
    ptot = sum(s["total_relevant"] for s in posts)
    stacked_by_group(
        list(pdata.keys()), pdata, ["english", "native"],
        "Relevant posts by written language",
        f"{ptot} posts matched across the 11-day window (2026-06-28 → 07-08)",
        "posts_language_by_sub.png", "posts")

    # comments by subreddit
    comm = load("comments_summary.json")["subreddits"]
    cdata = {f"r/{s['subreddit']}": s["by_language"] for s in comm}
    ctot = sum(s["total_gathered"] for s in comm)
    stacked_by_group(
        list(cdata.keys()), cdata, ["english", "native", "unknown"],
        "Comments gathered by written language",
        f"{ctot} comments gathered from the matched posts (bars normalized; N = volume)",
        "comments_language_by_sub.png", "comments", normalize=True)

    # comments by phase (both subs combined)
    phases = ["before", "match_day", "after"]
    plabel = {"before": "Before", "match_day": "Match day", "after": "After"}
    combined = {plabel[ph]: {"english": 0, "native": 0, "unknown": 0} for ph in phases}
    for s in comm:
        for ph in phases:
            for lang, n in s["by_phase_language"].get(ph, {}).items():
                combined[plabel[ph]][lang] += n
    stacked_by_group(
        list(combined.keys()), combined, ["english", "native", "unknown"],
        "Comment language over the match timeline",
        "Both foreign subs combined — bars normalized; N = comment volume per phase",
        "comments_language_by_phase.png", "comments", normalize=True)


if __name__ == "__main__":
    main()
