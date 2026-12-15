"""Figures for the final class deck (slides/final.tex), in its green palette and IBM Plex Sans.

  final_too_low_bars.pdf   headline setting (sep, eps=2e-4, sigma_z=3): too-low rate of random + E1 and
                           top-K (alpha=0.2) + E2 for a proxy that sees all / half / none of the rare tasks,
                           with the full-pool benchmark as a dashed line, N = 1e4 and 5e4
  final_recall_rule.pdf    top-K (alpha=0.2) + E2 forecasting at N / r0 (r0 = 1, 0.5, 0.25), too-low rate
                           against proxy recall@500, N = 1e4

Reads committed summaries only. Usage: python scripts/deck_figures.py --out figures/slides
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

SUMMARY = Path("results/summary")
NS = (10000.0, 50000.0)
PROXIES = ((1.0, "sees all"), (0.5, "sees half"), (0.0, "blind"))

INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
BASE, OURS, GOLD, LIGHT = "#a4a69e", "#245a38", "#b0893e", "#4f9468"
R0 = {1.0: (OURS, "o"), 0.5: (GOLD, "s"), 0.25: (LIGHT, "^")}


def use_plex():
    """Register IBM Plex Sans from the TeX tree, falling back to the default sans if absent."""
    roots = [Path.home() / "Library/TinyTeX/texmf-dist/fonts/opentype/ibm/plex",
             Path("/usr/share/texmf/fonts/opentype/ibm/plex")]
    for root in roots:
        files = sorted(root.glob("IBMPlexSans-*.otf"))
        for f in files:
            font_manager.fontManager.addfont(str(f))
        if files:
            return "IBM Plex Sans"
    return "DejaVu Sans"


FAMILY = use_plex()
plt.rcParams.update({"font.size": 9, "font.family": FAMILY, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "custom",
                     "mathtext.it": f"{FAMILY}:italic", "mathtext.rm": FAMILY})
PCT = ["0%", "25%", "50%", "75%", "100%"]


def headline(s: pd.DataFrame) -> pd.DataFrame:
    return s[(s.mixture == "sep") & (s.eps == 2e-4)]


def too_low_bars(out: Path):
    s = headline(pd.read_csv(SUMMARY / "main/summary.csv"))
    s = s[s.sigma_z == 3.0].set_index(["design", "estimator", "detect", "N"]).under
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.45), sharey=True)
    w = 0.38
    for ax, N in zip(axes, NS):
        for i, (det, _) in enumerate(PROXIES):
            b, o = s[("uniform", "E1", det, N)], s[("topk_a0.2", "E2", det, N)]
            pool = s[("fullpool", "pool_empirical", det, N)]
            ax.bar(i - w / 2, b, w, color=BASE, zorder=3, label="random + standard fit" if i == 0 else None)
            ax.bar(i + w / 2, o, w, color=OURS, zorder=3, label="proxy-chosen + weighted fit" if i == 0 else None)
            ax.hlines(pool, i - w, i + w, colors=INK, linestyles=(0, (2.5, 1.5)), lw=1, zorder=4,
                      label="all 100,000 gold labels" if i == 0 else None)
            for x, v in ((i - w / 2, b), (i + w / 2, o)):
                ax.text(x, v + 0.02, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=8.5, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax.set_xticks(range(3), [lab for _, lab in PROXIES])
        ax.set_title(f"target: one-in-{int(N):,}", fontsize=10, loc="left")
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], PCT)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("forecasts that are too low")
    h, lab = axes[0].get_legend_handles_labels()
    order = [lab.index(x) for x in ("random + standard fit", "proxy-chosen + weighted fit", "all 100,000 gold labels")]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=3, frameon=False, fontsize=8.5, handlelength=1.4,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(pad=0.3, w_pad=1.5, rect=(0, 0.08, 1, 1))
    fig.savefig(out / "final_too_low_bars.pdf")


def recall_rule(out: Path):
    d = pd.read_csv(SUMMARY / "recall_adjusted.csv")
    d = d[(d.estimator == "E2") & (d.N == NS[0])]
    m = headline(pd.read_csv(SUMMARY / "main/summary.csv"))
    base = m[(m.design == "uniform") & (m.estimator == "E1") & (m.N == NS[0])].under.mean()
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    for r0, (col, mk) in R0.items():
        g = d[d.r0 == r0].sort_values("recall_K")
        ax.plot(g.recall_K, g.under, color=col, lw=1.4, marker=mk, ms=4.5, mec="white", mew=0.5, zorder=3)
        ax.axvline(r0, color=col, lw=0.8, ls=":", zorder=1)
        ax.text(1.03, g.iloc[-1].under, rf"$r_0={r0:g}$", color=col, fontsize=8, va="center")
    ax.axhline(base, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(1.03, base, f"random\n({100 * base:.0f}%)", color=MUTED, fontsize=7.5, va="center")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], PCT)
    ax.set_xlabel("proxy's true recall of rare tasks")
    ax.set_ylabel("forecasts that are too low")
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3, rect=(0, 0, 0.85, 1))
    fig.savefig(out / "final_recall_rule.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("figures/slides"))
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    too_low_bars(out)
    recall_rule(out)
