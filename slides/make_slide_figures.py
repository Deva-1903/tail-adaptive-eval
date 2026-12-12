"""Slide figures: large-type versions of the report's headline results.

Reads only committed summaries:
  results/summary/main/summary.csv      (headline too-low rates)
  results/summary/recall_adjusted.csv   (forecast at N / r0)
Writes slides/fig_headline.pdf and slides/fig_rule.pdf.

Run from the repo root: python slides/make_slide_figures.py
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides"

TEXT, TEXT2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": BASE, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "pdf.fonttype": 42,
})


def headline():
    s = pd.read_csv(ROOT / "results/summary/main/summary.csv")
    s = s[(s.mixture == "sep") & (s.eps == 2e-4) & (s.sigma_z == 3.0)]
    groups = [(1.0, "sees all"), (0.5, "sees half"), (0.0, "blind")]

    def rate(design, est, d, N):
        r = s[(s.design == design) & (s.estimator == est) & (s.detect == d) & (s.N == N)]
        return float(r.under.iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), sharey=True)
    x = np.arange(len(groups))
    w = 0.36
    for ax, N, title in zip(axes, [1e4, 5e4], ["one-in-10,000", "one-in-50,000"]):
        base = [rate("uniform", "E1", d, N) for d, _ in groups]
        guided = [rate("topk_a0.2", "E2", d, N) for d, _ in groups]
        pool = [rate("fullpool", "pool_empirical", d, N) for d, _ in groups]
        b1 = ax.bar(x - w / 2 - 0.01, base, w, color=BASE, label="random + Jones fit")
        b2 = ax.bar(x + w / 2 + 0.01, guided, w, color=BLUE, label="proxy-chosen + weighted fit")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.0%}",
                        ha="center", va="bottom", fontsize=11, color=TEXT, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
        for xi, p in zip(x, pool):  # unbiased full-pool benchmark
            ax.plot([xi - w - 0.05, xi + w + 0.05], [p, p], color=TEXT, lw=1.2, ls=(0, (2, 2)))
        ax.set_xticks(x, [g for _, g in groups])
        ax.set_title(f"target: {title}", loc="left", color=TEXT)
        ax.set_xlabel("proxy")
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("forecasts that are too low")
    h, l = axes[0].get_legend_handles_labels()
    h.append(mpl.lines.Line2D([], [], color=TEXT, lw=1.2, ls=(0, (2, 2))))
    l.append("all 100,000 gold labels")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, -0.02), handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "fig_headline.pdf", bbox_inches="tight")
    plt.close(fig)


def rule():
    r = pd.read_csv(ROOT / "results/summary/recall_adjusted.csv")
    r = r[(r.estimator == "E2") & (r.N == 1e4)]
    s = pd.read_csv(ROOT / "results/summary/main/summary.csv")
    s = s[(s.mixture == "sep") & (s.eps == 2e-4) & (s.design == "uniform") & (s.estimator == "E1") & (s.N == 1e4)]
    base = float(s.under.mean())

    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    ax.axhline(base, color=BASE, lw=1.6, ls="--")
    ax.text(1.22, base + 0.025, f"random + Jones fit ({base:.0%})", color=TEXT2, fontsize=11.5, ha="right")
    series = [(1.0, BLUE, "o", "$r_0 = 1$"), (0.5, ORANGE, "s", "$r_0 = 0.5$"), (0.25, AQUA, "^", "$r_0 = 0.25$")]
    for r0, c, mk, lab in series:
        d = r[r.r0 == r0].assign(rb=lambda t: t.recall_K.round(1))
        d = d.groupby("rb", as_index=False)[["recall_K", "under"]].mean()  # merge near-identical recalls
        ax.plot(d.recall_K, d.under, color=c, lw=2, marker=mk, ms=8, mec="white", mew=1.5, zorder=3)
        ax.text(d.recall_K.iloc[-1] + 0.03, d.under.iloc[-1], lab, color=TEXT, fontsize=11.5, va="center")
        if r0 < 1:
            ax.axvline(r0, color=c, lw=1.2, ls=":", zorder=1)
    ax.set_xlim(-0.02, 1.24)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("proxy's true recall of rare tasks")
    ax.set_ylabel("forecasts that are too low")
    ax.set_title("proxy-chosen + weighted fit at $N/r_0$; target one-in-10,000", loc="left", color=TEXT,
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_rule.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    headline()
    rule()
