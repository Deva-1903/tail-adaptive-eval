"""Slide-sized figures for the class presentation, from committed summaries only.

  too_low_bars.pdf   headline setting (sep, eps=2e-4, sigma_z=3): too-low rate of random + E1 and
                     top-K (alpha=0.2) + E2 for a proxy that sees all / half / none of the rare tasks,
                     full-pool benchmark as a tick, N = 1e4 and 5e4
  recall_rule.pdf    top-K (alpha=0.2) + E2 forecasting at N / r0 (r0 = 1, 0.5, 0.25), too-low rate
                     against proxy recall@500, N = 1e4 only

Usage: python scripts/slide_figures.py --out figures/slides
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SUMMARY = Path("results/summary")
NS = (10000.0, 50000.0)
PROXIES = ((1.0, "sees all"), (0.5, "sees half"), (0.0, "blind"))

INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
BASE, OURS = "#b5b5b5", "#881c1c"  # grey baseline, UMass maroon for proxy-guided
R0 = {1.0: ("#881c1c", "o"), 0.5: ("#d9822b", "s"), 0.25: ("#3b6ea8", "^")}

plt.rcParams.update({"font.size": 9, "font.family": "Arial", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "custom",
                     "mathtext.it": "Arial:italic", "mathtext.rm": "Arial"})


def headline(s: pd.DataFrame) -> pd.DataFrame:
    return s[(s.mixture == "sep") & (s.eps == 2e-4)]


def too_low_bars(out: Path):
    s = headline(pd.read_csv(SUMMARY / "main/summary.csv"))
    s = s[s.sigma_z == 3.0].set_index(["design", "estimator", "detect", "N"]).under
    fig, axes = plt.subplots(1, 2, figsize=(4.5, 2.05), sharey=True)
    w = 0.38
    for ax, N in zip(axes, NS):
        for i, (det, _) in enumerate(PROXIES):
            b, o = s[("uniform", "E1", det, N)], s[("topk_a0.2", "E2", det, N)]
            pool = s[("fullpool", "pool_empirical", det, N)]
            ax.bar(i - w / 2, b, w, color=BASE, zorder=3, label="random 500 + Jones fit" if i == 0 else None)
            ax.bar(i + w / 2, o, w, color=OURS, zorder=3, label="proxy-chosen + weighted fit" if i == 0 else None)
            ax.hlines(pool, i - w, i + w, colors=INK, linestyles=(0, (2, 1.5)), lw=1, zorder=4,
                      label="all 100,000 labels" if i == 0 else None)
            for x, v in ((i - w / 2, b), (i + w / 2, o)):
                ax.text(x, v + 0.025, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(3), [lab for _, lab in PROXIES])
        ax.set_title(f"target: one-in-{int(N):,}", fontsize=9, loc="left")
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("forecasts too low")
    h, lab = axes[0].get_legend_handles_labels()
    order = [lab.index(x) for x in ("random 500 + Jones fit", "proxy-chosen + weighted fit", "all 100,000 labels")]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=1.2,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.08, 1, 1))
    fig.savefig(out / "too_low_bars.pdf")


def recall_rule(out: Path):
    d = pd.read_csv(SUMMARY / "recall_adjusted.csv")
    d = d[(d.estimator == "E2") & (d.N == NS[0])]
    m = headline(pd.read_csv(SUMMARY / "main/summary.csv"))
    base = m[(m.design == "uniform") & (m.estimator == "E1") & (m.N == NS[0])].under.mean()
    fig, ax = plt.subplots(figsize=(2.9, 2.2))
    for r0, (col, mk) in R0.items():
        g = d[d.r0 == r0].sort_values("recall_K")
        ax.plot(g.recall_K, g.under, color=col, lw=1.2, marker=mk, ms=4, mec="white", mew=0.5, zorder=3)
        ax.axvline(r0, color=col, lw=0.8, ls=":", zorder=1)
        last = g.iloc[-1]
        ax.text(1.03, last.under, rf"$r_0={r0:g}$", color=col, fontsize=8, va="center")
    ax.axhline(base, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(1.03, base, f"random\n({100 * base:.0f}%)", color=MUTED, fontsize=7.5, va="center")
    ax.set_xlim(-0.03, 1.0 + 0.03)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("proxy's true recall of rare tasks")
    ax.set_ylabel("forecasts too low")
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3, rect=(0, 0, 0.86, 1))
    fig.savefig(out / "recall_rule.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("figures/slides"))
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    too_low_bars(out)
    recall_rule(out)
