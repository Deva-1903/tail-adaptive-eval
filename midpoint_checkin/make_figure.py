"""Check-in figure: top-K (alpha=0.2) + E2 relative to uniform + E1, versus proxy rare-mode recall.

Separated mixture, eps=2e-4, all 12 proxy settings of the main grid (sigma_z x detection rate).
Usage: python midpoint_checkin/make_figure.py results/summary/main/summary.csv midpoint_checkin/fig_tradeoff.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3df"
SERIES = {10000.0: dict(color="#2a78d6", marker="o", label=r"$N=10^4$"),
          50000.0: dict(color="#eb6834", marker="s", label=r"$N=5\times10^4$")}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "STIXGeneral", "mathtext.fontset": "stix"})


def main(src, dst):
    s = pd.read_csv(src)
    s = s[(s.mixture == "sep") & (s.eps == 2e-4)]
    key = ["sigma_z", "detect", "N"]
    base = s[(s.design == "uniform") & (s.estimator == "E1")].set_index(key)
    w = s[(s.design == "topk_a0.2") & (s.estimator == "E2")].set_index(key)
    d = w[["recall_K"]].copy()
    d["ratio"] = w.rmse / base.rmse
    d["dunder"] = w.under - base.under
    d = d.reset_index()

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 1.85))
    for N, st in SERIES.items():
        g = d[d.N == N]
        kw = dict(color=st["color"], marker=st["marker"], s=26, edgecolor="white", linewidth=0.8,
                  label=st["label"], zorder=3)
        a.scatter(g.recall_K, g.ratio, **kw)
        b.scatter(g.recall_K, g.dunder, **kw)
    a.axhline(1.0, color=MUTED, lw=1, zorder=1)
    a.set_yscale("log")
    a.set_ylim(0.075, 1.5)
    a.set_yticks([0.1, 0.2, 0.5, 1])
    a.minorticks_off()
    a.set_yticklabels(["0.1", "0.2", "0.5", "1"])
    a.set_ylabel("RMSE / RMSE(uniform)")
    a.set_title("(a) RMSE relative to uniform (below 1 = better)", fontsize=8, loc="left")
    b.axhline(0.0, color=MUTED, lw=1, zorder=1)
    b.set_ylim(-0.65, 0.3)
    b.set_ylabel(r"$\Delta$ P(forecast $<Q(N)$)")
    b.title.set_fontsize(8)
    b.set_title("(b) Change in P(under-predict) (below 0 = better)", fontsize=8, loc="left")
    for ax in (a, b):
        ax.set_xlabel("proxy rare-mode recall@500")
        ax.set_xlim(-0.04, 1.04)
        ax.grid(color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    a.legend(frameon=False, loc="lower left", fontsize=7, handletextpad=0.2)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(dst)
    fig.savefig(dst.replace(".pdf", ".png"), dpi=200)
    print(d.sort_values(["N", "recall_K"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
