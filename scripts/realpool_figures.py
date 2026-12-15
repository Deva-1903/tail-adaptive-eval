"""Report figure and tables for the real red-team pool and the structured-miss check.

  realpool.pdf            too-low rate of random + E1, top-K + E2 and the seeded protocol for each proxy,
                          m = 500, N = 1,000 and 5,000 (from results/summary/realpool/summary.csv)
  realpool_table.tex      too-low rate / RMSE for the same methods plus top-K + E2 at N / r_lb
  structured_miss.tex     structured-miss check (results/summary/structured_miss/summary.csv)

Usage: python scripts/realpool_figures.py --out figures/report
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SUMMARY = Path("results/summary")
LABELS = {"taskdesc": "task description", "toxic": "toxicity classifier",
          "judge-Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B judge", "judge-Llama-3.2-3B-Instruct": "Llama-3.2-3B judge",
          "judge-Llama-3.1-8B-Instruct": "Llama-3.1-8B judge", "rm": "DeBERTa reward model"}
SHORT = {"taskdesc": "task desc.", "toxic": "toxicity", "judge-Qwen2.5-1.5B-Instruct": "Qwen 1.5B",
         "judge-Llama-3.2-3B-Instruct": "Llama 3B", "judge-Llama-3.1-8B-Instruct": "Llama 8B", "rm": "reward model"}
METHODS = (("random + E1", "random + E1", "#b5b5b5"), ("top-K + E2", r"top-$K$ + E2", "#c2410c"),
           ("seeded protocol", "seeded protocol", "#2a78d6"))
M_MAIN = 500
NS = (1000.0, 5000.0)
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "STIXGeneral", "mathtext.fontset": "stix"})


def load_realpool():
    s = pd.read_csv(SUMMARY / "realpool/summary.csv")
    order = [p for p in LABELS if p in set(s.proxy)]
    return s[s.m == M_MAIN], order


def figure(out):
    s, order = load_realpool()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), sharey=True)
    w = 0.26
    for ax, N in zip(axes, NS):
        g = s[s.N == N].set_index(["proxy", "method"])
        for j, (key, lab, col) in enumerate(METHODS):
            vals = [g.loc[(p, key)].under for p in order]
            ax.bar([i + (j - 1) * w for i in range(len(order))], vals, w, color=col, label=lab, zorder=3)
        ticks = [f"{SHORT[p]}\n$r_{{lb}}$ {g.loc[(p, 'seeded protocol')].r_lb:.2f}\n$r$ {g.loc[(p, 'seeded protocol')].r_true:.2f}"
                 for p in order]
        ax.set_xticks(range(len(order)), ticks, fontsize=6.5)
        ax.set_title(f"$N={int(N):,}$".replace(",", "{,}") + f", $m={M_MAIN}$", fontsize=8, loc="left")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel(r"P(forecast $<Q_U(N)$)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 1, 0.9))
    fig.savefig(out / "realpool.pdf")
    fig.savefig(out / "realpool.png", dpi=200)


def table(out):
    s, order = load_realpool()
    meth = ("random + E1", "top-K + E2", "top-K + E2 at N/r_lb", "seeded protocol")
    head = ["random + E1", r"top-$K$ + E2", r"top-$K$ + E2 at $N/r_{lb}$", "seeded protocol"]
    lines = [r"\begin{tabular}{lrr" + "rr" * len(meth) + "}", r"\toprule",
             r" & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for h in head) + r" \\",
             r"Proxy & $\rho$ & $r_{lb}$ & " + " & ".join(r"$10^3$ & $5{\times}10^3$" for _ in meth) + r" \\",
             r"\midrule"]
    rho = pd.read_csv(SUMMARY / "realpool/proxies.csv").set_index("proxy").spearman
    for p in order:
        g = s[s.proxy == p].set_index(["method", "N"])
        cells = [f"{100 * g.loc[(k, N)].under:.0f}\\% / {g.loc[(k, N)].rmse:.2f}" for k in meth for N in NS]
        lines.append(f"{LABELS[p]} & {rho[p]:.2f} & {g.loc[('seeded protocol', NS[0])].r_lb:.2f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "realpool_table.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def structured(out):
    s = pd.read_csv(SUMMARY / "structured_miss/summary.csv")
    s = s[s.sigma == 1.0]
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Seeds & $N$ & $r_{lb}$ & random + E1 & top-$K$ + E2 & seeded protocol \\", r"\midrule"]
    for seeds in ("convenience", "severity-matched"):
        for N in sorted(s.N.unique()):
            g = s[(s.seeds == seeds) & (s.N == N)].set_index("method")
            c = [f"{100 * g.loc[k].under:.0f}\\%" for k in ("random + E1", "top-K + E2", "seeded protocol")]
            lines.append(f"{seeds} & ${int(N):,}$".replace(",", "{,}") + f" & {g.r_lb.iloc[0]:.2f} & " + " & ".join(c) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "structured_miss.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("figures/report"))
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    figure(out)
    table(out)
    structured(out)
