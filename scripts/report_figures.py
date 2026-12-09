"""Final-report figures and tables, from committed summaries and raw samples only.

  main_table.{tex,md}   headline cell (sep, eps=2e-4, sigma_z=3): too-low rate and RMSE per design + estimator,
                        proxy sees all / half / none of the rare tasks, N = 1e4 and 5e4
  robustness.pdf        top-K (alpha=0.2) + E2 vs uniform + E1 against proxy recall@500, exp / normal / lognormal bulk
  lognormal_cliff.pdf   lognormal bulk, best-but-one proxy: share of top-K + E2 trials that land in the bulk,
                        by number of distinct rare tasks drawn (from results/raw_sample/robust_lognormal)
  recall_adjusted.pdf   top-K (alpha=0.2) + E2 forecasting at N / r0, too-low rate against proxy recall
                        (from results/summary/recall_adjusted.csv, written by scripts/recall_adjusted.py)

Usage: python scripts/report_figures.py --out figures/report
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SUMMARY = Path("results/summary")
CLIFF_RAW = Path("results/raw_sample/robust_lognormal")
CLIFF_MISS = 50.0  # |err| above this = forecast landed in the bulk (gap between bulk top and rare mode is ~117)
CLIFF_CAP = 12  # pool the few trials with more distinct rare draws than this

INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3df"
BULKS = {"main": ("exp", "#2a78d6", "o"), "robust_normal": ("normal", "#eb6834", "s"),
         "robust_lognormal": ("lognormal", "#2e9e6a", "^")}
NS = (10000.0, 50000.0)
RATIO_TICKS = (0.1, 0.2, 0.5, 1.0)  # RMSE is in score units, so only ratios to random + E1 compare across bulks
PROXIES = ((1.0, "sees all"), (0.5, "sees half"), (0.0, "blind"))  # detect -> label, headline sigma_z = 3
METHODS = (("uniform", "E1", "Random + E1 (baseline)"), ("topk_a0.0", "E1", "Proxy only, no weights + E1"),
           ("topk_a0.2", "E2", "Top-K, alpha 0.2 + E2"), ("topk_a0.2", "E3", "Top-K, alpha 0.2 + E3"),
           ("fullpool", "pool_empirical", "Full pool (benchmark)"))

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "STIXGeneral", "mathtext.fontset": "stix"})


def headline(s: pd.DataFrame) -> pd.DataFrame:
    return s[(s.mixture == "sep") & (s.eps == 2e-4)]


def main_table(out: Path):
    s = headline(pd.read_csv(SUMMARY / "main/summary.csv"))
    s = s[s.sigma_z == 3.0].set_index(["design", "estimator", "detect", "N"])
    cols = [(det, N) for det, _ in PROXIES for N in NS]
    rows = []
    for design, est, label in METHODS:
        cells = [s.loc[(design, est, det, N)] for det, N in cols]
        rows.append((label, [f"{100 * c.under:.0f}% / {c.rmse:.2f}" for c in cells]))
    disc = [s.loc[("topk_a0.2", "E2", det, N)].discovery for det, N in cols]
    disc_u = [s.loc[("uniform", "E1", det, N)].discovery for det, N in cols]
    rows.append(("Rare kind found (random / top-K)", [f"{100 * u:.0f}% / {100 * t:.0f}%" for u, t in zip(disc_u, disc)]))

    head = [f"{lab}, N={int(N):,}" for _, lab in PROXIES for N in NS]
    md = ["| Design + estimator | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    md += [f"| {lab} | " + " | ".join(v) + " |" for lab, v in rows]
    (out / "main_table.md").write_text("\n".join(md) + "\n")

    tex = [r"\begin{tabular}{l" + "rr" * len(PROXIES) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{Proxy {lab}}}" for _, lab in PROXIES) + r" \\",
           " & " + " & ".join(r"$10^4$ & $5\times10^4$" for _ in PROXIES) + r" \\", r"\midrule"]
    tex += [lab.replace("alpha 0.2", r"$\alpha=0.2$").replace("%", r"\%") + " & "
            + " & ".join(v).replace("%", r"\%") + r" \\" for lab, v in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "main_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


def robustness(out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex=True)
    for name, (bulk, color, marker) in BULKS.items():
        s = headline(pd.read_csv(SUMMARY / name / "summary.csv"))
        key = ["sigma_z", "detect", "N"]
        base = s[(s.design == "uniform") & (s.estimator == "E1")].set_index(key)
        w = s[(s.design == "topk_a0.2") & (s.estimator == "E2")].set_index(key)
        d = w[["recall_K"]].assign(ratio=w.rmse / base.rmse, d_under=w.under - base.under).reset_index()
        for j, N in enumerate(NS):
            g = d[d.N == N]
            kw = dict(color=color, marker=marker, s=22, edgecolor="white", linewidth=0.6, label=bulk, zorder=3)
            axes[0, j].scatter(g.recall_K, g.d_under, **kw)
            axes[1, j].scatter(g.recall_K, g.ratio, **kw)
    for j, N in enumerate(NS):
        axes[0, j].set_title(rf"$N={int(N):,}$".replace(",", r"{,}"), fontsize=8, loc="left")
        axes[1, j].axhline(1.0, color=MUTED, lw=1, zorder=1)
        axes[1, j].set_yscale("log")
        axes[1, j].set_yticks(RATIO_TICKS, [f"{v:g}" for v in RATIO_TICKS])
        axes[1, j].minorticks_off()
        axes[0, j].axhline(0.0, color=MUTED, lw=1, zorder=1)
        axes[1, j].set_xlabel("proxy rare-mode recall@500")
    axes[1, 0].set_ylabel("RMSE / RMSE(random + E1)")
    axes[0, 0].set_ylabel(r"$\Delta$ P(forecast $<Q(N)$)")
    for ax in axes.flat:
        ax.set_xlim(-0.04, 1.04)
        ax.grid(color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, loc="lower left", fontsize=7, handletextpad=0.2)
    for ax, lab in zip(axes.flat, "abcd"):
        ax.text(-0.02, 1.04, f"({lab})", transform=ax.transAxes, fontsize=8, ha="right")
    fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=1.5)
    fig.savefig(out / "robustness.pdf")
    fig.savefig(out / "robustness.png", dpi=200)


def lognormal_cliff(out: Path):
    d = pd.concat(pd.read_parquet(f) for f in sorted(CLIFF_RAW.glob("*.parquet")))
    x = d[(d.design == "topk_a0.2") & (d.estimator == "E2") & (d.N == NS[0])]
    t = (x.assign(seen=x.n_rare_unique.clip(upper=CLIFF_CAP), miss=x.err < -CLIFF_MISS)
         .groupby("seen").miss.agg(trials="count", share_in_bulk="mean").reset_index())
    t.to_csv(out / "lognormal_cliff.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.bar(t.seen, t.share_in_bulk, color="#2e9e6a", width=0.7, zorder=3)
    ax.set_xlabel("distinct rare tasks drawn (of about 20 in the pool)")
    ax.set_ylabel(f"share too low by $>{CLIFF_MISS:.0f}$")
    ax.set_xticks(t.seen, [f"{v}+" if v == CLIFF_CAP else str(v) for v in t.seen])
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "lognormal_cliff.pdf")
    fig.savefig(out / "lognormal_cliff.png", dpi=200)
    print(t.round(3).to_string(index=False))


R0_COLORS = {1.0: "#2a78d6", 0.75: "#7a5bd0", 0.5: "#eb6834", 0.25: "#2e9e6a"}


def recall_adjusted(out: Path):
    d = pd.read_csv(SUMMARY / "recall_adjusted.csv")
    d = d[d.estimator == "E2"]
    m = headline(pd.read_csv(SUMMARY / "main/summary.csv"))
    base = m[(m.design == "uniform") & (m.estimator == "E1")].groupby("N").under.mean()  # random + E1, same cells
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True)
    for j, N in enumerate(NS):
        ax = axes[j]
        for r0, col in R0_COLORS.items():
            g = d[(d.N == N) & (d.r0 == r0)].sort_values("recall_K")
            ax.plot(g.recall_K, g.under, color=col, lw=0.8, alpha=0.5, zorder=2)
            ax.scatter(g.recall_K, g.under, color=col, s=16, edgecolor="white", linewidth=0.5, zorder=3,
                       label=rf"$r_0={r0:g}$")
            ax.axvline(r0, color=col, lw=0.8, ls=":", zorder=1)
        ax.axhline(base.loc[N], color=MUTED, lw=1, ls="--", zorder=1)
        ax.text(0.02, base.loc[N] + 0.02, "random + E1", color=MUTED, fontsize=7, transform=ax.get_yaxis_transform())
        n_lab = f"{int(N):,}".replace(",", "{,}")
        ax.set_title(rf"forecast at $N/r_0$, scored against $Q(N)$; $N={n_lab}$", fontsize=8, loc="left")
        ax.set_xlabel("proxy rare-mode recall@500")
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"P(forecast $<Q(N)$)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left", handletextpad=0.2, bbox_to_anchor=(0, 0.08))
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(out / "recall_adjusted.pdf")
    fig.savefig(out / "recall_adjusted.png", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("figures/report"))
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    main_table(out)
    robustness(out)
    lognormal_cliff(out)
    recall_adjusted(out)
