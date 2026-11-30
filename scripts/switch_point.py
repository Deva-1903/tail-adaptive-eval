"""Switch-point map: where proxy-guided testing starts beating uniform + E1, as a function of proxy recall.

Per setting, from comparisons.csv (one-sided paired bootstrap, unadjusted, level 0.05):
  win_rmse  RMSE lower than uniform + E1 (p_rmse < 0.05)
  win       full per-setting H1 test: RMSE lower, too-low rate within delta_under, shortfall lower
For each (mixture, eps, N) and each criterion, the switch point is the lowest sampled recall@K from which
every setting with higher recall also wins (NaN if the highest-recall setting loses). `last_loss_*` is the
highest losing recall, so the true switch lies in (last_loss, switch].

Usage: python scripts/switch_point.py results/summary/main --design topk_a0.2 --estimator E2 --out figures/main
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEY = ["mixture", "eps", "sigma_z", "detect", "N"]
COLORS = {10000.0: "#2a78d6", 50000.0: "#eb6834"}


def table(summary_dir: Path, design: str, est: str) -> pd.DataFrame:
    s = pd.read_csv(summary_dir / "summary.csv")
    c = pd.read_csv(summary_dir / "comparisons.csv")
    base = s[(s.design == "uniform") & (s.estimator == "E1")].set_index(KEY)
    w = s[(s.design == design) & (s.estimator == est)].set_index(KEY)
    cc = c[(c.design == design) & (c.estimator == est)].set_index(KEY)
    d = w[["recall_K"]].copy()
    d["ratio"] = w.rmse / base.rmse
    d["d_under"] = w.under - base.under
    d["win_rmse"] = cc.p_rmse < 0.05
    d["win"] = cc.h1_pass_unadjusted.astype(bool)
    return d.reset_index()


def switch(g: pd.DataFrame, col: str) -> tuple[float, float]:
    lost = g[~g[col]]
    if not len(lost):
        return np.nan, g.recall_K.min()
    above = g[g.recall_K > lost.recall_K.max()]
    return lost.recall_K.max(), above.recall_K.min() if len(above) else np.nan


def switch_points(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mix, eps, N), g in d.groupby(["mixture", "eps", "N"]):
        r = dict(mixture=mix, eps=eps, N=N)
        for col, tag in (("win_rmse", "rmse"), ("win", "h1")):
            r[f"last_loss_{tag}"], r[f"switch_{tag}"] = switch(g, col)
            r[f"n_win_{tag}"] = int(g[col].sum())
        r["n"] = len(g)
        rows.append(r)
    return pd.DataFrame(rows)


def plot(d: pd.DataFrame, sp: pd.DataFrame, out: Path, title: str):
    mixes, epss = sorted(d.mixture.unique(), reverse=True), sorted(d.eps.unique())
    # one RMSE row and one too-low row per mixture
    panels = [(mix, m) for mix in mixes for m in ("ratio", "d_under")]
    fig, axes = plt.subplots(len(panels), len(epss), figsize=(2.6 * len(epss), 1.9 * len(panels)),
                             sharex=True, squeeze=False)
    for i, (mix, metric) in enumerate(panels):
        wcol, scol = ("win_rmse", "switch_rmse") if metric == "ratio" else ("win", "switch_h1")
        for j, eps in enumerate(epss):
            ax = axes[i, j]
            for N, col in COLORS.items():
                g = d[(d.mixture == mix) & (d.eps == eps) & (d.N == N)]
                ax.scatter(g.recall_K, g[metric], s=26, zorder=3, label=f"N={int(N):,}",
                           facecolor=np.where(g[wcol], col, "white"), edgecolor=col, linewidth=1.1)
                x = sp[(sp.mixture == mix) & (sp.eps == eps) & (sp.N == N)][scol]
                if len(x) and np.isfinite(x.iloc[0]):
                    ax.axvline(x.iloc[0], color=col, lw=1, ls="--", zorder=2)
            if metric == "ratio":
                ax.axhline(1.0, color="#6b6a65", lw=1, zorder=1)
                ax.set_yscale("log")
                ax.set_title(f"{mix}, eps={eps:g}", fontsize=9)
            else:
                ax.axhline(0.0, color="#6b6a65", lw=1, zorder=1)
            ax.grid(color="#e4e3df", lw=0.6, zorder=0)
            if j == 0:
                ax.set_ylabel("RMSE / RMSE(unif)" if metric == "ratio" else "Δ P(too low)", fontsize=8)
        axes[-1, 0].set_xlabel("proxy rare-mode recall@500")
    for ax in axes[-1]:
        ax.set_xlabel("proxy rare-mode recall@500")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle(f"{title}\nRMSE rows: filled = RMSE lower (p<0.05). Δ rows: filled = full H1 test passes. "
                 "Dashed = switch point.", fontsize=8)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"switch_point.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary_dir")
    ap.add_argument("--design", default="topk_a0.2")
    ap.add_argument("--estimator", default="E2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = table(Path(a.summary_dir), a.design, a.estimator)
    sp = switch_points(d)
    sp.to_csv(Path(a.summary_dir) / "switch_point.csv", index=False)
    plot(d, sp, Path(a.out), f"{a.design} + {a.estimator} vs uniform + E1")
    print(sp.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
