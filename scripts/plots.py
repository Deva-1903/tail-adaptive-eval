"""Figures from results/summary/<name>/summary.csv (plan figures F2-F5).

Usage: python scripts/plots.py results/summary/main --out figures/main
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EST_STYLE = {"E1": dict(color="#b5531a", marker="o", label="E1 unweighted OLS"),
             "E2": dict(color="#1f4e91", marker="s", label="E2 weighted OLS"),
             "E3": dict(color="#1c733a", marker="^", label="E3 weighted quantile")}


def _sel(s, **kw):
    m = np.ones(len(s), bool)
    for k, v in kw.items():
        m &= np.isclose(s[k], v) if isinstance(v, float) else (s[k] == v)
    return s[m]


def alpha_panels(s, metric, ylabel, fname, out, mixture, eps, sigma, family, logy=False):
    Ns = sorted(s["N"].unique())
    fig, axes = plt.subplots(2, len(Ns), figsize=(4.2 * len(Ns), 6.4), sharex=True, squeeze=False)
    for r, (detect, title) in enumerate([(1.0, "informative proxy"), (0.0, "proxy-blind")]):
        for c, N in enumerate(Ns):
            ax = axes[r, c]
            cell = _sel(s, mixture=mixture, eps=eps, sigma_z=sigma, detect=detect, N=N)
            ref = _sel(cell, design="uniform", estimator="E1")
            for est, st in EST_STYLE.items():
                d = cell[(cell["family"] == family) & (cell["estimator"] == est)].sort_values("alpha")
                if len(d):
                    ax.plot(d["alpha"], d[metric], **st)
            if len(ref):
                ax.axhline(ref[metric].iloc[0], color="k", ls="--", lw=1, label="uniform (E1, alpha=1)")
            if metric == "under":
                ax.axhline(0.5, color="gray", ls=":", lw=1)
            ax.set_title(f"{title}, N={int(N):,}", fontsize=10)
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel(r"defensive share $\alpha$")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{mixture}, eps={eps:g}, sigma_z={sigma:g}, {family} proposal", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{fname}.{ext}", dpi=150)
    plt.close(fig)


def crossover(s, out, mixture, eps, family):
    Ns = sorted(s["N"].unique())
    fig, axes = plt.subplots(1, len(Ns), figsize=(4.6 * len(Ns), 3.8), squeeze=False)
    for c, N in enumerate(Ns):
        ax = axes[0, c]
        base = _sel(s, mixture=mixture, eps=eps, N=N)
        ref = _sel(base, design="uniform", estimator="E1")[["cell_id", "rmse"]].rename(columns={"rmse": "rmse_ref"})
        d = base[(base["family"] == family) & base["estimator"].isin(["E2", "E3"]) & (base["alpha"] > 0)]
        d = d.merge(ref, on="cell_id")
        for (est, alpha), g in d.groupby(["estimator", "alpha"]):
            g = g.sort_values("recall_K")
            ax.plot(g["recall_K"], g["rmse"] / g["rmse_ref"], marker=EST_STYLE[est]["marker"],
                    color=EST_STYLE[est]["color"], alpha=0.5 + 0.5 * (alpha == 0.2), ls="-" if alpha == 0.2 else "--",
                    label=f"{est}, alpha={alpha:g}")
        ax.axhline(1.0, color="k", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("rare-mode recall@500 of the proxy")
        ax.set_ylabel("RMSE / RMSE(uniform)")
        ax.set_title(f"N={int(N):,}  (below 1 = weighting helps)", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Crossover vs proxy quality: {mixture}, eps={eps:g}, {family}", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"crossover_{mixture}_eps{eps:g}_{family}.{ext}", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", default="topk")
    a = ap.parse_args()
    s = pd.read_csv(Path(a.summary_dir) / "summary.csv")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for mixture in s["mixture"].unique():
        for eps in sorted(s["eps"].unique()):
            sig = sorted(s["sigma_z"].unique())[0]
            if len(_sel(s, mixture=mixture, eps=eps, sigma_z=sig)) == 0:
                continue
            tag = f"{mixture}_eps{eps:g}_sig{sig:g}_{a.family}"
            alpha_panels(s, "rmse", "RMSE vs Q(N)", f"rmse_{tag}", out, mixture, eps, sig, a.family, logy=True)
            alpha_panels(s, "under", "P(forecast < Q(N))", f"under_{tag}", out, mixture, eps, sig, a.family)
            alpha_panels(s, "discovery", "P(>=1 rare draw)", f"discovery_{tag}", out, mixture, eps, sig, a.family)
            if s["sigma_z"].nunique() > 1 or s["detect"].nunique() > 2:
                crossover(s, out, mixture, eps, a.family)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
