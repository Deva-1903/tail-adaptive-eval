"""Tables + figures for the ablation config (budget m, fit points k, proxy budget K, adaptive design).

Usage: python scripts/ablation_report.py results/summary/ablate --out figures/ablate
Writes ablation_tables.md and figures into --out.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REF = dict(design="uniform", estimator="E1")
MAIN_DESIGN = "topk_K500_a0.2"
STYLE = {("uniform", "E1"): dict(color="k", ls="--", marker="o", label="uniform + E1 (baseline)"),
         (MAIN_DESIGN, "E2"): dict(color="#1f4e91", marker="s", label="top-K(500), alpha=0.2 + E2"),
         (MAIN_DESIGN, "E3"): dict(color="#1c733a", marker="^", label="top-K(500), alpha=0.2 + E3")}


def md_table(df: pd.DataFrame) -> str:
    """Minimal markdown table (avoids the optional `tabulate` dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def cell(v):
    return f"{v.rmse:.2f} ({v.under:.2f})"


def tables(s: pd.DataFrame) -> str:
    out = ["# Ablation tables", "",
           "Entries: RMSE vs Q(N), with P(forecast < Q(N)) in parentheses. Separated mixture, eps=2e-4.", ""]
    inf = s[(s.sigma_z == 3) & (s.detect == 1)]
    for N in sorted(s.N.unique()):
        t = inf[(inf.N == N)]
        rows = []
        for (m, k), g in t.groupby(["m", "k"]):
            r = {"m": m, "k": k}
            for (d, e), st in STYLE.items():
                v = g[(g.design == d) & (g.estimator == e)]
                r[st["label"]] = cell(v.iloc[0]) if len(v) else ""
            rows.append(r)
        out += [f"## Budget m and fit points k (informative proxy, sigma_z=3, detect=1), N={int(N):,}", "",
                md_table(pd.DataFrame(rows)), ""]
    base = s[(s.m == 500) & (s.k == 10)]
    designs = [d for d in sorted(base.design.unique()) if d not in ("uniform", "fullpool")]
    for N in sorted(s.N.unique()):
        rows = []
        for (sig, det), g in base[base.N == N].groupby(["sigma_z", "detect"]):
            ref = g[(g.design == "uniform") & (g.estimator == "E1")]
            for est in ("E2", "E3"):
                r = {"sigma_z": sig, "detect": det, "estimator": est,
                     "uniform+E1": cell(ref.iloc[0]) if len(ref) else ""}
                for d in designs:
                    v = g[(g.design == d) & (g.estimator == est)]
                    r[d] = cell(v.iloc[0]) if len(v) else ""
                rows.append(r)
        out += [f"## Proxy budget K and adaptive design (m=500, k=10), N={int(N):,}", "",
                md_table(pd.DataFrame(rows)), ""]
    return "\n".join(out)


def fig_budget(s: pd.DataFrame, out: Path):
    inf = s[(s.sigma_z == 3) & (s.detect == 1)]
    Ns, ks = sorted(inf.N.unique()), sorted(inf.k.unique())
    fig, axes = plt.subplots(len(Ns), len(ks), figsize=(3.6 * len(ks), 3.2 * len(Ns)), sharey=True, squeeze=False)
    for i, N in enumerate(Ns):
        for j, k in enumerate(ks):
            ax = axes[i, j]
            g = inf[(inf.N == N) & (inf.k == k)]
            for (d, e), st in STYLE.items():
                h = g[(g.design == d) & (g.estimator == e)].sort_values("m")
                ax.plot(h.m, h.rmse, **st)
            ax.set_yscale("log")
            ax.set_title(f"N={int(N):,}, k={k}", fontsize=9)
            ax.set_xlabel("gold budget m")
            ax.grid(alpha=0.3)
        axes[i, 0].set_ylabel("RMSE vs Q(N)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Ablation: budget m and fit points k (informative proxy, sigma_z=3)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"ablation_budget.{ext}", dpi=150)
    plt.close(fig)


def fig_designs(s: pd.DataFrame, out: Path):
    base = s[(s.m == 500) & (s.k == 10)]
    settings = sorted(base.groupby(["sigma_z", "detect"]).groups.keys(), key=lambda t: (-t[1], t[0]))
    Ns = sorted(base.N.unique())
    designs = [d for d in sorted(base.design.unique()) if d not in ("uniform", "fullpool")]
    fig, axes = plt.subplots(len(Ns), len(settings), figsize=(3.4 * len(settings), 3.4 * len(Ns)), squeeze=False)
    for i, N in enumerate(Ns):
        for j, (sig, det) in enumerate(settings):
            ax = axes[i, j]
            g = base[(base.N == N) & (base.sigma_z == sig) & (base.detect == det)]
            ref = g[(g.design == "uniform") & (g.estimator == "E1")].rmse
            xs = range(len(designs))
            for off, est, col in ((-0.2, "E2", "#1f4e91"), (0.2, "E3", "#1c733a")):
                vals = [g[(g.design == d) & (g.estimator == est)].rmse.mean() for d in designs]
                ax.bar([x + off for x in xs], vals, width=0.4, color=col, label=est)
            if len(ref):
                ax.axhline(ref.iloc[0], color="k", ls="--", lw=1, label="uniform+E1")
            ax.set_xticks(list(xs))
            ax.set_xticklabels([d.replace("_a0.", " a.").replace("_K", " K") for d in designs], rotation=60, fontsize=6)
            ax.set_title(f"N={int(N):,}, sigma_z={sig:g}, detect={det:g}", fontsize=8)
            ax.set_yscale("log")
            ax.grid(alpha=0.3, axis="y")
        axes[i, 0].set_ylabel("RMSE vs Q(N)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Ablation: proxy budget K and adaptive design (m=500, k=10)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"ablation_designs.{ext}", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = pd.read_csv(Path(a.summary_dir) / "summary.csv")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation_tables.md").write_text(tables(s))
    fig_budget(s, out)
    fig_designs(s, out)
    print(f"ablation report -> {out}")


if __name__ == "__main__":
    main()
