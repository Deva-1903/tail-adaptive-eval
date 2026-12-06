"""Can an evaluator tell, from its own run, that the proxy is blind to the rare kind?

Only quantities visible without gold labels for the whole pool count as warnings: the weights (ESS, max weight,
distinct tasks), the E2 guard and its fit statistics, and the gaps between forecasters on the same sample.

  cell level  (results/summary/main/summary.csv): top-K alpha=0.2 + E2, every cell; blind = detection rate 0
  trial level (results/raw_sample, headline cells 13 / 21: sigma_z=3, proxy sees all / blind): AUROC of each
              per-trial signal for telling the two apart (0.5 = no information)

Writes results/summary/main/blind_check.csv (trial level). Usage: python scripts/blind_check.py
"""
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

SUMMARY = Path("results/summary/main/summary.csv")
RAW = Path("results/raw_sample")
INFORMATIVE, BLIND = 13, 21
CELL_SIGNALS = ["ess", "max_w", "uniq", "guard_rate"]


def auroc(a: pd.Series, b: pd.Series) -> float:
    u = mannwhitneyu(a, b).statistic / (len(a) * len(b))
    return max(u, 1 - u)  # direction-free: how well the signal separates, either way round


def cell_level():
    s = pd.read_csv(SUMMARY)
    s = s[(s.design == "topk_a0.2") & (s.estimator == "E2")].assign(blind=lambda x: x.detect == 0)
    print("Cell level, top-K a0.2 + E2 (range over cells):")
    print(s.groupby("blind")[CELL_SIGNALS].agg(["min", "max"]).round(3).to_string(), "\n")


def trial_level() -> pd.DataFrame:
    d = pd.concat(pd.read_parquet(RAW / f"cell{c:03d}_chunk00.parquet") for c in (INFORMATIVE, BLIND))
    t = d[d.design == "topk_a0.2"]
    rows = []
    for N, g in t.groupby("N"):
        q = g.pivot_table(index=["cell_id", "trial"], columns="estimator", values="Qhat")
        e2 = g[g.estimator == "E2"].set_index(["cell_id", "trial"])
        sig = pd.DataFrame({"E1 - E2": q.E1 - q.E2, "E2 - E3": q.E2 - q.E3, "secant_ratio": e2.secant_ratio,
                            "extrap_ratio": e2.extrap_ratio, "guard": e2.guard.astype(float),
                            "Qhat E2 (needs a known target)": q.E2})
        for name, v in sig.items():
            a, b = v.loc[INFORMATIVE].dropna(), v.loc[BLIND].dropna()
            rows.append(dict(N=N, signal=name, median_informative=a.median(), median_blind=b.median(),
                             auroc=auroc(a, b)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cell_level()
    r = trial_level()
    r.to_csv(SUMMARY.parent / "blind_check.csv", index=False)
    print("Trial level, headline cell, sees all vs blind:")
    print(r.round(3).to_string(index=False))
