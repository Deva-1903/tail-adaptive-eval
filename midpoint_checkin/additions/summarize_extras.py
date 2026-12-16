"""Summarise extras parquet, including degenerate-fit rates when diagnostics are present."""
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
for path in sys.argv[1:]:
    df = pd.read_parquet(path)
    print(f"\n## {path}  trials={df.trial.nunique()}")
    has_degenerate = "degenerate" in df.columns
    header = "| method | est | N | RMSE [95% CI] | under | mean shortfall | discovery | ESS | distinct |"
    separator = "|---|---|---|---|---|---|---|---|---|"
    if has_degenerate:
        header += " degenerate_rate |"
        separator += "---|"
    print(header + "\n" + separator)
    for (meth, est, N), g in df.groupby(["method", "estimator", "N"], sort=False):
        e = g.err.to_numpy()
        I = rng.integers(0, len(e), size=(1000, len(e)))
        lo, hi = np.quantile(np.sqrt((e[I] ** 2).mean(1)), [0.025, 0.975])
        row = (f"| {meth} | {est} | {int(N)} | {np.sqrt((e**2).mean()):.2f} [{lo:.2f}, {hi:.2f}] | {(e<0).mean():.2f} "
               f"| {np.maximum(-e,0).mean():.2f} | {(g.n_rare_draws>0).mean():.3f} | {g.ess.mean():.0f} | {g.distinct.mean():.0f} |")
        if has_degenerate:
            row += f" {g.degenerate.mean():.3f} |"
        print(row)
