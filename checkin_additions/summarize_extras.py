"""Summarise extras parquet: RMSE (bootstrap 95% CI), under rate, discovery, ESS, distinct labels."""
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
for path in sys.argv[1:]:
    df = pd.read_parquet(path)
    print(f"\n## {path}  trials={df.trial.nunique()}")
    print("| method | est | N | RMSE [95% CI] | under | mean shortfall | discovery | ESS | distinct |\n|---|---|---|---|---|---|---|---|---|")
    for (meth, est, N), g in df.groupby(["method", "estimator", "N"], sort=False):
        e = g.err.to_numpy()
        I = rng.integers(0, len(e), size=(1000, len(e)))
        lo, hi = np.quantile(np.sqrt((e[I] ** 2).mean(1)), [0.025, 0.975])
        print(f"| {meth} | {est} | {int(N)} | {np.sqrt((e**2).mean()):.2f} [{lo:.2f}, {hi:.2f}] | {(e<0).mean():.2f} "
              f"| {np.maximum(-e,0).mean():.2f} | {(g.n_rare_draws>0).mean():.3f} | {g.ess.mean():.0f} | {g.distinct.mean():.0f} |")
