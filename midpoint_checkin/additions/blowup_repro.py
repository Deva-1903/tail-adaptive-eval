"""Reproduce the blind-proxy E2 blow-up locally: cell 21 (sep, eps 2e-4, sigma 3, detect 0), 300 trials,
top-K alpha=0.2. Calls tailsim.trial.run_trial directly (no Slurm).

Usage: python midpoint_checkin/additions/blowup_repro.py > midpoint_checkin/additions/blowup_repro.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tailsim.config import expand_cells, load_config  # noqa: E402
from tailsim.trial import run_trial  # noqa: E402

TRIALS = 300
cfg = load_config("experiments/configs/main.yaml")
cell = expand_cells(cfg)[21]
assert (cell.mix.label, cell.mix.eps, cell.proxy.sigma, cell.proxy.detect) == ("sep", 2e-4, 3.0, 0.0)
rows = []
for t in range(TRIALS):
    rows += run_trial(cell, t, int(cfg["root_seed"]))
d = pd.DataFrame(rows)
d = d[(d.design == "topk_a0.2") & d.estimator.isin(["E2raw", "E2"])]
d["err"] = d.Qhat - d.Q
assert np.isfinite(d.Qhat).all()

print(f"cell 21 (sep, eps 2e-4, sigma 3, detect 0), top-K alpha 0.2, {TRIALS} trials, root_seed {cfg['root_seed']}")
for N in (1e4, 5e4):
    raw = d[(d.estimator == "E2raw") & (d.N == N)]
    g = d[(d.estimator == "E2") & (d.N == N)]
    top = raw.loc[raw.Qhat.idxmax()]
    print(f"\nN = {int(N)}  truth Q = {raw.Q.iloc[0]:.3f}")
    print(f"  unguarded E2raw: max forecast {raw.Qhat.max():.1f} (trial {int(top.trial)}, extrap_ratio {top.extrap_ratio:.0f}, max_w {top.max_w:.1f}, ESS {top.ess:.0f}); "
          f"trials with forecast > 2x truth: {(raw.Qhat > 2 * raw.Q).sum()} of {len(raw)}; RMSE {np.sqrt((raw.err ** 2).mean()):.1f}")
    print(f"  guarded E2:      max forecast {g.Qhat.max():.2f}; guard fired in {g.guard.mean():.3f} of trials; "
          f"fraction below truth {(g.Qhat < g.Q).mean():.3f} ({int((g.Qhat < g.Q).sum())} of {len(g)}); RMSE {np.sqrt((g.err ** 2).mean()):.2f}")
both = d[d.estimator == "E2"].pivot(index="trial", columns="N", values="err")
print(f"\nguarded E2 below truth at BOTH N in the same trial: {((both < 0).all(axis=1)).mean():.3f}")
