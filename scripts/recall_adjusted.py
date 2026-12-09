"""Recall-adjusted target: forecast at N / r0 when the evaluator can vouch that proxy recall is at least r0.

Missing-mass argument (report, Section 4): with a top-K design, unless a uniform-part draw lands on a tail task
outside the proxy's top K (probability at most alpha m (1 - r) / N), the weighted survival estimate is close to
r S(s), where r is the share of the tail above s that sits in the top K. E3 then estimates Q(rN), not Q(N).
If r >= r0, forecasting at N' = N / r0 targets Q(rN/r0) >= Q(N), so the forecast should no longer be too low.

For the separated-tail, eps = 2e-4 cells of main.yaml (12 proxy settings, same seeds and pools as the main run),
top-K alpha = 0.2 with E2 and E3 at N' = N / r0, scored against the true Q(N).

Usage: python scripts/recall_adjusted.py --trials 2000 --out results/summary/recall_adjusted.csv
"""
import argparse
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.config import expand_cells, load_config  # noqa: E402
from tailsim.designs import draw  # noqa: E402
from tailsim.estimators import e2_raw, e2_unstable, e3_weighted_quantile, weighted_sample  # noqa: E402
from tailsim.pool import make_pool  # noqa: E402
from tailsim.proxy import recall_at_k  # noqa: E402
from tailsim.trial import trial_rngs  # noqa: E402

CONFIG = "experiments/configs/main.yaml"
CELLS = range(12, 24)  # sep, eps = 2e-4: sigma_z in {1, 3, 5, 7} x detect in {1, 0.5, 0}
R0 = (1.0, 0.75, 0.5, 0.25)
NS = (10000.0, 50000.0)


def run_trial(t, cell, root):
    rng_pool, rng_draw = trial_rngs(root, cell.cell_id, t)
    pool = make_pool(rng_pool, cell.mix, cell.proxy, cell.n)
    u = rng_draw.random(cell.m)
    d = next(x for x in cell.designs if x.name == "topk_a0.2")
    dr = draw(pool, d, u)
    y = pool.y[dr.idx]
    targets = sorted({N / r0 for N in NS for r0 in R0})
    e2r, info = e2_raw(y, dr.w, cell.m, cell.k, targets)
    e3 = e3_weighted_quantile(weighted_sample(dr.idx, pool.y, dr.w), targets)
    rec = recall_at_k(pool.rank_z, pool.rare, cell.recall_K)
    rows = []
    for N in NS:
        for r0 in R0:
            Np = N / r0
            guard = e2_unstable(info, cell.min_secant_ratio, Np, cell.max_extrap_ratio)
            for est, q in (("E2", e3[Np][0] if guard else e2r[Np]), ("E3", e3[Np][0])):
                rows.append(dict(cell_id=cell.cell_id, sigma_z=cell.proxy.sigma, detect=cell.proxy.detect,
                                 trial=t, recall_K=rec, N=N, r0=r0, estimator=est, err=q - cell.Q[N]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("results/summary/recall_adjusted.csv"))
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    cfg = load_config(CONFIG)
    cells = expand_cells(cfg)
    rows = []
    with Pool(a.procs) as p:
        for c in CELLS:
            for r in p.imap(partial(run_trial, cell=cells[c], root=int(cfg["root_seed"])), range(a.trials), 20):
                rows += r
    d = pd.DataFrame(rows)
    s = (d.groupby(["cell_id", "sigma_z", "detect", "N", "r0", "estimator"])
         .agg(recall_K=("recall_K", "mean"), rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
              under=("err", lambda e: float((e < 0).mean())), mean_err=("err", "mean"), trials=("err", "size"))
         .reset_index())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(a.out, index=False)
    print(s[s.estimator == "E2"].pivot_table(index=["detect", "sigma_z", "recall_K"], columns=["N", "r0"],
                                              values="under").round(2).to_string())


if __name__ == "__main__":
    main()
