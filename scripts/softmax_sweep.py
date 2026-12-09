"""Softmax-temperature sweep for the sharp proxy-only baseline (check-in open question 2).

Softmax design: g(i) proportional to exp(z_i / T), q = alpha/n + (1 - alpha) g. Small T puts the budget on a few
top-proxy tasks; large T approaches uniform. For each trial we reuse the main runner's pool and shared uniforms
(same seeds as main.yaml), so every row is paired with uniform + E1 and top-K + E2 on the same trial; those two
reference rows reproduce the main run's numbers exactly.

  softmax a=0   + E1   naive: proxy-chosen tasks, no weights (the check-in's T=1 baseline)
  softmax a=0.2 + E2   weighted, same estimator family as top-K

T is tuned against the known truth here, which a real evaluator cannot do, so the best T per cell is an
optimistic baseline. The table also reports the T that is best in the informative cell, applied unchanged to the
half-seeing and blind cells.

Usage: python scripts/softmax_sweep.py --cells 13 17 21 --trials 2000 --out results/summary/softmax_sweep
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
from tailsim.designs import SoftmaxDesign, draw, draw_softmax  # noqa: E402
from tailsim.estimators import (e1_unweighted, e2_raw, e2_unstable, e3_weighted_quantile,  # noqa: E402
                                weighted_sample)
from tailsim.pool import make_pool  # noqa: E402
from tailsim.trial import trial_rngs  # noqa: E402

CONFIG = "experiments/configs/main.yaml"
TEMPS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
ALPHAS = (0.0, 0.2)


def forecasts(cell, y_pool, idx, w):
    y = y_pool[idx]
    e1 = e1_unweighted(y, cell.m, cell.k, cell.Ns)
    e2r, info = e2_raw(y, w, cell.m, cell.k, cell.Ns)
    e3 = e3_weighted_quantile(weighted_sample(idx, y_pool, w), cell.Ns)
    out = {}
    for N in cell.Ns:
        guard = e2_unstable(info, cell.min_secant_ratio, N, cell.max_extrap_ratio)
        out[N] = {"E1": e1[N][0], "E2": e3[N][0] if guard else e2r[N], "E3": e3[N][0],
                  "E1_degenerate": e1[N][1], "E2_guard": guard}
    return out


def run_trial(t, cell, root):
    rng_pool, rng_draw = trial_rngs(root, cell.cell_id, t)
    pool = make_pool(rng_pool, cell.mix, cell.proxy, cell.n)
    u = rng_draw.random(cell.m)
    designs = {d.name: d for d in cell.designs}
    methods = []  # (method, design label, T, alpha, Draws)
    for name in ("uniform", "topk_a0.2"):
        methods.append((name, name, np.nan, designs[name].effective_alpha, draw(pool, designs[name], u)))
    for T in TEMPS:
        for a in ALPHAS:
            d = SoftmaxDesign(f"softmax_T{T:g}_a{a:g}", a, T)
            methods.append((d.name, "softmax", T, a, draw_softmax(pool, d, u)))
    rows = []
    for name, family, T, a, dr in methods:
        rare = pool.rare[dr.idx]
        f = forecasts(cell, pool.y, dr.idx, dr.w)
        for N in cell.Ns:
            for est in ("E1", "E2", "E3"):
                q = f[N][est]
                rows.append(dict(cell_id=cell.cell_id, detect=cell.proxy.detect, trial=t, method=name,
                                 family=family, T=T, alpha=a, estimator=est, N=N, Qhat=q, Q=cell.Q[N],
                                 err=q - cell.Q[N], degenerate=f[N]["E1_degenerate"] if est == "E1" else False,
                                 guard=f[N]["E2_guard"] if est == "E2" else False,
                                 uniq=len(np.unique(dr.idx)), found=bool(rare.any()),
                                 max_w=float(dr.w.max())))
    return rows


REF = ("topk_a0.2", "E2")  # paired reference for the RMSE-difference intervals
B = 2000


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    """Per-method RMSE and too-low rate, with a paired trial bootstrap (B resamples, shared across methods):
    95% interval for RMSE and for RMSE minus top-K + E2's RMSE on the same trials (positive = worse than top-K)."""
    rows = []
    for (cell, N), g in d.groupby(["cell_id", "N"]):
        trials = np.sort(g.trial.unique())
        boot = np.random.default_rng([cell, int(N)]).integers(0, len(trials), (B, len(trials)))
        e2 = g.pivot_table(index="trial", columns=["method", "estimator"], values="err").loc[trials]
        ref_sq = e2[REF].to_numpy() ** 2
        ref_b = np.sqrt(ref_sq[boot].mean(1))
        for (method, est), x in g.groupby(["method", "estimator"]):
            sq = e2[(method, est)].to_numpy() ** 2
            rb = np.sqrt(sq[boot].mean(1))
            r0 = x.iloc[0]
            rows.append(dict(cell_id=cell, detect=r0.detect, method=method, family=r0.family, T=r0["T"],
                             alpha=r0.alpha, estimator=est, N=N, rmse=float(np.sqrt(sq.mean())),
                             rmse_lo=float(np.quantile(rb, .025)), rmse_hi=float(np.quantile(rb, .975)),
                             d_rmse_vs_topk=float(np.sqrt(sq.mean()) - np.sqrt(ref_sq.mean())),
                             d_lo=float(np.quantile(rb - ref_b, .025)), d_hi=float(np.quantile(rb - ref_b, .975)),
                             under=float((x.err < 0).mean()), mean_err=float(x.err.mean()),
                             degenerate=float(x.degenerate.mean()), guard=float(x.guard.mean()),
                             uniq=float(x.uniq.mean()), found=float(x.found.mean()),
                             max_w=float(x.max_w.median()), trials=len(x)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, nargs="+", default=[13, 17, 21])
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("results/summary/softmax_sweep"))
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    cfg = load_config(CONFIG)
    cells = expand_cells(cfg)
    rows = []
    with Pool(a.procs) as p:
        for c in a.cells:
            for r in p.imap(partial(run_trial, cell=cells[c], root=int(cfg["root_seed"])), range(a.trials), 20):
                rows += r
            print("cell", c, "done", flush=True)
    d = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    s = summarise(d)
    s.to_csv(a.out / "summary.csv", index=False)
    print(s[(s.estimator == "E1") & (s.alpha == 0) | (s.estimator == "E2") & (s.alpha > 0)]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
