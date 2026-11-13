"""Items 4, 5, 6 of the check-in additions on one cell: paired trials (same pool, same u as the main runner).

Methods per trial
  uniform, topk_a0.0, topk_a0.2           existing designs
  softmax_a0.0, softmax_a0.2 (T=1)        score-proportional proxy-only baseline (item 4)
  uniform_matched                         uniform draws until it holds as many DISTINCT tasks as topk_a0.2 (item 5)
Estimators: E1, E2 (guarded, same rule as trial.py), E3, E3sn (self-normalised, item 6).

Usage: python checkin_additions/run_extras.py --cell 13 --trials 500 --out checkin_additions/extras_cell13.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.config import expand_cells, load_config  # noqa: E402
from tailsim.designs import Design, SoftmaxDesign, draw, draw_softmax, inverse_cdf_draw  # noqa: E402
from tailsim.estimators import (e1_unweighted, e2_raw, e2_unstable, e3_selfnorm, e3_weighted_quantile,  # noqa: E402
                                kish_ess, weighted_sample)
from tailsim.pool import make_pool  # noqa: E402
from tailsim.trial import trial_rngs  # noqa: E402

DESIGNS = [Design("uniform", "uniform", 1.0), Design("topk_a0.0", "topk", 0.0, 500),
           Design("topk_a0.2", "topk", 0.2, 500)]
SOFT = [SoftmaxDesign("softmax_a0.0", 0.0, 1.0), SoftmaxDesign("softmax_a0.2", 0.2, 1.0)]


def evaluate(cell, name, idx, w, y_pool, m, base, with_e2=True):
    """Evaluate unchanged estimators and retain their fallback/resolution diagnostics.

    ``resolved`` describes the empirical quantile read-off for E3/E3sn and for E2
    when its guard selects E3; it is not an accuracy guarantee for a line fit.
    """
    y = y_pool[idx]
    ws = weighted_sample(idx, y_pool, w)
    e1 = e1_unweighted(y, m, cell.k, cell.Ns)
    e3, e3s = e3_weighted_quantile(ws, cell.Ns), e3_selfnorm(ws, cell.Ns)
    e2r, info = e2_raw(y, w, m, cell.k, cell.Ns)
    rows = []
    for N in cell.Ns:
        guard = e2_unstable(info, cell.min_secant_ratio, N, cell.max_extrap_ratio)
        est = {"E1": e1[N][0], "E3": e3[N][0], "E3sn": e3s[N][0], "E2": e3[N][0] if guard else e2r[N]}
        diagnostics = {
            "E1": dict(degenerate=bool(e1[N][1]), guard=False, resolved=True),
            "E2": dict(degenerate=False, guard=guard, resolved=bool(e3[N][1]) if guard else True),
            "E3": dict(degenerate=False, guard=False, resolved=bool(e3[N][1])),
            "E3sn": dict(degenerate=False, guard=False, resolved=bool(e3s[N][1])),
        }
        for e, q in est.items():
            if e == "E2" and not with_e2:
                continue
            rows.append(dict(base, method=name, estimator=e, N=N, Qhat=q, Q=cell.Q[N], err=q - cell.Q[N],
                             **diagnostics[e], ess=kish_ess(w), distinct=len(ws.y),
                             n_rare_draws=int(base["_rare"][idx].sum())))
    for r in rows:
        r.pop("_rare")
    return rows


def run_trial(cell, t, root):
    rng_pool, rng_draw = trial_rngs(root, cell.cell_id, t)
    pool = make_pool(rng_pool, cell.mix, cell.proxy, cell.n)
    u = rng_draw.random(cell.m)
    base = dict(trial=t, _rare=pool.rare)
    rows = []
    guided = None
    for d in DESIGNS:
        dr = draw(pool, d, u)
        rows += evaluate(cell, d.name, dr.idx, dr.w, pool.y, cell.m, base)
        if d.name == "topk_a0.2":
            guided = dr
    for d in SOFT:
        dr = draw_softmax(pool, d, u)
        rows += evaluate(cell, d.name, dr.idx, dr.w, pool.y, cell.m, base)
    # matched-label uniform: continue uniform draws (u first, then extra uniforms) until d distinct tasks
    d_target = len(np.unique(guided.idx))
    extra = np.random.default_rng(np.random.SeedSequence([root, cell.cell_id, t, 7])).random(20 * cell.m)
    stream = inverse_cdf_draw(np.full(pool.n, 1.0 / pool.n), np.concatenate([u, extra]))
    _, first = np.unique(stream, return_index=True)
    cut = np.sort(first)[d_target - 1] + 1
    idx = stream[:cut]
    assert len(np.unique(idx)) == d_target
    rows += evaluate(cell, "uniform_matched", idx, np.ones(len(idx)), pool.y, len(idx), base, with_e2=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, required=True)
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config("experiments/configs/main.yaml")
    cell = expand_cells(cfg)[a.cell]
    rows = []
    for t in range(a.trials):
        rows += run_trial(cell, t, int(cfg["root_seed"]))
    df = pd.DataFrame(rows)
    assert np.isfinite(df["err"]).all()
    df.to_parquet(a.out, index=False)
    print(cell.describe(), len(df), "rows ->", a.out)


if __name__ == "__main__":
    main()
