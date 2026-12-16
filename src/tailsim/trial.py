"""One paired trial: one pool, shared random numbers, every design x estimator x N."""
from __future__ import annotations

import numpy as np

from .config import Cell
from .designs import draw
from .estimators import (e1_unweighted, e2_guarded, e2_raw, e3_weighted_quantile, extrap_ratio,
                         kish_ess, weighted_sample)
from .pool import make_pool, pool_quantile
from .proxy import auroc, recall_at_k, spearman


def trial_rngs(root_seed: int, cell_id: int, trial: int):
    ss_pool, ss_draw = np.random.SeedSequence([int(root_seed), int(cell_id), int(trial)]).spawn(2)
    return np.random.default_rng(ss_pool), np.random.default_rng(ss_draw)


def paired_trial(cell: Cell, trial: int, root_seed: int):
    """(pool, u) for one trial. u is shared by all designs (common random numbers). Every runner that
    claims to use "the same seeds and pools as the main run" goes through here."""
    rng_pool, rng_draw = trial_rngs(root_seed, cell.cell_id, trial)
    pool = make_pool(rng_pool, cell.mix, cell.proxy, cell.n)
    return pool, rng_draw.random(cell.m)


def run_trial(cell: Cell, trial: int, root_seed: int) -> list[dict]:
    pool, u = paired_trial(cell, trial, root_seed)

    QU = {N: pool_quantile(pool.y_desc, N) for N in cell.Ns}
    # recall/AUROC are undefined (nan) when the pool has no rare task; such trials are kept
    shared = dict(cell_id=cell.cell_id, trial=trial, n_rare_pool=pool.n_rare,
                  recall_K=recall_at_k(pool.rank_z, pool.rare, cell.recall_K),
                  auroc=auroc(pool.rank_z, pool.rare), spearman=spearman(pool.y, pool.rank_z))
    blank = dict(resolved=True, guard=False, degenerate=False)
    rows = []
    for N in cell.Ns:  # full-pool empirical benchmark (all n gold labels); not a lower bound
        rows.append(dict(shared, **blank, design="fullpool", family="fullpool", alpha=np.nan, K=0,
                         estimator="pool_empirical", N=N, Q=cell.Q[N], QU=QU[N], Qhat=QU[N],
                         n_rare_draws=0, n_rare_unique=pool.n_rare, uniq=cell.n, ess=float(cell.n),
                         max_w=1.0, n_above_Q=int((pool.y > cell.Q[N]).sum()), secant_ratio=np.nan,
                         extrap_ratio=np.nan))

    for d in cell.designs:
        dr = draw(pool, d, u)
        w = dr.w
        y_draws = pool.y[dr.idx]
        ws = weighted_sample(dr.idx, pool.y, w)
        e1 = e1_unweighted(y_draws, cell.m, cell.k, cell.Ns)
        e2r, info = e2_raw(y_draws, w, cell.m, cell.k, cell.Ns)
        e3 = e3_weighted_quantile(ws, cell.Ns)
        rare_idx = dr.idx[pool.rare[dr.idx]]
        dshared = dict(shared, design=d.name, family=d.family, alpha=d.effective_alpha, K=d.K,
                       n_rare_draws=len(rare_idx), n_rare_unique=len(np.unique(rare_idx)),
                       uniq=len(ws.y), ess=kish_ess(w), max_w=float(w.max()),
                       secant_ratio=info["secant_ratio"])
        for N in cell.Ns:
            q2, unstable = e2_guarded(e2r, info, e3, N, cell.min_secant_ratio, cell.max_extrap_ratio)
            base = dict(dshared, N=N, Q=cell.Q[N], QU=QU[N], n_above_Q=int((y_draws > cell.Q[N]).sum()),
                        extrap_ratio=extrap_ratio(info, N))
            rows.append(dict(base, **{**blank, "degenerate": e1[N][1]}, estimator="E1", Qhat=e1[N][0]))
            rows.append(dict(base, **{**blank, "guard": unstable}, estimator="E2",
                             Qhat=q2))
            rows.append(dict(base, **{**blank, "guard": unstable}, estimator="E2raw", Qhat=e2r[N]))
            rows.append(dict(base, **{**blank, "resolved": e3[N][1]}, estimator="E3", Qhat=e3[N][0]))
    return rows
