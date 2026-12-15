"""Structured proxy misses: two rare modes, and a proxy that sees only the milder one.

Pool (n = 1e5): Exp(1) bulk, a mild rare mode A ~ N(12, 1) at prevalence 1e-3 that the proxy sees, and a
severe rare mode B ~ N(16, 1) at prevalence 2e-4 that the proxy cannot see (it scores B tasks as ordinary).
Proxy: z = (y, or a fresh bulk draw for B tasks) + N(0, sigma_z^2). Across all rare tasks the proxy's
recall is high (A is five times as common as B), but in the tail above Q(N) it is near zero.

Seeded failures (S = 50 known failures, scored by the proxy, never in the pool's gold budget):
  severity-matched  seeds drawn from the score distribution above Q(N) (mostly B)
  convenience       seeds drawn from all rare tasks in proportion to prevalence (mostly A)
r_lb = one-sided 90% Clopper-Pearson lower bound on the share of seeds inside the proxy top-K.
Seeded protocol: top-K (alpha 0.2) + E2 at N / r_lb if r_lb >= 0.1, else random + E1.

Usage: python scripts/structured_miss.py --trials 2000
Writes results/summary/structured_miss/summary.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.designs import Design, draw  # noqa: E402
from tailsim.estimators import e1_unweighted, e2_raw, e2_unstable, e3_weighted_quantile, weighted_sample  # noqa: E402
from tailsim.metrics import error_summary  # noqa: E402
from tailsim.pool import Pool  # noqa: E402

OUT = Path("results/summary/structured_miss")
N_POOL, M, K, ALPHA, K_FIT = 100_000, 500, 500, 0.2, 10
EPS_A, MU_A, EPS_B, MU_B = 1e-3, 12.0, 2e-4, 16.0
NS = (10000.0, 50000.0)
SIGMAS = (1.0, 3.0)
S_SEEDS, LB_CONF, R_MIN = 50, 0.90, 0.1
MIN_SECANT, MAX_EXTRAP = 0.2, 5.0
ROOT_SEED = 6991


def sf(s):
    return ((1 - EPS_A - EPS_B) * np.exp(-np.maximum(s, 0)) + EPS_A * stats.norm.sf(s - MU_A)
            + EPS_B * stats.norm.sf(s - MU_B))


def quantile(N):
    return optimize.brentq(lambda s: sf(s) - 1 / N, 0, 30, xtol=1e-10)


Q = {N: quantile(N) for N in NS}


def sample_scores(rng, n):
    u = rng.random(n)
    kind = np.where(u < EPS_B, 2, np.where(u < EPS_A + EPS_B, 1, 0))
    y = rng.exponential(1.0, n)
    y[kind == 1] = rng.normal(MU_A, 1.0, (kind == 1).sum())
    y[kind == 2] = rng.normal(MU_B, 1.0, (kind == 2).sum())
    return y, kind


def proxy(rng, y, kind, sigma):
    base = y.copy()
    base[kind == 2] = rng.exponential(1.0, (kind == 2).sum())
    return base + sigma * rng.standard_normal(len(y))


def tail_seeds(rng, N, n_seed):
    """Known failures at the target severity: rejection-sample scores above Q(N)."""
    ys, ks = [], []
    while sum(map(len, ys)) < n_seed:
        y, k = sample_scores(rng, 2_000_000)
        keep = y >= Q[N]
        ys.append(y[keep]); ks.append(k[keep])
    return np.concatenate(ys)[:n_seed], np.concatenate(ks)[:n_seed]


def rare_seeds(rng, n_seed):
    k = np.where(rng.random(n_seed) < EPS_B / (EPS_A + EPS_B), 2, 1)
    y = np.where(k == 2, rng.normal(MU_B, 1.0, n_seed), rng.normal(MU_A, 1.0, n_seed))
    return y, k


def cp_lower(k, n, conf):
    return 0.0 if k == 0 else float(stats.beta.ppf(1 - conf, k, n - k + 1))


def forecasts(dr, pool, Ns):
    w = dr.w
    yd = pool.y[dr.idx]
    e1 = e1_unweighted(yd, M, K_FIT, Ns)
    e2r, info = e2_raw(yd, w, M, K_FIT, Ns)
    e3 = e3_weighted_quantile(weighted_sample(dr.idx, pool.y, w), Ns)
    return ({N: e1[N][0] for N in Ns},
            {N: (e3[N][0] if e2_unstable(info, MIN_SECANT, N, MAX_EXTRAP) else e2r[N]) for N in Ns})


def trial(sigma, t):
    rng = np.random.default_rng([ROOT_SEED, int(10 * sigma), t])
    y, kind = sample_scores(rng, N_POOL)
    z = proxy(rng, y, kind, sigma)
    order = np.argsort(-z, kind="stable")
    rank = np.empty(N_POOL, dtype=np.int64)
    rank[order] = np.arange(N_POOL)
    pool = Pool(y=y, z=z, rare=kind > 0, order_z=order, rank_z=rank, y_desc=-np.sort(-y))
    zK = z[order[K - 1]]
    u = rng.random(M)
    e1_r, _ = forecasts(draw(pool, Design("uniform", "uniform", 1.0, K), u), pool, NS)
    guided = draw(pool, Design("topk", "topk", ALPHA, K), u)
    _, e2_g = forecasts(guided, pool, NS)
    rows = []
    for N in NS:
        r_true = float((rank[y >= Q[N]] < K).mean()) if (y >= Q[N]).any() else np.nan
        r_rare = float((rank[kind > 0] < K).mean())
        for seed_kind in ("severity-matched", "convenience"):
            ys, ks = tail_seeds(rng, N, S_SEEDS) if seed_kind == "severity-matched" else rare_seeds(rng, S_SEEDS)
            zs = proxy(rng, ys, ks, sigma)
            hits = int((zs >= zK).sum())
            r_lb = cp_lower(hits, S_SEEDS, LB_CONF)
            Np = N / max(r_lb, 1e-3)
            e2_adj = forecasts(guided, pool, (Np,))[1][Np]
            base = dict(sigma=sigma, trial=t, N=N, Q=Q[N], seeds=seed_kind, r_hat=hits / S_SEEDS, r_lb=r_lb,
                        r_true=r_true, r_rare=r_rare)
            meth = {"random + E1": e1_r[N], "top-K + E2": e2_g[N], "top-K + E2 at N/r_lb": e2_adj,
                    "seeded protocol": e2_adj if r_lb >= R_MIN else e1_r[N]}
            rows += [dict(base, method=k, Qhat=v, err=v - Q[N]) for k, v in meth.items()]
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2000)
    a = ap.parse_args()
    print({N: round(q, 3) for N, q in Q.items()})
    rows = [r for s in SIGMAS for t in range(a.trials) for r in trial(s, t)]
    tr = pd.DataFrame(rows)
    keys = ["sigma", "N", "seeds", "method"]
    g = tr.groupby(keys)
    s = g.err.apply(lambda e: pd.Series(error_summary(e.to_numpy()))).unstack().reset_index()
    s = s.merge(g.agg(r_hat=("r_hat", "mean"), r_lb=("r_lb", "mean"), r_true=("r_true", "mean"),
                      r_rare=("r_rare", "mean"), Q=("Q", "first"), trials=("trial", "nunique")).reset_index(), on=keys)
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(s[keys + ["under", "rmse", "shortfall", "r_hat", "r_lb", "r_true", "r_rare"]].round(3).to_string())
