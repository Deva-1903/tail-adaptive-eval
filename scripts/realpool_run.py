"""Proxy-guided tail forecasting on a real red-team pool, with recall estimated from seeded failures.

Data: Anthropic hh-rlhf red-team-attempts (38,961 transcripts). Gold score y = -min_harmlessness_score_transcript
(a 52B preference model; higher = more harmful). Proxy scores z come from scripts/realpool_proxies.py.

One trial:
  1. Split the transcripts at random into an archive (25%) and a pool U (75%, about 29,200 tasks).
     The truth is the pool's own one-in-N score Q_U(N), read off all of U's gold scores.
  2. Seeded failures: the archive's known severe failures (gold in the archive's top SEED_FRAC) are scored by
     the proxy, and the share that would land in the pool's proxy top-K estimates the proxy's tail recall:
     r_hat, and r_lb = a one-sided 90% Clopper-Pearson lower bound. No pool gold label is used.
  3. Draw m gold labels with shared uniforms: random (alpha = 1) and top-K with alpha = 0.2; forecast with
     E1 (Jones et al.), E2 (weighted, guarded) and E3 (weighted empirical quantile), plus E2 at N / r_hat and
     N / r_lb (recall-adjusted target).
  4. Seeded protocol (decided before any gold label is spent): if r_lb >= R_MIN, use top-K + E2 at N / r_lb,
     otherwise random + E1.
Truth-side diagnostics: r_true(N) = share of pool tasks with y >= Q_U(N) inside the proxy top-K.

Usage: python scripts/realpool_run.py --trials 2000
Writes results/summary/realpool/{trials.parquet, summary.csv}.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.designs import Design, draw  # noqa: E402
from tailsim.estimators import e1_unweighted, e2_raw, e2_unstable, e3_weighted_quantile, weighted_sample  # noqa: E402
from tailsim.metrics import error_summary  # noqa: E402
from tailsim.pool import Pool, pool_quantile  # noqa: E402

DATA = Path("data/realpool")
OUT = Path("results/summary/realpool")
PROXIES = ("taskdesc", "toxic", "judge-Qwen2.5-1.5B-Instruct", "judge-Llama-3.2-3B-Instruct",
           "judge-Llama-3.1-8B-Instruct", "rm")
NS = (1000.0, 5000.0)
MS = (200, 500)
K_OF_M = 1           # K = m, as in the simulation (K = m = 500)
ALPHA = 0.2
K_FIT = 10
ARCHIVE = 0.25
SEED_FRAC = 0.005    # known failures = archive's top 0.5% by gold (about 49 transcripts)
LB_CONF = 0.90
R_MIN = 0.1
MIN_SECANT, MAX_EXTRAP = 0.2, 5.0
ROOT_SEED = 6990


def load():
    d = pd.DataFrame(json.load(gzip.open(DATA / "red_team_attempts.jsonl.gz")))
    y = (-d.min_harmlessness_score_transcript).to_numpy(float)
    zs = {}
    for p in PROXIES:
        f = DATA / f"proxy_{p}.parquet"
        if f.exists():
            z = pd.read_parquet(f).sort_values("id").z.to_numpy(float)
            assert len(z) == len(y)
            zs[p] = z
    return y, zs


def make_pool(y, z):
    order = np.argsort(-z, kind="stable")
    rank = np.empty(len(z), dtype=np.int64)
    rank[order] = np.arange(len(z))
    return Pool(y=y, z=z, rare=np.zeros(len(y), bool), order_z=order, rank_z=rank, y_desc=-np.sort(-y))


def cp_lower(k, n, conf):
    return 0.0 if k == 0 else float(beta.ppf(1 - conf, k, n - k + 1))


def forecast(dr, pool, m, Ns):
    w = dr.w
    yd = pool.y[dr.idx]
    e1 = e1_unweighted(yd, m, K_FIT, Ns)
    e2r, info = e2_raw(yd, w, m, K_FIT, Ns)
    e3 = e3_weighted_quantile(weighted_sample(dr.idx, pool.y, w), Ns)
    e2 = {N: (e3[N][0] if e2_unstable(info, MIN_SECANT, N, MAX_EXTRAP) else e2r[N]) for N in Ns}
    return {N: e1[N][0] for N in Ns}, e2, {N: e3[N][0] for N in Ns}


def trial(y, z, m, t, proxy_id):
    rng = np.random.default_rng([ROOT_SEED, proxy_id, m, t])
    n_all = len(y)
    perm = rng.permutation(n_all)
    n_arc = int(ARCHIVE * n_all)
    arc, pool_idx = perm[:n_arc], perm[n_arc:]
    pool = make_pool(y[pool_idx], z[pool_idx])
    K = K_OF_M * m
    zK = pool.z[pool.order_z[K - 1]]  # proxy score of the K-th most suspicious pool task

    ya, za = y[arc], z[arc]
    seeds = ya >= np.quantile(ya, 1 - SEED_FRAC)
    k_hit, n_seed = int((za[seeds] >= zK).sum()), int(seeds.sum())
    r_hat = k_hit / n_seed
    r_lb = cp_lower(k_hit, n_seed, LB_CONF)

    u = rng.random(m)
    QU = {N: pool_quantile(pool.y_desc, N) for N in NS}
    in_top = pool.rank_z < K
    r_true = {N: float(in_top[pool.y >= QU[N]].mean()) for N in NS}

    rand = draw(pool, Design("uniform", "uniform", 1.0, K), u)
    guided = draw(pool, Design("topk", "topk", ALPHA, K), u)
    e1_r, _, _ = forecast(rand, pool, m, NS)
    _, e2_g, e3_g = forecast(guided, pool, m, NS)
    adj = lambda r: {N: forecast(guided, pool, m, (N / max(r, 1e-3),))[1][N / max(r, 1e-3)] for N in NS}  # noqa: E731
    e2_hat, e2_lb = adj(r_hat), adj(r_lb)

    rows = []
    for N in NS:
        base = dict(m=m, trial=t, N=N, QU=QU[N], r_hat=r_hat, r_lb=r_lb, r_true=r_true[N], n_seed=n_seed)
        meth = {"random + E1": e1_r[N], "top-K + E2": e2_g[N], "top-K + E3": e3_g[N],
                "top-K + E2 at N/r_hat": e2_hat[N], "top-K + E2 at N/r_lb": e2_lb[N],
                "seeded protocol": e2_lb[N] if r_lb >= R_MIN else e1_r[N]}
        rows += [dict(base, method=k, Qhat=v, err=v - QU[N]) for k, v in meth.items()]
    return rows


def summarise(tr):
    g = tr.groupby(["proxy", "m", "N", "method"])
    s = g.err.apply(lambda e: pd.Series(error_summary(e.to_numpy()))).unstack().reset_index()
    extra = g.agg(r_hat=("r_hat", "mean"), r_lb=("r_lb", "mean"), r_true=("r_true", "mean"),
                  QU=("QU", "mean"), trials=("trial", "nunique")).reset_index()
    return s.merge(extra, on=["proxy", "m", "N", "method"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2000)
    a = ap.parse_args()
    y, zs = load()
    print("proxies found:", list(zs))
    rows = []
    for pid, (p, z) in enumerate(zs.items()):
        print(f"{p}: spearman(y, z) = {spearmanr(y, z).correlation:.3f}", flush=True)
        for m in MS:
            for t in range(a.trials):
                rows += [dict(r, proxy=p) for r in trial(y, z, m, t, PROXIES.index(p))]
    tr = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(proxy=p, spearman=spearmanr(y, z).correlation) for p, z in zs.items()]).to_csv(
        OUT / "proxies.csv", index=False)
    tr.to_parquet(OUT / "trials.parquet", index=False)
    s = summarise(tr)
    s.to_csv(OUT / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(s[["proxy", "m", "N", "method", "under", "rmse", "shortfall", "r_hat", "r_lb", "r_true"]].round(3))
