"""Find proxy noise levels sigma_z giving target rare-mode recall@K (plan R13).

Usage: python scripts/calibrate_proxy.py [--rare-mu 16] [--eps 2e-4] [--K 500]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.distributions import MixtureSpec  # noqa: E402
from tailsim.pool import make_pool  # noqa: E402
from tailsim.proxy import ProxySpec, auroc, recall_at_k  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rare-mu", type=float, default=16.0)
    ap.add_argument("--eps", type=float, default=2e-4)
    ap.add_argument("--K", type=int, default=500)
    ap.add_argument("--pools", type=int, default=30)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15])
    a = ap.parse_args()
    mix = MixtureSpec(eps=a.eps, rare_mu=a.rare_mu)
    print(f"rare_mu={a.rare_mu} eps={a.eps} K={a.K}")
    for s in a.sigmas:
        rec, auc = [], []
        for p in range(a.pools):
            pool = make_pool(np.random.default_rng([7, p]), mix, ProxySpec(sigma=s), 100_000)
            rec.append(recall_at_k(pool.rank_z, pool.rare, a.K))
            auc.append(auroc(pool.rank_z, pool.rare))
        print(f"sigma_z={s:5.1f}  recall@{a.K}={np.nanmean(rec):.3f}  auroc={np.nanmean(auc):.4f}")


if __name__ == "__main__":
    main()
