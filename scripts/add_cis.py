"""Confidence intervals for per-trial results.

For every cell x design x estimator x N: bootstrap 95% CI on RMSE (resampling trials), Wilson 95% CI on the
under-prediction rate and on the discovery rate (any rare task drawn).

Usage: python scripts/add_cis.py results/raw_sample --out-dir results/raw_sample_summary [--B 2000]
Writes summary_ci.csv in --out-dir.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.metrics import wilson  # noqa: E402

KEYS = ["config", "cell_id", "mixture", "eps", "sigma_z", "detect", "m", "k", "design", "estimator", "N"]


def rmse_ci(err: np.ndarray, B: int, rng) -> tuple:
    I = rng.integers(0, len(err), size=(B, len(err)))
    r = np.sqrt((err[I] ** 2).mean(1))
    return float(np.sqrt((err ** 2).mean())), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = sorted(Path(a.raw_dir).glob("*.parquet"))
    if not files:
        sys.exit(f"no parquet files in {a.raw_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    for key, g in df.groupby(KEYS, dropna=False, sort=True):
        err = g["err"].to_numpy(float)
        assert np.isfinite(err).all(), f"non-finite error in {key}"
        n = len(err)
        rmse, r_lo, r_hi = rmse_ci(err, a.B, rng)
        k_under, k_disc = int((err < 0).sum()), int((g["n_rare_draws"] > 0).sum())
        u_lo, u_hi = wilson(k_under, n)
        d_lo, d_hi = wilson(k_disc, n)
        rows.append(dict(zip(KEYS, key), trials=n, rmse=rmse, rmse_lo=r_lo, rmse_hi=r_hi,
                         under=k_under / n, under_lo=u_lo, under_hi=u_hi,
                         discovery=k_disc / n, discovery_lo=d_lo, discovery_hi=d_hi))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "summary_ci.csv", index=False)
    print(f"{len(rows)} rows -> {out / 'summary_ci.csv'}")


if __name__ == "__main__":
    main()
