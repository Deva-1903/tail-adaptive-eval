"""Rebuild the headline table from the committed raw sample only (results/raw_sample).

Usage: python scripts/recompute_headline.py [results/raw_sample]
Prints RMSE, under-prediction rate and discovery rate for uniform+E1, top-K alpha=0.2 + E2 and E3,
for the good (detect 1), half (0.5) and blind (0) proxy, sigma 3, eps 2e-4, both N.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.metrics import error_summary  # noqa: E402

METHODS = [("uniform", "E1"), ("topk_a0.2", "E2"), ("topk_a0.2", "E3")]
PROXY = {1.0: "good", 0.5: "half", 0.0: "blind"}


def main():
    raw = Path(sys.argv[1] if len(sys.argv) > 1 else "results/raw_sample")
    df = pd.concat([pd.read_parquet(f) for f in sorted(raw.glob("*.parquet"))], ignore_index=True)
    print("| proxy | N | method | trials | RMSE | under | discovery |\n|---|---|---|---|---|---|---|")
    for det in (1.0, 0.5, 0.0):
        for N in sorted(df["N"].unique()):
            for des, est in METHODS:
                g = df[(df.detect == det) & (df.N == N) & (df.design == des) & (df.estimator == est)]
                s = error_summary(g["err"].to_numpy())
                print(f"| {PROXY[det]} | {int(N)} | {des}+{est} | {len(g)} | {s['rmse']:.2f} | {s['under']:.2f} "
                      f"| {(g['n_rare_draws'] > 0).mean():.3f} |")


if __name__ == "__main__":
    main()
