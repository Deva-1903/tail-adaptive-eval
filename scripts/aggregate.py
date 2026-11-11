"""Aggregate raw per-trial parquet files into per-cell summaries, paired comparisons vs uniform E1,
and (if the config declares one) the confirmatory H1 test over the primary family with Holm correction.

Usage:
  python scripts/aggregate.py results/raw/main --out-dir results/summary/main \
      [--config experiments/configs/main.yaml] [--B 2000]
Outputs in --out-dir:
  summary.csv      one row per cell x design x estimator x N
  comparisons.csv  paired bootstrap vs uniform+E1 for every other method (exploratory, unadjusted)
  primary.csv      confirmatory family: one-sided p-values, intersection-union p_h1, Holm-adjusted
  completeness.csv trials found per cell (flags missing/duplicated trials)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.config import load_config  # noqa: E402
from tailsim.metrics import error_summary, h1_decision, holm, paired_bootstrap  # noqa: E402

CELL_KEYS = ["config", "cell_id", "mixture", "eps", "sigma_z", "detect", "m", "k"]
METHOD_KEYS = ["design", "family", "alpha", "K", "estimator"]


def load(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        sys.exit(f"no parquet files in {raw_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def completeness(df: pd.DataFrame, expected: int | None) -> pd.DataFrame:
    g = df[df["estimator"] == "pool_empirical"].groupby(CELL_KEYS)["trial"]
    c = pd.DataFrame({"trials": g.nunique(), "rows_per_trial_N": g.size() / g.nunique()}).reset_index()
    c["expected"] = expected if expected else np.nan
    c["complete"] = (c["trials"] == expected) if expected else True
    return c


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(CELL_KEYS + METHOD_KEYS + ["N"], dropna=False, sort=True):
        row = dict(zip(CELL_KEYS + METHOD_KEYS + ["N"], key))
        row.update(error_summary(g["err"].to_numpy()))
        row["rmse_vs_QU"] = error_summary(g["err_U"].to_numpy())["rmse"]
        row.update(trials=len(g), Q=g["Q"].iloc[0], resolved_rate=g["resolved"].mean(),
                   guard_rate=g["guard"].mean(), degenerate_rate=g["degenerate"].mean(),
                   discovery=(g["n_rare_draws"] > 0).mean(), rare_draws=g["n_rare_draws"].mean(),
                   rare_unique=g["n_rare_unique"].mean(), uniq=g["uniq"].mean(), ess=g["ess"].mean(),
                   max_w=g["max_w"].mean(), n_above_Q=g["n_above_Q"].mean(),
                   recall_K=g["recall_K"].mean(), auroc=g["auroc"].mean(),
                   empty_pool_rate=(g["n_rare_pool"] == 0).mean(), n_rare_pool=g["n_rare_pool"].mean())
        out.append(row)
    return pd.DataFrame(out)


def compare(df: pd.DataFrame, B: int, delta: float) -> pd.DataFrame:
    out = []
    for ckey, cg in df.groupby(CELL_KEYS + ["N"], sort=True):
        ref = cg[(cg["design"] == "uniform") & (cg["estimator"] == "E1")].set_index("trial")["err"]
        if ref.empty:
            continue
        for mkey, mg in cg.groupby(METHOD_KEYS, sort=True):
            if (mkey[0] == "uniform" and mkey[-1] == "E1") or mkey[0] == "fullpool":
                continue
            m = mg.set_index("trial")["err"].reindex(ref.index)
            bs = paired_bootstrap(ref.to_numpy(), m.to_numpy(), B=B, seed=int(ckey[1]) * 7919 + len(out), delta=delta)
            row = dict(zip(CELL_KEYS + ["N"], ckey))
            row.update(dict(zip(METHOD_KEYS, mkey)))
            row.update(bs)
            # H1 concerns proxy-guided designs; uniform+E2 is the baseline itself (nesting)
            row["h1_eligible"] = mkey[1] != "uniform"
            row["h1_pass_unadjusted"] = bool(row["h1_eligible"] and h1_decision(bs, delta))
            out.append(row)
    return pd.DataFrame(out)


def primary_family(comp: pd.DataFrame, spec: dict) -> pd.DataFrame:
    sel = comp[(comp["mixture"] == spec["mixture"]) & np.isclose(comp["eps"], spec["eps"])
               & np.isclose(comp["sigma_z"], spec["sigma_z"]) & np.isclose(comp["detect"], spec["detect"])
               & comp["design"].isin(spec["designs"]) & comp["estimator"].isin(spec["estimators"])].copy()
    if sel.empty:
        return sel
    sel["p_h1_holm"] = holm(sel["p_h1"].to_numpy())
    sel["confirmed"] = sel["p_h1_holm"] < float(spec.get("fwer", 0.05))
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=None, help="config with optional `primary:` block")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--delta", type=float, default=None, help="override primary.delta_under")
    a = ap.parse_args()

    cfg = load_config(a.config) if a.config else {}
    spec = cfg.get("primary")
    delta = a.delta if a.delta is not None else float((spec or {}).get("delta_under", 0.02))

    df = load(Path(a.raw_dir))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    comp_cells = completeness(df, cfg.get("trials_per_cell"))
    comp_cells.to_csv(out / "completeness.csv", index=False)
    if not comp_cells["complete"].all():
        print(f"WARNING: {(~comp_cells['complete']).sum()} cells incomplete; see completeness.csv")
    s = summarize(df)
    s.to_csv(out / "summary.csv", index=False)
    c = compare(df, a.B, delta)
    c.to_csv(out / "comparisons.csv", index=False)
    msg = f"{len(df)} rows, {df['cell_id'].nunique()} cells -> summary ({len(s)}), comparisons ({len(c)})"
    if spec:
        p = primary_family(c, spec)
        p.to_csv(out / "primary.csv", index=False)
        msg += f", primary family ({len(p)} tests, {int(p['confirmed'].sum()) if len(p) else 0} confirmed)"
    print(msg)


if __name__ == "__main__":
    main()
