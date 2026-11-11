"""Run the trials of one (cell, chunk) of an experiment config and write a parquet file.

Examples
  python experiments/run_cell.py --config experiments/configs/main.yaml --list
  python experiments/run_cell.py --config experiments/configs/main.yaml --cell 0 --chunk 0 --out /tmp/c0.parquet
  python experiments/run_cell.py --config experiments/configs/pilot.yaml --all --out-dir results/raw/pilot
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.config import expand_cells, load_config  # noqa: E402
from tailsim.trial import run_trial  # noqa: E402


def config_hash(cfg: dict) -> str:
    """Hash of the simulation-relevant config (ignores the analysis-only `primary` block and path)."""
    sim = {k: v for k, v in cfg.items() if k not in ("primary", "_path")}
    return hashlib.sha1(json.dumps(sim, sort_keys=True, default=str).encode()).hexdigest()[:12]


def check_existing(out: Path, h: str) -> None:
    """Refuse to silently reuse an output produced by a different config."""
    old = pq.read_table(out, columns=["config_hash"]).column(0)[0].as_py()
    if old != h:
        sys.exit(f"{out} was produced by config hash {old}, current is {h}: move/delete the stale run dir")


def chunk_range(cfg: dict, chunk: int, trials_override: int | None = None):
    T = int(trials_override or cfg["trials_per_cell"])
    cs = int(cfg.get("chunk_size", T)) if trials_override is None else T
    start = chunk * cs
    return start, min(T, start + cs)


def run_one(cfg, cell, chunk, trials_override=None) -> pd.DataFrame:
    start, end = chunk_range(cfg, chunk, trials_override)
    rows = []
    for t in range(start, end):
        rows.extend(run_trial(cell, t, int(cfg["root_seed"])))
    df = pd.DataFrame(rows)
    for k, v in cell.describe().items():
        if k != "cell_id":
            df[k] = v
    df["config"] = cfg["name"]
    df["config_hash"] = config_hash(cfg)
    df["code_version"] = os.environ.get("TAILSIM_VERSION", "dev")
    df["err"] = df["Qhat"] - df["Q"]
    df["err_U"] = df["Qhat"] - df["QU"]
    return df


def write_atomic(df: pd.DataFrame, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cell", type=int)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--all", action="store_true", help="run every cell (all chunks) sequentially")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--trials", type=int, default=None, help="override trials per cell (quick tests)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    cells = expand_cells(cfg)
    if a.list:
        for c in cells:
            print(c.describe(), {f"Q({int(N)})": round(q, 3) for N, q in c.Q.items()})
        print(f"{len(cells)} cells")
        return

    if a.all:
        out_dir = Path(a.out_dir or f"results/raw/{cfg['name']}")
        T = int(a.trials or cfg["trials_per_cell"])
        n_chunks = 1 if a.trials else -(-T // int(cfg.get("chunk_size", T)))
        for c in cells:
            for ch in range(n_chunks):
                out = out_dir / f"cell{c.cell_id:03d}_chunk{ch:02d}.parquet"
                if out.exists():
                    check_existing(out, config_hash(cfg))
                    continue
                t0 = time.time()
                write_atomic(run_one(cfg, c, ch, a.trials), out)
                print(f"cell {c.cell_id} chunk {ch}: {time.time() - t0:.1f}s -> {out}", flush=True)
        return

    if a.cell is None or a.out is None:
        ap.error("--cell and --out are required unless --all/--list")
    out = Path(a.out)
    if out.exists():
        check_existing(out, config_hash(cfg))
        print(f"{out} exists (same config); skipping")
        return
    t0 = time.time()
    write_atomic(run_one(cfg, cells[a.cell], a.chunk, a.trials), out)
    print(f"cell {a.cell} chunk {a.chunk}: {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
