"""Expand a config into one line per Slurm array task: (cell, chunk) -> run_cell.py arguments.

Usage: python experiments/make_tasks.py experiments/configs/main.yaml
Writes experiments/tasks/<name>.txt and prints the number of tasks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.config import expand_cells, load_config  # noqa: E402


def main():
    cfg_path = sys.argv[1]
    cfg = load_config(cfg_path)
    cells = expand_cells(cfg)
    T = int(cfg["trials_per_cell"])
    n_chunks = -(-T // int(cfg.get("chunk_size", T)))
    out = Path("experiments/tasks") / f"{cfg['name']}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for c in cells:
        for ch in range(n_chunks):
            res = f"results/raw/{cfg['name']}/cell{c.cell_id:03d}_chunk{ch:02d}.parquet"
            lines.append(f"--config {cfg_path} --cell {c.cell_id} --chunk {ch} --out {res}")
    out.write_text("\n".join(lines) + "\n")
    print(len(lines))


if __name__ == "__main__":
    main()
