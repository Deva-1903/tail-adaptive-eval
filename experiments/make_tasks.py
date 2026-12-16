"""Expand a config into one line per Slurm array task: (cell, chunk) -> run_cell.py arguments.

Usage: python experiments/make_tasks.py experiments/configs/main.yaml
Writes experiments/tasks/<name>.txt and prints the number of tasks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tailsim.config import chunk_name, expand_cells, load_config, n_chunks  # noqa: E402


def main():
    cfg_path = sys.argv[1]
    cfg = load_config(cfg_path)
    cells = expand_cells(cfg)
    out = Path("experiments/tasks") / f"{cfg['name']}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for c in cells:
        for ch in range(n_chunks(cfg)):
            res = f"results/raw/{cfg['name']}/{chunk_name(c.cell_id, ch)}"
            lines.append(f"--config {cfg_path} --cell {c.cell_id} --chunk {ch} --out {res}")
    out.write_text("\n".join(lines) + "\n")
    print(len(lines))


if __name__ == "__main__":
    main()
