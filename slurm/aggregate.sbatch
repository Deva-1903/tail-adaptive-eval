#!/bin/bash
# Aggregate raw results for $NAME into summaries + paired bootstrap comparisons, then make figures.
#SBATCH --job-name=tailsim-agg
#SBATCH --partition=cpu-preempt
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --requeue
set -euo pipefail
: "${NAME:?NAME must be set}" "${CFG:?CFG must be set}"
module load python/3.12.3
source "${TAILSIM_VENV:-$HOME/venvs/tailsim}/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
python scripts/aggregate.py "results/raw/$NAME" --out-dir "results/summary/$NAME" --config "$CFG" --B 2000
if [ "$NAME" = "ablate" ]; then
  python scripts/ablation_report.py "results/summary/$NAME" --out "figures/$NAME"
else
  python scripts/plots.py "results/summary/$NAME" --out "figures/$NAME" --family topk
  python scripts/plots.py "results/summary/$NAME" --out "figures/$NAME/rankexp" --family rankexp
fi
