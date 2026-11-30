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
bash slurm/postprocess.sh "$NAME" "$CFG"
