#!/bin/bash
# One array task = one (cell, chunk) line of $TASKFILE. Submit via slurm/submit.sh, not directly.
#SBATCH --job-name=tailsim
#SBATCH --partition=cpu-preempt
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --requeue
set -euo pipefail
: "${TASKFILE:?TASKFILE must be set (see slurm/submit.sh)}"
module load python/3.12.3
source "${TAILSIM_VENV:-$HOME/venvs/tailsim}/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "task ${SLURM_ARRAY_TASK_ID}: ${ARGS}"
# run_cell.py skips outputs that already exist and writes atomically -> safe under preemption/requeue
python experiments/run_cell.py $ARGS
