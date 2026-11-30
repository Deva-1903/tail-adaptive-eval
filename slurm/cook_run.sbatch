#!/bin/bash
# COOK: run every (cell, chunk) of one config on one CPU-only node, then aggregate and plot.
#   sbatch --export=ALL,CFG=experiments/configs/confirm.yaml slurm/cook_run.sbatch
# Safe to resubmit: finished chunks are skipped, writes are atomic.
#SBATCH --job-name=tailsim
#SBATCH --partition=k80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:59:00
#SBATCH --output=logs/%x_%j.out
. /etc/profile          # not nounset-safe: load the environment before set -u
module purge
module load python/3.13.15
source "$HOME/venvs/tailsim/bin/activate"
set -euo pipefail
: "${CFG:?CFG must be set}"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TAILSIM_VERSION=$(cat VERSION 2>/dev/null || echo dev)
NAME=$(python -c "import yaml; print(yaml.safe_load(open('$CFG'))['name'])")
NT=$(python experiments/make_tasks.py "$CFG")
echo "config=$NAME tasks=$NT cpus=$SLURM_CPUS_PER_TASK version=$TAILSIM_VERSION"
mkdir -p "results/raw/$NAME"
xargs -P "$SLURM_CPUS_PER_TASK" -L 1 python experiments/run_cell.py < "experiments/tasks/$NAME.txt"
python scripts/aggregate.py "results/raw/$NAME" --out-dir "results/summary/$NAME" --config "$CFG" --B 2000
python scripts/plots.py "results/summary/$NAME" --out "figures/$NAME" --family topk
python scripts/plots.py "results/summary/$NAME" --out "figures/$NAME/rankexp" --family rankexp
