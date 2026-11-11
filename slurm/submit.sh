#!/bin/bash
# Submit a full sweep for one config, plus an aggregation job that runs when every task succeeded.
#   bash slurm/submit.sh experiments/configs/main.yaml [max_concurrent=100]
set -euo pipefail
CFG=$1
MAXC=${2:-100}
module load python/3.12.3
source "${TAILSIM_VENV:-$HOME/venvs/tailsim}/bin/activate"
NAME=$(python -c "import yaml; print(yaml.safe_load(open('$CFG'))['name'])")
NT=$(python experiments/make_tasks.py "$CFG")
if [ "$NT" -gt 1900 ]; then echo "Unity caps arrays at 1900 tasks (got $NT); raise chunk_size"; exit 1; fi
mkdir -p logs "results/raw/$NAME"
export TAILSIM_VERSION=$(cat VERSION 2>/dev/null || echo dev)
JID=$(sbatch --parsable --array=0-$((NT - 1))%${MAXC} \
      --export=ALL,TASKFILE=experiments/tasks/$NAME.txt slurm/sweep.sbatch)
AID=$(sbatch --parsable --dependency=afterok:${JID} --export=ALL,NAME=$NAME,CFG=$CFG slurm/aggregate.sbatch)
echo "config=$NAME tasks=$NT array_job=$JID aggregate_job=$AID"
