#!/bin/bash
# Summaries, paired comparisons and figures for one finished sweep. Called by aggregate.sbatch and cook_run.sbatch.
#   bash slurm/postprocess.sh <name> <config>
set -euo pipefail
NAME=$1
CFG=$2
python scripts/aggregate.py "results/raw/$NAME" --out-dir "results/summary/$NAME" --config "$CFG" --B 2000
if [ "$NAME" = "ablate" ]; then
  python scripts/ablation_report.py "results/summary/$NAME" --out "figures/$NAME"
else
  python scripts/plots.py "results/summary/$NAME" --out "figures/$NAME" --family topk
  python scripts/plots.py "results/summary/$NAME" --out "figures/$NAME/rankexp" --family rankexp
fi
