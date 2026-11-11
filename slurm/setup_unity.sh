#!/bin/bash
# One-time environment setup on Unity. Run from the repo root on a login node:
#   bash slurm/setup_unity.sh
set -euo pipefail
module load python/3.12.3
VENV=${TAILSIM_VENV:-$HOME/venvs/tailsim}
if [ ! -d "$VENV" ]; then
  python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet -e ".[dev]"
python -c "import tailsim, numpy, scipy, pandas, pyarrow; print('tailsim', tailsim.__version__, 'ok')"
