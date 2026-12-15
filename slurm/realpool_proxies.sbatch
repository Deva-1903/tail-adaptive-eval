#!/bin/bash
# Score the real red-team pool with GPU proxies (reward model, LLM judge). Skips proxies already scored.
#   rsync data/realpool + scripts/realpool_proxies.py to ~/realpool on Unity, then from ~/realpool:
#   sbatch --export=ALL,PROXY=rm slurm/realpool_proxies.sbatch
#   sbatch --export=ALL,PROXY=judge,MODEL=meta-llama/Llama-3.1-8B-Instruct --constraint=vram32 slurm/realpool_proxies.sbatch
#SBATCH --job-name=realpool
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --constraint="vram11|vram12|vram16|vram23|vram32"
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --requeue
set -euo pipefail
module load python/3.12.3
source "$HOME/venvs/realpool/bin/activate"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# PROXY = rm | judge ; for judge, MODEL = a Hugging Face chat model id (default Qwen/Qwen2.5-1.5B-Instruct)
P=${PROXY:?set PROXY}
if [[ $P == rm ]]; then
  [ -f data/realpool/proxy_rm.parquet ] || python scripts/realpool_proxies.py --proxy rm --device cuda --bs 32
else
  MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
  OUTF="data/realpool/proxy_judge-${MODEL##*/}.parquet"
  [ -f "$OUTF" ] || python scripts/realpool_proxies.py --proxy judge --model "$MODEL" --device cuda --bs ${BS:-16}
fi
