#!/bin/bash
# Laptop <-> Unity sync (uses the `unity` host from ~/.ssh/config).
#   bash scripts/sync_unity.sh push    # send code to ~/tail-adaptive-eval on Unity
#   bash scripts/sync_unity.sh pull    # fetch results/summary and figures back
# COOK: UNITY_HOST=cook UNITY_DIR=projects/tail-adaptive-eval bash scripts/sync_unity.sh push|pull
set -euo pipefail
REMOTE=${UNITY_HOST:-unity}
RDIR=${UNITY_DIR:-tail-adaptive-eval}
case "${1:-}" in
  push)
    git rev-parse --short HEAD > VERSION 2>/dev/null || echo dev > VERSION
    rsync -az --delete \
      --exclude .git --exclude results --exclude figures --exclude logs --exclude notes --exclude tmp --exclude .claude \
      --exclude '*.pdf' --exclude __pycache__ --exclude '*.egg-info' --exclude .pytest_cache \
      ./ "$REMOTE:$RDIR/"
    echo "pushed $(cat VERSION) -> $REMOTE:$RDIR"
    ;;
  pull)
    mkdir -p results/summary figures
    rsync -az "$REMOTE:$RDIR/results/summary/" results/summary/
    rsync -az "$REMOTE:$RDIR/figures/" figures/
    echo "pulled summaries and figures"
    ;;
  *) echo "usage: $0 push|pull"; exit 1 ;;
esac
