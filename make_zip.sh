#!/bin/bash
# Zip code, results, slides and reports. Git-ignored files are left out.
# Usage: bash make_zip.sh [out.zip]
set -euo pipefail
cd "$(dirname "$0")"
git ls-files -co --exclude-standard -- \
  src experiments scripts slurm tests data results figures slides report midpoint_checkin \
  README.md pyproject.toml requirements.txt |
  zip -q -FS "${1:-tail-adaptive-eval.zip}" -@
echo "wrote ${1:-tail-adaptive-eval.zip}"
