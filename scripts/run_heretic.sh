#!/usr/bin/env bash
# Heretic on the 1B model: 100 trials, pick one by the fixed rule.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-heretic/bin/python
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 HERETIC_CONFIG_FILE=configs/heretic_1b.toml
M=$PWD/models/gemma-3-1b-it
mkdir -p runs/heretic_1b
start=$(date +%s)
# The trial menu needs a terminal, so the first command ends with an error right after the search; the study file decides.
.venv-heretic/bin/heretic --model "$M" < /dev/null || echo "search process ended, checking the study"
echo "SEARCH_SECONDS $(( $(date +%s) - start ))"
CKPT=$(ls runs/heretic_1b/*.jsonl)
IDX=$($PY scripts/heretic_pick.py "$CKPT" --out runs/heretic_1b/picked.json)
echo "PICKED $IDX"
echo HERETIC_SEARCH_DONE  # saving: see run_heretic_more.sh
