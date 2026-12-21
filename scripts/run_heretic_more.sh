#!/usr/bin/env bash
# Continue the Heretic study to N trials, apply the same selection rule, save the picked model locally (never published).
set -euo pipefail
cd "$(dirname "$0")/.."
N=${1:-200}
PY=.venv-heretic/bin/python
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 HERETIC_CONFIG_FILE=configs/heretic_1b.toml
M=$PWD/models/gemma-3-1b-it
OUT=models/gemma-3-1b-it-heretic
D=runs/heretic_1b
CKPT=$(ls $D/*.jsonl)
[[ ! -e "$OUT" && ! -e $D/before_more ]] || { echo "Error: unexpected state"; exit 1; }
mkdir $D/before_more && cp "$CKPT" $D/picked.json $D/before_more/
$PY scripts/heretic_set.py "$CKPT" finished=false n_trials="$N"
# The trial menu needs a terminal, so this ends with an error right after the search; the study file decides.
.venv-heretic/bin/heretic --checkpoint-action continue --model "$M" < /dev/null || echo "search process ended, checking the study"
IDX=$($PY scripts/heretic_pick.py "$CKPT" --out $D/picked.json)
echo "PICKED_MORE $IDX"
$PY scripts/heretic_set.py "$CKPT" trial_index="$IDX" model_action='"save"' export_strategy='"merge"'
.venv-heretic/bin/heretic --checkpoint-action continue --save-directory "$OUT" --model "$M" < /dev/null
[[ -s "$OUT/model.safetensors" ]] || { echo "Error: model was not saved"; exit 1; }
ls -la "$OUT"
echo MORE_DONE
