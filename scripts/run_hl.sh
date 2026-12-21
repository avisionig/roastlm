#!/usr/bin/env bash
# H0 on val, then LoRA of the chosen rank on the Heretic model (three seeds), val only.
set -euo pipefail
cd "$(dirname "$0")/.."
RANK=${1:?rank}
PY=.venv/bin/python
M=models/gemma-3-1b-it-heretic
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
$PY scripts/evaluate.py --model $M --shots 0 --split val --name H0
for seed in 0 1 2; do
  n=HL_r${RANK}_s${seed}
  $PY scripts/train_lora.py --model $M --rank $RANK --seed $seed --out runs/lora/$n
  $PY scripts/evaluate.py --model $M --adapter runs/lora/$n --shots 0 --split val --name $n
done
$PY scripts/rescore.py
echo HL_DONE
