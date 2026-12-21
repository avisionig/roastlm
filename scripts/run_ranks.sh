#!/usr/bin/env bash
# Baselines on val, then the LoRA rank sweep on the base model (val only, the test set is not touched).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
M=models/gemma-3-1b-it
# USE_HUB_KERNELS=0: plain transformers code, no optional kernels downloaded from the Hub
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
$PY scripts/evaluate.py --model $M --shots 0 --split val --name B0
$PY scripts/evaluate.py --model $M --shots 5 --split val --name B5
for seed in 0 1 2; do
  for rank in 4 8 16; do
    n=L0_r${rank}_s${seed}
    $PY scripts/train_lora.py --model $M --rank $rank --seed $seed --out runs/lora/$n
    $PY scripts/evaluate.py --model $M --adapter runs/lora/$n --shots 0 --split val --name $n
  done
done
echo SWEEP_DONE
