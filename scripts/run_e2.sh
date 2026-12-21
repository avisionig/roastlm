#!/usr/bin/env bash
# Full train, 2 epochs instead of 4 (val loss is lowest after epoch 2). L0 only, three seeds, val only.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
for seed in 0 1 2; do
  n=L0full_e2_r16_s${seed}
  $PY scripts/train_lora.py --model $M --rank 16 --seed $seed --epochs 2 --data data/dataset_full --out runs/lora/$n
  $PY scripts/evaluate.py --model $M --adapter runs/lora/$n --shots 0 --split val --name $n
done
echo E2_DONE
