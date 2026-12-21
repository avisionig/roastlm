#!/usr/bin/env bash
# Side comparison requested by the user: larger students, full train, rank 16, 4 epochs (same recipe as the 1B), val only. No Heretic, no SAE.
# Usage: run_bigger.sh MODEL_DIR_NAME "SEEDS" [--grad-checkpoint]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; N=$1; M=models/$N
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[[ -s runs/gen/${N}_B0/val.jsonl ]] || $PY scripts/evaluate.py --model $M --shots 0 --split val --name ${N}_B0 --batch-size 16
for seed in $2; do
  n=${N}_r16_s${seed}
  $PY scripts/train_lora.py --model $M --rank 16 --seed $seed --micro-batch 2 ${3:-} --data data/dataset_full --out runs/lora/$n
  $PY scripts/evaluate.py --model $M --adapter runs/lora/$n --shots 0 --split val --name $n --batch-size 16
done
echo BIGGER_DONE
