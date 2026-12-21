#!/usr/bin/env bash
# Is the student data-limited? Same recipe (rank 16, 4 epochs) on 25% and 50% of train; 100% is L0_r16. Val only.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
for f in 25 50; do for seed in 0 1 2; do
  n=LC${f}_r16_s${seed}
  $PY scripts/train_lora.py --model $M --rank 16 --seed $seed --data data/lc/$f --out runs/lora/$n
  $PY scripts/evaluate.py --model $M --adapter runs/lora/$n --shots 0 --split val --name $n
done; done
$PY scripts/rescore.py
echo LC_DONE
