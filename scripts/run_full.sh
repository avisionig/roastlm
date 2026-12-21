#!/usr/bin/env bash
# L0 and HL on the full train set (synthetic, KazSAnDRA and 19 new Kaspi products), rank 16, three seeds, val only.
# Rule fixed before the run: the train version with the higher mean val F1 of L0 (three seeds) is used for both L0 and HL.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
for c in L0 HL; do
  M=models/gemma-3-1b-it; [[ $c == HL ]] && M=models/gemma-3-1b-it-heretic
  for seed in 0 1 2; do
    n=${c}full_r16_s${seed}
    $PY scripts/train_lora.py --model $M --rank 16 --seed $seed --data data/dataset_full --out runs/lora/$n
    $PY scripts/evaluate.py --model $M --adapter runs/lora/$n --shots 0 --split val --name $n
  done
done
$PY scripts/rescore.py
echo FULL_DONE
