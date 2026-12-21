#!/usr/bin/env bash
# One epoch on all unfiltered joke dialogues, then the L0full recipe from that adapter. Compare with L0full_r16_s0 and L0anek_r16_s0.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it; N=L0anekall_r16_s0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
$PY scripts/train_lora.py --task joke --model $M --rank 16 --seed 0 --epochs 1 --batch-size 16 --data data/anekdots_all --out runs/lora/anekdots_all_r16_s0 &&
$PY scripts/train_lora.py --model $M --rank 16 --seed 0 --data data/dataset_full --init-adapter runs/lora/anekdots_all_r16_s0 --out runs/lora/$N &&
for s in val test; do $PY scripts/evaluate.py --model $M --adapter runs/lora/$N --shots 0 --split $s --name $N $([[ $s == test ]] && echo --final); done || echo FAILED
echo ANEK_ALL_DONE
