#!/usr/bin/env bash
# The run_anekdots_all.sh recipe on the abliterated model, its control without jokes is the existing HLfull_r16_s0. Local use only, never publish.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it-heretic
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
until grep -q ANEK_ALL_DONE runs/anekdots_all.log; do sleep 5; done
ev() { for s in val test; do $PY scripts/evaluate.py --model $M --adapter runs/lora/$1 --shots 0 --split $s --name $1 $([[ $s == test ]] && echo --final) || return 1; done; }
[[ -s runs/gen/HLfull_r16_s0/test.jsonl && -s runs/gen/HLfull_r16_s0/val.jsonl ]] || ev HLfull_r16_s0 || echo "FAILED control"
$PY scripts/train_lora.py --task joke --model $M --rank 16 --seed 0 --epochs 1 --batch-size 16 --data data/anekdots_all --out runs/lora/heretic_anekdots_all_r16_s0 &&
$PY scripts/train_lora.py --model $M --rank 16 --seed 0 --data data/dataset_full --init-adapter runs/lora/heretic_anekdots_all_r16_s0 --out runs/lora/HLanekall_r16_s0 && ev HLanekall_r16_s0 || echo "FAILED anekdots"
echo HERETIC_ANEK_DONE
