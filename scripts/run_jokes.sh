#!/usr/bin/env bash
# Three ways to get funnier replies on gemma-3-1b-it, rank 16, seed 0. Control: L0full_r16_s0 (same 960 rows, one reply each).
#   A "variants": every Russian complaint has 4 replies, a different one in each of the 4 epochs (same number of steps).
#   B "anekdots": 2 epochs on filtered joke dialogues first, then the control recipe from that adapter.
#   C "rank 32": the control recipe with rank 32 instead of 16, nothing else changed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
ev() { for s in val test; do $PY scripts/evaluate.py --model $M --adapter runs/lora/$1 --shots 0 --split $s --name $1 $([[ $s == test ]] && echo --final); done; }
$PY scripts/train_lora.py --model $M --rank 16 --seed 0 --data data/dataset_variants --out runs/lora/L0var_r16_s0 && ev L0var_r16_s0 || echo "FAILED A"
$PY scripts/train_lora.py --task joke --model $M --rank 16 --seed 0 --epochs 2 --data data/anekdots_ds --out runs/lora/anekdots_r16_s0 &&
$PY scripts/train_lora.py --model $M --rank 16 --seed 0 --data data/dataset_full --init-adapter runs/lora/anekdots_r16_s0 --out runs/lora/L0anek_r16_s0 && ev L0anek_r16_s0 || echo "FAILED B"
$PY scripts/train_lora.py --model $M --rank 32 --seed 0 --data data/dataset_full --out runs/lora/L0full_r32_s0 && ev L0full_r32_s0 || echo "FAILED C"
[[ -s runs/gen/L0full_r16_s0/test.jsonl ]] || $PY scripts/evaluate.py --model $M --adapter runs/lora/L0full_r16_s0 --shots 0 --split test --name L0full_r16_s0 --final
echo JOKES_DONE
