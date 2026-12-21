#!/usr/bin/env bash
# run_anekdots_all.sh with rank 32 and 64 instead of 16 (alpha = 2 x rank). Controls without jokes: L0full_r32_s0 exists, r64 is trained here.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
until grep -q JB_END runs/joke_boost_anek.log; do sleep 3; done
ev() { for s in val test; do $PY scripts/evaluate.py --model $M --adapter runs/lora/$1 --shots 0 --split $s --name $1 $([[ $s == test ]] && echo --final) || return 1; done; }
full() { $PY scripts/train_lora.py --model $M --rank $1 --seed 0 --data data/dataset_full "${@:3}" --out runs/lora/$2 && ev $2; }
full 64 L0full_r64_s0 || echo "FAILED control 64"
for r in 32 64; do
  $PY scripts/train_lora.py --task joke --model $M --rank $r --seed 0 --epochs 1 --batch-size 16 --data data/anekdots_all --out runs/lora/anekdots_all_r${r}_s0 &&
  full $r L0anekall_r${r}_s0 --init-adapter runs/lora/anekdots_all_r${r}_s0 || echo "FAILED $r"
done
echo RANKS_DONE
