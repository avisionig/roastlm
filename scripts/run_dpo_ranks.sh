#!/usr/bin/env bash
# DPO on the user's marks for rank 32 and 64, same two settings as rank 16 (dpo1: lr 5e-5, 3 epochs; dpo2: lr 1e-5 + SFT term, 1 epoch).
# Start: L0anekall of the same rank. Then val and test metrics for all six, and answers on the unused reviews.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 PYTHONPATH=src:scripts
until grep -q FRESH_END runs/fresh.log; do sleep 5; done
cmp data/pick/ratings.jsonl data/pick/ratings_dpo1.jsonl || { echo "FAILED marks changed"; echo DPO_RANKS_DONE; exit 1; }
for r in 32 64; do
  I=runs/lora/L0anekall_r${r}_s0
  $PY scripts/train_dpo.py --init-adapter $I --out runs/lora/L0anekall_r${r}_dpo1_s0 || echo "FAILED dpo1 $r"
  $PY scripts/train_dpo.py --init-adapter $I --out runs/lora/L0anekall_r${r}_dpo2_s0 --lr 1e-5 --sft-weight 1 --epochs 1 || echo "FAILED dpo2 $r"
done
N="L0anekall_dpo1_s0 L0anekall_dpo2_s0 L0anekall_r32_dpo1_s0 L0anekall_r32_dpo2_s0 L0anekall_r64_dpo1_s0 L0anekall_r64_dpo2_s0"
for n in $N; do for s in val test; do
  echo "== $n $s"; $PY scripts/evaluate.py --model $M --adapter runs/lora/$n --shots 0 --split $s --name $n $([[ $s == test ]] && echo --final) || echo "FAILED eval $n"
done; done
$PY scripts/gen_fresh.py $N L0full_r16_s0 L0full_r32_s0 || echo "FAILED fresh"
echo DPO_RANKS_DONE
