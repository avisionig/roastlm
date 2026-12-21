#!/usr/bin/env bash
# run_dpo_ranks.sh without the joke pretraining: DPO from L0full of rank 16, 32, 64, the same marks and the same two settings.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 PYTHONPATH=src:scripts
until grep -q DPO_RANKS_DONE runs/dpo_ranks.log; do sleep 5; done
cmp data/pick/ratings.jsonl data/pick/ratings_dpo1.jsonl || { echo "FAILED marks changed"; echo NOANEK_DONE; exit 1; }
N=""
for r in 16 32 64; do
  I=runs/lora/L0full_r${r}_s0; O=L0full_r${r}
  $PY scripts/train_dpo.py --init-adapter $I --out runs/lora/${O}_dpo1_s0 && N="$N ${O}_dpo1_s0" || echo "FAILED dpo1 $r"
  $PY scripts/train_dpo.py --init-adapter $I --out runs/lora/${O}_dpo2_s0 --lr 1e-5 --sft-weight 1 --epochs 1 && N="$N ${O}_dpo2_s0" || echo "FAILED dpo2 $r"
done
for n in $N; do for s in val test; do
  echo "== $n $s"; $PY scripts/evaluate.py --model $M --adapter runs/lora/$n --shots 0 --split $s --name $n $([[ $s == test ]] && echo --final) || echo "FAILED eval $n"
done; done
$PY scripts/gen_fresh.py $N || echo "FAILED fresh"
echo NOANEK_DONE
