#!/usr/bin/env bash
# Bigger models on dataset_curated (jokes the user liked): Gemma 4 12B as 4-bit QLoRA, then Qwen3.5-4B in bfloat16. Rank 16, seed 0.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=$HOME/cpt/models/gemma-4-12B-it; Q=models/Qwen3.5-4B
run() { # python model name extra-eval-args train-args
  local py=$1 m=$2 n=$3 e=$4; shift 4
  $py scripts/train_lora.py --model $m --rank 16 --seed 0 --data data/dataset_curated --grad-checkpoint --micro-batch 2 "$@" --out runs/lora/$n || return 1
  for s in val test; do $py scripts/evaluate.py --model $m --adapter runs/lora/$n --shots 0 --split $s --name $n --batch-size 16 $e $([[ $s == test ]] && echo --final) || return 1; done
}
run .venv-heretic/bin/python $G gemma-4-12B_cur_s0 --four-bit --four-bit || echo "FAILED 12B"
.venv-heretic/bin/python scripts/evaluate.py --model $G --shots 0 --split test --name gemma-4-12B_B0 --batch-size 16 --four-bit --final || echo "FAILED 12B B0"
run .venv/bin/python $Q Qwen3.5-4B_cur_s0 "" || echo "FAILED Qwen"
echo BIG_DONE
