#!/usr/bin/env bash
# English experiment: three students, same recipe (rank 16, 4 epochs, 960 rows), seed 0. Test is evaluated once at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {  # name model extra-train-args
  local n=$1 m=models/$2; shift 2
  $PY scripts/evaluate_en.py --model $m --split test --name en_${n}_B0 &&
  $PY scripts/train_lora.py --task en --model $m --rank 16 --seed 0 --data data/en/dataset --out runs/lora/en_$n "$@" &&
  $PY scripts/evaluate_en.py --model $m --adapter runs/lora/en_$n --split val --name en_$n &&
  $PY scripts/evaluate_en.py --model $m --adapter runs/lora/en_$n --split test --name en_$n || echo "FAILED $n"
}
run 1B gemma-3-1b-it
run E2B gemma-4-E2B-it --micro-batch 2
run Qwen Qwen3.5-4B --micro-batch 2 --grad-checkpoint
echo EN_DONE
