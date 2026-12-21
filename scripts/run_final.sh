#!/usr/bin/env bash
# Final test run. The conditions were fixed before any test score was seen:
#   B0, B5, H0; L0 and HL = rank 16, 4 epochs, dataset_plus (chosen on val), seeds 0 1 2.
# "bigger" = side comparison: Gemma 4 E2B and Qwen3.5-4B, zero-shot and LoRA on dataset_full.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; B=models/gemma-3-1b-it; H=models/gemma-3-1b-it-heretic
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0
ev() { [[ -s runs/gen/$1/test.jsonl ]] || $PY scripts/evaluate.py --split test --final --name "$1" "${@:2}"; }
if [[ $1 == main ]]; then
  ev B0 --model $B --shots 0 --batch-size 16
  ev B5 --model $B --shots 5 --batch-size 16
  ev H0 --model $H --shots 0 --batch-size 16
  for s in 0 1 2; do
    ev L0plus_r16_s$s --model $B --adapter runs/lora/L0plus_r16_s$s --shots 0 --batch-size 16
    ev HLplus_r16_s$s --model $H --adapter runs/lora/HLplus_r16_s$s --shots 0 --batch-size 16
  done
else
  for m in gemma-4-E2B-it Qwen3.5-4B; do
    ev ${m}_B0 --model models/$m --shots 0 --batch-size 16
    for s in 0 1 2; do [[ ! -d runs/lora/${m}_r16_s$s ]] || ev ${m}_r16_s$s --model models/$m --adapter runs/lora/${m}_r16_s$s --shots 0 --batch-size 16; done
  done
fi
echo FINAL_$1_DONE
