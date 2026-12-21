#!/usr/bin/env bash
# DPO on the user's marks for Gemma 4 12B (4-bit), from gemma-4-12B_cur_s0, the same pairs and two settings as for the 1B.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 PYTHONPATH=src:scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-heretic/bin/python; M=$HOME/cpt/models/gemma-4-12B-it; I=runs/lora/gemma-4-12B_cur_s0
dpo() { $PY scripts/train_dpo.py --model $M --four-bit --grad-checkpoint --micro-batch 1 --init-adapter $I "$@"; }
ev() { for s in val test; do echo "== $1 $s"; $PY scripts/evaluate.py --model $M --four-bit --adapter runs/lora/$1 --shots 0 --split $s --name $1 --batch-size 16 $([[ $s == test ]] && echo --final) || return 1; done; }
N=gemma-4-12B_cur
dpo --out runs/lora/${N}_dpo2_s0 --lr 1e-5 --sft-weight 1 --epochs 1 && ev ${N}_dpo2_s0 || echo "FAILED dpo2"
$PY scripts/gen_fresh.py --model $M --four-bit ${N}_s0 ${N}_dpo2_s0 || echo "FAILED fresh"
dpo --out runs/lora/${N}_dpo1_s0 && ev ${N}_dpo1_s0 && $PY scripts/gen_fresh.py --model $M --four-bit ${N}_dpo1_s0 || echo "FAILED dpo1"
echo DPO12_DONE
