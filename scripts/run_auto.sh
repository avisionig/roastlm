#!/usr/bin/env bash
# 1B on the rewritten jokes (data/dataset_rewrite) and on the automatically collected reviews with seller/observer jokes.
# Rank 16, seed 0, 4 epochs unless said otherwise. The new reviews get their labels from Qwen3.5-4B_cur_s0 (pseudo-labels).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=models/gemma-3-1b-it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ev() { for s in val test; do $PY scripts/evaluate.py --model $M --adapter runs/lora/$1 --shots 0 --split $s --name $1 $([[ $s == test ]] && echo --final) || return 1; done; }
fit() { local n=$1 d=$2; shift 2
  if [[ ! -d runs/lora/$n ]]; then $PY scripts/train_lora.py --model $M --rank 16 --seed 0 --data $d "$@" --out runs/lora/$n || { echo "FAILED train $n"; return 1; }; fi
  ev $n || echo "FAILED eval $n"; }

[[ -s data/jokes_auto/labels.jsonl ]] || $PY scripts/pseudo_label.py --model models/Qwen3.5-4B --adapter runs/lora/Qwen3.5-4B_cur_s0 \
  --rows data/auto/reviews.jsonl --ids-from data/jokes_auto/jokes.jsonl --out data/jokes_auto/labels.jsonl || { echo "FAILED labels"; exit 1; }
$PY scripts/make_auto_datasets.py || { echo "FAILED datasets"; exit 1; }

fit L0rw_r16_s0        data/dataset_rewrite                      # rewritten old jokes only
fit L0rwauto_r16_s0    data/dataset_rw_auto                      # + new reviews, both joke types rotate by epoch
fit L0rwauto_e2_r16_s0 data/dataset_rw_auto --epochs 2           # same, stopped where val loss used to be lowest
fit L0rwsel_r16_s0     data/dataset_rw_auto_seller               # + new reviews, seller voice only
fit L0rwobs_r16_s0     data/dataset_rw_auto_observer             # + new reviews, observer only
# new jokes as a separate first stage (no pseudo-labels), then the rewritten dataset
[[ -d runs/lora/jokes_stage_r16_s0 ]] || $PY scripts/train_lora.py --task joke --model $M --rank 16 --seed 0 --epochs 2 \
  --data data/jokes_stage --out runs/lora/jokes_stage_r16_s0 || echo "FAILED stage"
fit L0stage_rw_r16_s0  data/dataset_rewrite --init-adapter runs/lora/jokes_stage_r16_s0
# 99k anecdotes first, then rewritten + new
fit L0anek_rwauto_r16_s0 data/dataset_rw_auto --init-adapter runs/lora/anekdots_all_r16_s0

$PY scripts/gen_fresh.py L0full_r16_s0 L0rw_r16_s0 L0rwauto_r16_s0 L0rwauto_e2_r16_s0 L0rwsel_r16_s0 L0rwobs_r16_s0 L0stage_rw_r16_s0 L0anek_rwauto_r16_s0 || echo "FAILED fresh"
echo AUTO_DONE
