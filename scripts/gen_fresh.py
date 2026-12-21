"""Greedy answers of 1B adapters (names as arguments; default: ranks 16, 32, 64) on collected reviews that nothing has used (ratings 1-3)."""
import json
import argparse
from pathlib import Path

import torch

from joke_anatomy import read
from roastlm.modeling import generate, load_model, load_tokenizer
from roastlm.runlog import log_run
from roastlm.student import build_messages, parse_output

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="*", default=["L0anekall_r16_s0", "L0anekall_r32_s0", "L0anekall_r64_s0", "L0full_r64_s0"])
ap.add_argument("--model", default="models/gemma-3-1b-it")
ap.add_argument("--four-bit", action="store_true")
ap.add_argument("--rows", default="data/split/unused.jsonl", help="reviews to answer (ratings 1-3 are used)")
ap.add_argument("--out-name", default="fresh", help="runs/gen/NAME/<out-name>.jsonl")
a = ap.parse_args()
MODEL, NAMES = a.model, a.names

with log_run("gen_fresh", {"names": NAMES}) as run:
    fresh = [r for r in read(a.rows) if r["rating"] <= 3]
    tok = load_tokenizer(MODEL)
    for n in NAMES:
        model = load_model(MODEL, adapter=f"runs/lora/{n}", four_bit=a.four_bit)
        preds = [parse_output(t) for t in generate(model, tok, [build_messages(r) for r in fresh], 16)]
        out = Path(f"runs/gen/{n}/{a.out_name}.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps({"review_id": r["review_id"], "pred": p}, ensure_ascii=False) + "\n" for r, p in zip(fresh, preds)), "utf-8")
        run.metrics[n] = sum(p is not None for p in preds)
        del model
        torch.cuda.empty_cache()
