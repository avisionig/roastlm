"""Gemma 4 12B writes several jokes per Russian TRAIN complaint, for the user to mark (on-policy pairs for DPO).

The labels are the gold ones, only the reply is sampled. The model was trained on these reviews, so replies equal to a training
joke are dropped. Reviews already marked by the user come last.
"""
import hashlib
import json
import re
from pathlib import Path

import torch

from joke_anatomy import encode, read
from roastlm.modeling import load_model, load_tokenizer
from roastlm.runlog import log_run
from roastlm.schema import FIELDS

MODEL = str(Path.home() / "cpt/models/gemma-4-12B-it")
ADAPTER, N_REVIEWS, N_SAMPLE, KEEP = "runs/lora/gemma-4-12B_cur_s0", 160, 12, 5


def normalize(t):  # roastlm.collect needs bs4, which this environment does not have
    return " ".join(re.findall(r"\w+", t.lower()))


with log_run("sample_12b", {"adapter": ADAPTER, "temperature": 1.0, "top_p": 0.95, "n": N_SAMPLE}) as run, torch.no_grad():
    marked = {r["review_id"] for r in read("data/pick/ratings.jsonl")}
    rows = [r for r in read("data/dataset_variants/train.jsonl") if r["is_complaint"] and r["language"] == "ru"]
    rows.sort(key=lambda r: (r["review_id"] in marked, hashlib.sha256(("p12:" + r["review_id"]).encode()).hexdigest()))
    tok = load_tokenizer(MODEL)
    model = load_model(MODEL, adapter=ADAPTER, four_bit=True).eval()
    torch.manual_seed(0)
    out, few = [], 0
    for r in rows[:N_REVIEWS]:
        ids = encode(tok, {"row": r, "pred": {**{k: r[k] for k in FIELDS}, "reply": "x"}}, upto_reply=True)[0]
        x = torch.tensor([ids], device="cuda")
        g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=1.0, top_p=0.95, top_k=0,
                           max_new_tokens=32, num_return_sequences=N_SAMPLE, pad_token_id=tok.pad_token_id)
        taught = {normalize(t) for t in [r["reply"], *(r.get("reply_variants") or [])]}
        new = {}
        for t in g[:, len(ids):]:
            s = tok.decode(t, skip_special_tokens=True)
            if '"}' in s:  # otherwise cut off
                s = s.split('"}')[0].strip()
                if normalize(s) and normalize(s) not in taught:
                    new.setdefault(normalize(s), s)
        few += len(new) < KEEP
        out.append({"review_id": r["review_id"], "replies": list(new.values())[:KEEP]})
        if len(out) % 20 == 0:
            print(len(out), flush=True)
            Path("data/pick12").mkdir(parents=True, exist_ok=True)
            Path("data/pick12/samples.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), "utf-8")
    run.metrics.update(reviews=len(out), fewer_than_keep=few, jokes=sum(len(o["replies"]) for o in out))
    print(run.metrics)
