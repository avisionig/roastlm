"""Blind page 5: seven 1B variants on collected reviews that nothing has used (ratings 1-3).

Plain, all jokes at rank 16, the same with the funny signal x4, rank 32, rank 64, and one DPO run of each chain (with and without
jokes): the rank with the lowest held-out loss, in the gentle setting. The strong setting was left out after reading: broken text. A review is used if every variant gave a valid Russian answer that treats it as a complaint.
"""
import hashlib
import json
import random

import rate

N = 30
GEN = {"960_r16": "L0full_r16_s0", "anek_r16": "L0anekall_r16_s0", "anek_r32": "L0anekall_r32_s0", "anek_r64": "L0anekall_r64_s0",
       "anek_r64_dpo": "L0anekall_r64_dpo2_s0", "960_r64_dpo": "L0full_r64_dpo2_s0"}
out = rate._path("data/rating5/items.jsonl")
if out.exists():
    raise SystemExit(f"{out} already exists")
boost = json.loads(rate._path("runs/sae/joke_boost_anek.json").read_text("utf-8"))
cond = {"anek_r16_boost": {r["review_id"]: t for r, t in zip(boost["reviews"], boost["replies"]["funny L7 x4"])}}
for label, gen in GEN.items():
    rows = rate._read_jsonl(rate._path(f"runs/gen/{gen}/fresh.jsonl"))
    cond[label] = {r["review_id"]: r["pred"]["reply"] for r in rows if r["pred"] and r["pred"]["is_complaint"] and r["pred"]["language"] == "ru"}
    print(label, len(cond[label]), "usable of", len(rows))
ids = [r for r in rate._read_jsonl(rate._path("data/split/unused.jsonl")) if all(c.get(r["review_id"]) for c in cond.values())]
ids.sort(key=lambda r: hashlib.sha256(("rate5:" + r["review_id"]).encode()).hexdigest())
items = []
for r in ids[:N]:
    labels = list(cond)
    random.Random("rate5:" + r["review_id"]).shuffle(labels)
    items.append({"review_id": r["review_id"], "product_name": r["product_name"], "text": r["text"],
                  "options": [{"key": rate.KEYS[i], "condition": c, "reply": cond[c][r["review_id"]]} for i, c in enumerate(labels)]})
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
print("all valid", len(ids), "page", len(items))
