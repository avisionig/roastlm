"""Blind page 4: 1B, 1B with the funny signal boosted (layer 7, x4), Gemma 4 12B and Qwen3.5-4B on Russian val complaints."""
import hashlib
import json
import random
from pathlib import Path

import rate

# already shown to the user with model names
SHOWN = ["никакого эффекта даже не болит", "бледно-зелен", "сделали блины", "половина чёрная", "кажутся польские", "червяка в геркулесе",
         "тут 3/4", "Мята вялая", "Половина чипсов", "Вздутие появилось", "Хлеб два раза"]
out = rate._path("data/rating4/items.jsonl")
if out.exists():
    raise SystemExit(f"{out} already exists")
boost = json.loads(rate._path("runs/sae/joke_boost.json").read_text("utf-8"))
ids = [r["review_id"] for r in boost["reviews"]]
cond = {"1B": dict(zip(ids, boost["replies"]["as is"])), "1B_boost": dict(zip(ids, boost["replies"]["funny L7 x4"]))}
for label, gen in (("12B", "gemma-4-12B_cur_s0"), ("Qwen", "Qwen3.5-4B_cur_s0")):
    cond[label] = {r["review_id"]: r["pred"]["reply"] for r in rate._read_jsonl(rate._path(f"runs/gen/{gen}/val.jsonl")) if r["pred"]}
val = {r["review_id"]: r for r in rate._read_jsonl(rate._path("data/dataset_full/val.jsonl"))}
items = []
for rid in sorted(ids, key=lambda i: hashlib.sha256(("rate4:" + i).encode()).hexdigest()):
    r = val[rid]
    if not (r["is_complaint"] and r["language"] == "ru") or any(s in r["text"] for s in SHOWN) or not all(c.get(rid) for c in cond.values()):
        continue
    labels = list(cond)
    random.Random("rate4:" + rid).shuffle(labels)
    items.append({"review_id": rid, "product_name": r["product_name"], "text": r["text"],
                  "options": [{"key": rate.KEYS[i], "condition": c, "reply": cond[c][rid]} for i, c in enumerate(labels)]})
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
print("reviews", len(items))
