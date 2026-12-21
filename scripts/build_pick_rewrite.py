"""Item set for scripts/pick.py: the 156 rewrite targets with the jokes nobody has rated yet (current and new), shuffled.

Every condition starts with "train" so that the page shows one section and does not tell the current jokes from the new ones.
"""
import json
import random

import rate

out = rate._path("data/pick_rewrite/items.jsonl")
if out.exists():
    raise SystemExit(f"{out} already exists")
new = {r["review_id"]: r["replies"] for r in rate._read_jsonl(rate._path("data/rewrite/new.jsonl"))}
items = []
for t in rate._read_jsonl(rate._path("data/rewrite/targets.jsonl")):
    jokes = [("train_current", x) for x in t["unrated_current"]] + [("train_new", x) for x in new[t["review_id"]]]
    random.Random("pick_rewrite:" + t["review_id"]).shuffle(jokes)
    assert len(jokes) <= len(rate.KEYS)
    items.append({"review_id": t["review_id"], "product_name": t["product_name"], "text": t["text"],
                  "options": [{"key": rate.KEYS[i], "condition": c, "reply": x} for i, (c, x) in enumerate(jokes)]})
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
print("reviews", len(items), "jokes", sum(len(i["options"]) for i in items))
