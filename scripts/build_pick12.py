"""Item set for scripts/pick.py from scripts/sample_12b.py: only the 12B's own jokes, TRAIN reviews only."""
import json

import rate

src, out = rate._path("data/pick12/samples.jsonl"), rate._path("data/pick12/items.jsonl")
if out.exists():
    raise SystemExit(f"{out} already exists")
train = {r["review_id"]: r for r in rate._read_jsonl(rate._path("data/dataset_variants/train.jsonl"))}
held = {r["review_id"] for s in ("val", "test_seen", "test_unseen") for r in rate._read_jsonl(rate._path(f"data/split/{s}.jsonl"))}
items = []
for s in rate._read_jsonl(src):
    assert s["review_id"] in train and s["review_id"] not in held
    r = train[s["review_id"]]
    if len(s["replies"]) >= 3:
        items.append({"review_id": r["review_id"], "product_name": r.get("product_name") or "", "text": r["text"],
                      "options": [{"key": rate.KEYS[i], "condition": "12B_sample", "reply": t} for i, t in enumerate(s["replies"])]})
out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
print("reviews", len(items), "jokes", sum(len(i["options"]) for i in items))
