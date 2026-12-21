"""Four new datasets: the base dataset plus newly collected reviews with two jokes each.

dataset_rw_auto (both jokes: seller as reply, observer as variant), dataset_rw_auto_seller, dataset_rw_auto_observer,
and jokes_stage (the same reviews as rows for the "joke" task, one row per joke).
Only reviews with machine-predicted complaint labels are used. The shop category code is kept as shop_category.
"""
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from roastlm.inputs import format_input

ROOT = Path(__file__).resolve().parents[1]


def auto_rows(reviews, jokes, labels):
    by_id = {r["review_id"]: r for r in reviews}
    pred = {x["review_id"]: x["pred"] for x in labels}
    n, out = Counter(), []
    for j in jokes:
        p = pred.get(j["review_id"])
        if p is None:
            n["no_label"] += 1
            continue
        if not p["is_complaint"]:
            n["not_complaint"] += 1
            continue
        r = by_id[j["review_id"]]
        n["kept"] += 1
        out.append({
            "review_id": r["review_id"], "product_id": r["product_id"], "product_name": r["product_name"],
            "rating": r["rating"], "text": r["text"], "source": "kaspi_auto", "split": "train",
            "shop_category": r["category"], "is_complaint": True,
            "category": p["category"], "target": p["target"], "language": p["language"],
            "reply": j["replies"][0], "reply_variants": [j["replies"][1]], "reply_author": "claude_agent",
        })
    return out, n


def with_reply(rows, which):
    if which == "both":
        return rows
    if which == "seller":
        return [{**r, "reply_variants": []} for r in rows]
    return [{**r, "reply": r["reply_variants"][0], "reply_variants": []} for r in rows]


def stage_rows(rows):
    out = []
    for r in rows:
        for joke in (r["reply"], r["reply_variants"][0]):
            out.append({"review_id": r["review_id"], "remark": format_input(r), "punchline": joke})
    return out


def holdout(rows, share=0.05):
    train, val = [], []
    for r in rows:
        h = int(hashlib.sha256(("stage:" + r["review_id"]).encode()).hexdigest(), 16) % 1000
        (val if h < share * 1000 else train).append(r)
    return train, val


def read(p):
    return [json.loads(x) for x in (ROOT / p).read_text("utf-8").splitlines() if x.strip()]


def write(p, rows):
    (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def main():
    base = read("data/dataset_rewrite/train.jsonl")
    new, n = auto_rows(read("data/auto/reviews.jsonl"), read("data/jokes_auto/jokes.jsonl"),
                       read("data/jokes_auto/labels.jsonl"))
    print(dict(n))
    for name, which in [("dataset_rw_auto", "both"), ("dataset_rw_auto_seller", "seller"),
                        ("dataset_rw_auto_observer", "observer")]:
        rows = base + with_reply(new, which)
        write(f"data/{name}/train.jsonl", rows)
        shutil.copyfile(ROOT / "data/dataset_rewrite/val.jsonl", ROOT / f"data/{name}/val.jsonl")
        print(name, len(rows))
    train, val = holdout(new)
    write("data/jokes_stage/train.jsonl", stage_rows(train))
    write("data/jokes_stage/val.jsonl", stage_rows(val))
    print("jokes_stage", len(train) * 2, len(val) * 2)
    print(Counter(tuple(r["category"]) for r in new))
    print(Counter(tuple(r["target"]) for r in new))


if __name__ == "__main__":
    main()
