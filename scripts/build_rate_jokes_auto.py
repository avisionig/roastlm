"""Blind rating of a sample of the seller/observer jokes written for the automatically collected reviews.

Sample: 50 reviews from data/jokes_auto/jokes.jsonl, two or three from each of the 20 writer batches (hash order), without
the pilot batch being favoured. Per review both jokes in a shuffled order; the type (seller / observer) stays hidden.
--report prints the usual per-condition report, the share of reviews with a joke marked 2 and the mean per batch.
"""
import hashlib
import json
import random
import sys
from collections import defaultdict

import rate
import rate_report

DIR = "data/rate_jokes_auto"
N = 50
TYPES = ("seller", "observer")


def batches():
    """review_id -> batch name."""
    return {r["review_id"]: p.stem for p in sorted(rate._path("data/jokes_auto/in").glob("batch_*.jsonl"))
            for r in rate._read_jsonl(p)}


def build():
    out = rate._path(f"{DIR}/items.jsonl")
    if out.exists():
        raise SystemExit(f"{out} already exists")
    rows = {r["review_id"]: r for r in rate._read_jsonl(rate._path("data/auto/reviews.jsonl"))}
    of, by = batches(), defaultdict(list)
    key = lambda j: hashlib.sha256(("rate_jokes_auto:" + j["review_id"]).encode()).hexdigest()
    for j in sorted(rate._read_jsonl(rate._path("data/jokes_auto/jokes.jsonl")), key=key):
        by[of[j["review_id"]]].append(j)
    picked, depth = [], 0
    while len(picked) < N:
        picked += [v[depth] for _, v in sorted(by.items(), key=lambda kv: key(kv[1][0])) if len(v) > depth]
        depth += 1
    items = []
    for j in sorted(picked[:N], key=key):
        r, answers = rows[j["review_id"]], list(zip(TYPES, j["replies"]))
        random.Random("rate_jokes_auto:" + r["review_id"]).shuffle(answers)
        items.append({"review_id": r["review_id"], "product_name": r["product_name"], "text": r["text"],
                      "options": [{"key": rate.KEYS[i], "condition": c, "reply": t} for i, (c, t) in enumerate(answers)]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    print("page", len(items), "reviews from", len({of[i["review_id"]] for i in items}), "batches")


def report():
    items, ratings = rate._path(f"{DIR}/items.jsonl"), rate._path(f"{DIR}/ratings.jsonl")
    rate_report.show(rate_report.report(items, ratings, None, True, rate._path(f"{DIR}/report.json")))
    rated = {r["review_id"]: r["ratings"] for r in rate._read_jsonl(ratings)}
    of, per = batches(), defaultdict(list)
    for rid, r in rated.items():
        per[of[rid]] += [v["funny"] for v in r.values()]
    best = [max(v["funny"] for v in r.values()) for r in rated.values()]
    scores = [s for v in per.values() for s in v]
    print(f"среднее {sum(scores) / len(scores):.3f}; хотя бы одна с оценкой 2: {sum(b == 2 for b in best)} из {len(best)} отзывов")
    print("по пачкам:", "  ".join(f"{b[-2:]}: {sum(v) / len(v):.2f}" for b, v in sorted(per.items())))


if __name__ == "__main__":
    report() if "--report" in sys.argv else build()
