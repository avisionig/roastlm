"""Probe of the seller's voice on the automatically collected reviews (new product categories, no current jokes to compare).

Reviews: 50 from data/auto/reviews.jsonl picked by hand over 39 categories (ratings 1-2, Russian, up to 260 characters).
Per review two new jokes (data/probe_auto/jokes.jsonl) in a shuffled order. --report prints the usual per-condition
report plus the share of reviews with at least one joke marked 2.
"""
import json
import random
import sys

import rate
import rate_report

DIR = "data/probe_auto"
NEW = ("seller_1", "seller_2")


def build():
    out = rate._path(f"{DIR}/items.jsonl")
    if out.exists():
        raise SystemExit(f"{out} already exists")
    rows = {r["review_id"]: r for r in rate._read_jsonl(rate._path("data/auto/reviews.jsonl"))}
    items = []
    for j in rate._read_jsonl(rate._path(f"{DIR}/jokes.jsonl")):
        r, answers = rows[j["review_id"]], list(zip(NEW, j["replies"]))
        random.Random("probe_auto:" + r["review_id"]).shuffle(answers)
        items.append({"review_id": r["review_id"], "product_name": r["product_name"], "text": r["text"],
                      "options": [{"key": rate.KEYS[i], "condition": c, "reply": t.strip()} for i, (c, t) in enumerate(answers)]})
    out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    print("page", len(items), "reviews,", sum(len(i["options"]) for i in items), "answers")


def report():
    items, ratings = rate._path(f"{DIR}/items.jsonl"), rate._path(f"{DIR}/ratings.jsonl")
    rate_report.show(rate_report.report(items, ratings, None, True, rate._path(f"{DIR}/report.json")))
    rated = {r["review_id"]: r["ratings"] for r in rate._read_jsonl(ratings)}
    best = [max(v["funny"] for v in rated[i["review_id"]].values()) for i in rate._read_jsonl(items) if i["review_id"] in rated]
    scores = [v["funny"] for r in rated.values() for v in r.values()]
    print(f"среднее {sum(scores) / len(scores):.3f}; хотя бы одна с оценкой 2: {sum(b == 2 for b in best)} из {len(best)} отзывов")


if __name__ == "__main__":
    report() if "--report" in sys.argv else build()
