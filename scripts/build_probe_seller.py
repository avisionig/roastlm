"""Blind probe: jokes in the seller's voice against the jokes train has now, on the same 50 complaints.

Reviews: Russian train complaints the user has not rated on the pick page and whose current joke is Claude's, first 50 by
hash. Per review four answers in a shuffled order: two new ones (data/probe_seller/jokes.jsonl), the main train joke and one
of its three variants. --report adds the pooled comparison "new minus current" to the usual per-condition report.
"""
import hashlib
import json
import random
import sys

import rate
import rate_report
from roastlm.collect import normalize

N = 50
DIR = "data/probe_seller"
NEW, OLD = ("seller_1", "seller_2"), ("train_main", "train_variant")


def build():
    out = rate._path(f"{DIR}/items.jsonl")
    if out.exists():
        raise SystemExit(f"{out} already exists")
    rated = {r["review_id"] for r in rate._read_jsonl(rate._path("data/pick/ratings.jsonl"))}
    rows = [r for r in rate._read_jsonl(rate._path("data/dataset_variants/train.jsonl"))
            if r["is_complaint"] and r["language"] == "ru" and r["reply_author"] == "claude" and r["review_id"] not in rated]
    rows.sort(key=lambda r: hashlib.sha256(("probe_seller:" + r["review_id"]).encode()).hexdigest())
    rows = rows[:N]
    new = {j["review_id"]: j["replies"] for j in rate._read_jsonl(rate._path(f"{DIR}/jokes.jsonl"))}
    if set(new) != {r["review_id"] for r in rows} or any(len(v) != 2 for v in new.values()):
        raise SystemExit("jokes.jsonl must hold two jokes for exactly the selected reviews")
    items = []
    for r in rows:
        rng = random.Random("probe_seller:" + r["review_id"])
        answers = list(zip(NEW + OLD, [*new[r["review_id"]], r["reply"], rng.choice(r["reply_variants"])]))
        if len({normalize(t) for _, t in answers}) != 4:
            raise SystemExit(f"repeated answer on {r['review_id']}")
        rng.shuffle(answers)
        items.append({"review_id": r["review_id"], "product_name": r["product_name"], "text": r["text"],
                      "options": [{"key": rate.KEYS[i], "condition": c, "reply": t.strip()} for i, (c, t) in enumerate(answers)]})
    out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    print("page", len(items), "reviews,", sum(len(i["options"]) for i in items), "answers")


def report():
    items, ratings = rate._path(f"{DIR}/items.jsonl"), rate._path(f"{DIR}/ratings.jsonl")
    rate_report.show(rate_report.report(items, ratings, None, True, rate._path(f"{DIR}/report.json")))
    rated = {r["review_id"]: r["ratings"] for r in rate._read_jsonl(ratings)}
    per = []  # per review: mean of the two new, mean of the two current, best new, best current
    for it in rate._read_jsonl(items):
        if it["review_id"] in rated:
            s = {o["condition"]: rated[it["review_id"]][o["key"]]["funny"] for o in it["options"]}
            a, b = [s[c] for c in NEW], [s[c] for c in OLD]
            per.append((sum(a) / 2, sum(b) / 2, max(a), max(b)))
    n, rng = len(per), random.Random(0)
    boot = [[rng.randrange(n) for _ in range(n)] for _ in range(2000)]
    mean = lambda xs: sum(xs) / len(xs)
    for name, i, j in (("среднее", 0, 1), ("лучшая из двух", 2, 3)):
        d = [p[i] - p[j] for p in per]
        lo, hi = rate_report._interval([mean([d[k] for k in b]) for b in boot])
        print(f"{name}: продавец {mean([p[i] for p in per]):.3f}, нынешние {mean([p[j] for p in per]):.3f}, "
              f"разница {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}], отзывов {n}")


if __name__ == "__main__":
    report() if "--report" in sys.argv else build()
