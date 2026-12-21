"""Blind rating pages for the 1B variants trained on the rewritten jokes and the new reviews.

Page "models" (default): the previous 1B against the two best variants, 18 + 18 complaints. Page "anek": the variant
pretrained on 99k anecdotes against the same variant without them, 15 + 15 complaints not shown on page "models".
Complaints come half from the test set (Russian, not shown on earlier rating pages) and half from the held-out reviews
of the new product categories (data/auto/holdout.jsonl), hash order; only reviews that every model of the page answered
with a joke, and on which the answers are not all the same. Answers are shown in a shuffled order.
Usage: build_rate_models.py [--report] [models|anek]. --report adds the means per subset.
"""
import hashlib
import json
import random
import sys
from collections import defaultdict

import rate
import rate_report

PAGES = {
    "models": ("data/rate_models", {"old": "L0full_r16_s0", "rw_auto": "L0rwauto_r16_s0", "stage": "L0stage_rw_r16_s0"}, 18, ()),
    "anek": ("data/rate_anek", {"anek": "L0anek_rwauto_r16_s0", "no_anek": "L0rwauto_r16_s0"}, 15, ("rate_models",)),
}
PAGE = next((a for a in sys.argv[1:] if a in PAGES), "models")
DIR, MODELS, PER_SUBSET, ALSO_SEEN = PAGES[PAGE]


def joke(pred):
    return pred["reply"].strip() if pred and pred["is_complaint"] and pred["reply"].strip() else None


def candidates():
    """subset -> list of (review row, {label: joke})."""
    gold = {r["review_id"]: r for r in rate._read_jsonl(rate._path("data/labels/test.jsonl"))}
    seen = {i["review_id"] for d in ("rating", "rating2", "rating5", *ALSO_SEEN) for i in rate._read_jsonl(rate._path(f"data/{d}/items.jsonl"))}
    test = [r for n in ("test_seen", "test_unseen") for r in rate._read_jsonl(rate._path(f"data/split/{n}.jsonl"))
            if gold[r["review_id"]]["status"] == "ok" and gold[r["review_id"]]["is_complaint"]
            and gold[r["review_id"]]["language"] == "ru" and r["review_id"] not in seen]
    out = {}
    new = [r for r in rate._read_jsonl(rate._path("data/auto/holdout.jsonl")) if r["review_id"] not in seen]
    for subset, rows, file in (("test", test, "test"), ("new", new, "new")):
        preds = {label: {g["review_id"]: g["pred"] for g in rate._read_jsonl(rate._path(f"runs/gen/{name}/{file}.jsonl"))}
                 for label, name in MODELS.items()}
        out[subset] = [(r, {label: joke(preds[label].get(r["review_id"])) for label in MODELS}) for r in rows]
    return out


def build():
    out = rate._path(f"{DIR}/items.jsonl")
    if out.exists():
        raise SystemExit(f"{out} already exists")
    key = lambda r: hashlib.sha256((f"rate_{PAGE}:" + r["review_id"]).encode()).hexdigest()
    items, subsets = [], {}
    for subset, cands in candidates().items():
        ok = sorted((c for c in cands if all(c[1].values()) and len(set(c[1].values())) > 1), key=lambda c: key(c[0]))[:PER_SUBSET]
        print(subset, len(cands), "candidates,", len(ok), "taken")
        for r, jokes in ok:
            answers = list(jokes.items())
            random.Random(f"rate_{PAGE}:" + r["review_id"]).shuffle(answers)
            subsets[r["review_id"]] = subset
            items.append({"review_id": r["review_id"], "product_name": r["product_name"], "text": r["text"],
                          "options": [{"key": rate.KEYS[i], "condition": c, "reply": t} for i, (c, t) in enumerate(answers)]})
    items.sort(key=key)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    rate._path(f"{DIR}/subsets.json").write_text(json.dumps(subsets), "utf-8")
    print("page", len(items), "reviews,", sum(len(i["options"]) for i in items), "answers")


def report():
    items, ratings = rate._path(f"{DIR}/items.jsonl"), rate._path(f"{DIR}/ratings.jsonl")
    rate_report.show(rate_report.report(items, ratings, None, True, rate._path(f"{DIR}/report.json")))
    subsets = json.loads(rate._path(f"{DIR}/subsets.json").read_text("utf-8"))
    rated = {r["review_id"]: r["ratings"] for r in rate._read_jsonl(ratings)}
    per = defaultdict(list)
    for it in rate._read_jsonl(items):
        for o in it["options"]:
            if it["review_id"] in rated:
                per[subsets[it["review_id"]], o["condition"]].append(rated[it["review_id"]][o["key"]]["funny"])
    for (subset, cond), v in sorted(per.items()):
        print(f"{subset} {cond}: {sum(v) / len(v):.2f} (n={len(v)})")


if __name__ == "__main__":
    report() if "--report" in sys.argv else build()
