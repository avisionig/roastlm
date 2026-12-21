"""dataset_variants with the user's marks applied: only liked jokes (and the user's own) stay on the reviews they rated.

Order of versions: own joke, marked 2, marked 1 (only if there is nothing better). Reviews they have not rated are unchanged.
If nothing was liked, the original reply stays, because the row is still needed for the labels.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def curate(row, item, rating):
    jokes = [(rating["ratings"][o["key"]]["funny"], o["reply"]) for o in item["options"]]
    good = ([rating["own"]] if rating.get("own") else []) + [t for s, t in jokes if s == 2]
    good = good or [t for s, t in jokes if s == 1]
    if not good:
        return {**row, "reply_variants": []}, "nothing_liked"
    return {**row, "reply": good[0], "reply_variants": good[1:]}, "curated"


def read(p):
    return [json.loads(x) for x in (ROOT / p).read_text("utf-8").splitlines() if x.strip()]


def main():
    items = {i["review_id"]: i for i in read("data/pick/items.jsonl")}
    rates = {r["review_id"]: r for r in read("data/pick/ratings.jsonl")}
    n, out = Counter(), []
    for row in read("data/dataset_variants/train.jsonl"):
        if row["review_id"] in rates:
            row, what = curate(row, items[row["review_id"]], rates[row["review_id"]])
            n[what] += 1
            n["liked_jokes"] += (what == "curated") * (1 + len(row["reply_variants"]))
        out.append(row)
    d = ROOT / "data/dataset_curated"
    d.mkdir(exist_ok=True)
    (d / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), "utf-8")
    (d / "val.jsonl").write_bytes((ROOT / "data/dataset_variants/val.jsonl").read_bytes())
    print(len(out), dict(n))


if __name__ == "__main__":
    main()
