"""Extra test part from the new product categories: data/split/test_new.jsonl (no labels; see data/labels/test_new.jsonl).

50 products that no training review comes from (data/auto/test_new_products.json), per product two reviews with ratings
1-3 (data/auto/reviews.jsonl) and two with ratings 4-5 (data/auto/raw_pos.jsonl), in hash order. Texts are composed and
masked like the rest of the collected reviews; texts already present anywhere else are skipped.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from roastlm.auto import compose
from roastlm.collect import mask_pii, normalize, review_id

ROOT = Path(__file__).resolve().parents[1]
PER_KIND = 2


def read(p):
    return [json.loads(x) for x in (ROOT / p).read_text("utf-8").splitlines() if x.strip()]


def main():
    products = json.loads((ROOT / "data/auto/test_new_products.json").read_text("utf-8"))
    key = lambda r: hashlib.sha256(("test_new:" + r["review_id"]).encode()).hexdigest()
    low = sorted(read("data/auto/reviews.jsonl"), key=key)
    high = []
    for r in read("data/auto/raw_pos.jsonl"):
        text = mask_pii(compose(r))
        high.append({"review_id": review_id(r["product_id"], text), "product_id": r["product_id"], "rating": r["rating"], "text": text})
    high.sort(key=key)
    seen = {normalize(r["text"]) for r in read("data/pasted.jsonl")}
    out, n = [], Counter()
    for p in products:
        for kind, pool in (("low", low), ("high", high)):
            taken = 0
            for r in pool:
                norm = normalize(r["text"])
                if r["product_id"] != p["product_id"] or taken == PER_KIND or norm in seen or len(norm.split()) < 2:
                    continue
                seen.add(norm)
                taken += 1
                out.append({"review_id": r["review_id"], "product_id": p["product_id"], "product_name": p["product_name"],
                            "rating": r["rating"], "text": r["text"], "source": "kaspi_auto", "split": "test_new",
                            "shop_category": p["category"]})
            n[kind, taken] += 1
    (ROOT / "data/split/test_new.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), "utf-8")
    print(len(out), "reviews,", len({r["product_id"] for r in out}), "products,", dict(n), Counter(r["rating"] for r in out))


if __name__ == "__main__":
    main()
