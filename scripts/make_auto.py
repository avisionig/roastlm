"""Clean data/auto/raw.jsonl into data/auto/reviews.jsonl: low ratings only, no PII, no duplicates, no products from pasted.jsonl."""
import json
from collections import Counter
from pathlib import Path

from roastlm.auto import clean, drop_similar

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return [json.loads(x) for x in (ROOT / p).read_text("utf-8").splitlines() if x.strip()]


def main():
    pasted = read("data/pasted.jsonl")
    rows, n = clean(read("data/auto/raw.jsonl"), [r["text"] for r in pasted], {r["product_id"] for r in pasted})
    rows, similar = drop_similar(rows)
    out = ROOT / "data/auto/reviews.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    print(dict(n), "similar:", similar)
    print(len(rows), "rows,", len({r["product_id"] for r in rows}), "products")
    for cat, k in Counter(r["category"] for r in rows).most_common():
        print(f"{k:6d}  {cat}")


if __name__ == "__main__":
    main()
