"""Seller-voice jokes for the automatically collected reviews: pick the reviews, split into batches, merge the results.

select: 1000 Russian reviews with ratings 1-2 from data/auto/reviews.jsonl, round-robin over categories in hash order,
        at most 3 per product, without the 50 probe reviews and without reviews about harm to health; writes
        data/jokes_auto/in/batch_NN.jsonl (50 reviews each).
merge:  checks data/jokes_auto/out/batch_NN.jsonl (written by the joke writers: two different replies or a skip reason
        per review) and writes data/jokes_auto/jokes.jsonl.
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from roastlm.collect import normalize

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data/jokes_auto"
N, BATCH, PER_PRODUCT, MAX_CHARS = 1000, 50, 3, 300
KAZAKH = re.compile(r"[әіңғүұқөһ]")
HARM = re.compile(r"аллерг|отрав|ожог|обожг|раздраж|сыпь|больниц|врач|кров|умер|травм|порез|рвот|понос|температур|задых|пожар|загорел")
INTIMATE = re.compile(r"презерватив|лубрикант|вибратор|беременност", re.I)


def read(p):
    return [json.loads(x) for x in Path(p).read_text("utf-8").splitlines() if x.strip()]


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def select():
    if (DIR / "in").exists():
        raise SystemExit(f"{DIR / 'in'} already exists")
    probe = {r["review_id"] for r in read(ROOT / "data/probe_auto/jokes.jsonl")}
    key = lambda r: hashlib.sha256(("jokes_auto:" + r["review_id"]).encode()).hexdigest()
    by, per_product = defaultdict(list), Counter()
    for r in sorted(read(ROOT / "data/auto/reviews.jsonl"), key=key):
        low = r["text"].lower()
        if (r["rating"] > 2 or r["review_id"] in probe or len(r["text"]) > MAX_CHARS or KAZAKH.search(low)
                or HARM.search(low) or INTIMATE.search(r["product_name"]) or per_product[r["product_id"]] >= PER_PRODUCT):
            continue
        per_product[r["product_id"]] += 1
        by[r["category"]].append(r)
    picked, depth = [], 0
    while len(picked) < N and any(len(v) > depth for v in by.values()):
        picked += [v[depth] for _, v in sorted(by.items()) if len(v) > depth]
        depth += 1
    picked = sorted(picked[:N], key=key)  # mixed categories in every batch
    for i in range(0, len(picked), BATCH):
        write(DIR / "in" / f"batch_{i // BATCH:02d}.jsonl",
              [{k: r[k] for k in ("review_id", "product_name", "text")} for r in picked[i:i + BATCH]])
    print(len(picked), "reviews,", len({r["product_id"] for r in picked}), "products; per category:",
          sorted(Counter(r["category"] for r in picked).values()))


def merge():
    out, skipped, problems = [], [], []
    # flagged.jsonl: reviews dropped by hand after reading the writers' reports (same shape as a skip line)
    flagged = {r["review_id"]: r for r in read(DIR / "flagged.jsonl")} if (DIR / "flagged.jsonl").exists() else {}
    for src in sorted((DIR / "in").glob("batch_*.jsonl")):
        res = DIR / "out" / src.name
        if not res.exists():
            problems.append(f"{src.name}: no result")
            continue
        got = {r["review_id"]: r for r in read(res)}
        for r in read(src):
            g = flagged.get(r["review_id"]) or got.get(r["review_id"])
            reps = [t.strip() for t in (g or {}).get("replies", []) if isinstance(t, str) and t.strip()]
            if g and g.get("skip"):
                skipped.append({"review_id": r["review_id"], "skip": g["skip"]})
            elif len(reps) == 2 and normalize(reps[0]) != normalize(reps[1]):
                out.append({"review_id": r["review_id"], "replies": reps})
            else:
                problems.append(f"{src.name}: {r['review_id']} bad or missing")
    write(DIR / "jokes.jsonl", out)
    write(DIR / "skipped.jsonl", skipped)
    print(len(out), "reviews with jokes,", len(skipped), "skipped,", len(problems), "problems")
    print("\n".join(problems[:40]))


if __name__ == "__main__":
    {"select": select, "merge": merge}[sys.argv[1]]()
