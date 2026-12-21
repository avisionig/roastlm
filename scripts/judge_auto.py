"""Blind LLM-judge comparison of the jokes of several fine-tuned variants.

prepare: writes blind sheets (no variant names, identical jokes merged) plus the private key.
score:   merges the judges' scores {"R001": [s1, s2, ...], ...} from out_<pass>_<chunk>.json into a per-variant table.
"""
import json
import random
import re
import sys
from pathlib import Path

from roastlm.collect import normalize
from roastlm.config import REPO_ROOT

NAMES = ["L0full_r16_s0", "L0rw_r16_s0", "L0rwauto_r16_s0", "L0rwauto_e2_r16_s0", "L0rwsel_r16_s0",
         "L0rwobs_r16_s0", "L0stage_rw_r16_s0", "L0anek_rwauto_r16_s0"]
CONTROL = NAMES[0]
DIR = REPO_ROOT / "data/judge_auto"
CHUNK = 35
MIN_JOKING = 6
KAZAKH = re.compile(r"[әіңғүұқөһ]")
DRAWS = 2000


def read(p):
    return [json.loads(x) for x in (REPO_ROOT / p).read_text("utf-8").splitlines() if x.strip()]


def joke(pred):
    if not isinstance(pred, dict) or pred.get("is_complaint") is not True:
        return None
    reply = pred.get("reply")
    return reply.strip() or None if isinstance(reply, str) else None


def collect(val_gens, fresh_gens, val_rows, fresh_rows):
    val_by = {n: {r["review_id"]: r for r in rows} for n, rows in val_gens.items()}
    fresh_by = {n: {r["review_id"]: r for r in rows} for n, rows in fresh_gens.items()}

    def jokes_of(by, rid):
        return {n: joke(by.get(n, {}).get(rid, {}).get("pred")) for n in NAMES}

    items = []
    for row in val_rows:
        rid = row["review_id"]
        gold = next((by[rid].get("gold") for by in val_by.values() if rid in by), None) or {}
        if gold.get("is_complaint") is True and gold.get("language") == "ru":
            items.append({"review_id": rid, "subset": "val", "product_name": row.get("product_name"),
                          "text": row["text"], "jokes": jokes_of(val_by, rid)})
    for row in fresh_rows:
        rid = row["review_id"]
        if KAZAKH.search(row["text"].lower()):
            continue
        jokes = jokes_of(fresh_by, rid)
        if sum(j is not None for j in jokes.values()) >= MIN_JOKING:
            items.append({"review_id": rid, "subset": row.get("subset", "fresh"), "product_name": row.get("product_name"),
                          "text": row["text"], "jokes": jokes})
    return items


def sheets(items, seed=0):
    texts, key = [], {}
    for item in items:
        distinct = {}
        for j in item["jokes"].values():
            if j is not None:
                distinct.setdefault(normalize(j), j)
        if not distinct:
            continue
        replies = list(distinct.values())
        random.Random(f"{seed}:{item['review_id']}").shuffle(replies)
        index = {normalize(r): i for i, r in enumerate(replies)}
        code = f"R{len(key) + 1:03d}"
        key[code] = {"review_id": item["review_id"], "subset": item["subset"], "replies": replies,
                     "by_name": {n: None if j is None else index[normalize(j)] for n, j in item["jokes"].items()}}
        text = (item["text"] or "").replace("\n", " / ")
        lines = [code, f"Товар: {item['product_name'] or 'не указан'}", f"Отзыв: {text}"]
        lines += [f"  {i}. {r}" for i, r in enumerate(replies, 1)]
        texts.append("\n".join(lines) + "\n")
    chunks = ["\n".join(texts[i:i + CHUNK]) for i in range(0, len(texts), CHUNK)]
    return chunks, key


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def table(key, judged):
    scored = {}
    for code, entry in key.items():
        if all(code in p and len(p[code]) == len(entry["replies"]) for p in judged):
            scored[code] = [mean([float(p[code][i]) for p in judged]) for i in range(len(entry["replies"]))]
    codes = list(scored) if judged else []

    def per_review(name):
        out = []
        for c in codes:
            i = key[c]["by_name"].get(name)
            out.append(0.0 if i is None else scored[c][i])
        return out

    subsets = [key[c]["subset"] for c in codes]
    control = per_review(CONTROL)
    result = {}
    for name in NAMES:
        s = per_review(name)
        none = [key[c]["by_name"].get(name) is None for c in codes]
        d = [a - b for a, b in zip(s, control)]
        if name == CONTROL or not d:
            diff, ci = 0.0, [0.0, 0.0]
        else:
            rng = random.Random(0)
            boot = sorted(mean([rng.choice(d) for _ in d]) for _ in range(DRAWS))
            diff, ci = mean(d), [boot[int(0.025 * DRAWS)], boot[int(0.975 * DRAWS) - 1]]
        result[name] = {
            "mean": mean(s),
            "share_ok": mean([x >= 4 for x in s]),
            "share_good": mean([x >= 7 for x in s]),
            "no_joke": mean(none),
            "val_mean": mean([x for x, u in zip(s, subsets) if u == "val"]),
            "fresh_mean": mean([x for x, u in zip(s, subsets) if u == "fresh"]),
            "new_mean": mean([x for x, u in zip(s, subsets) if u == "new"]),
            "diff": diff,
            "ci": ci,
        }
    for m in result.values():
        for k, v in m.items():
            m[k] = [round(x, 3) for x in v] if isinstance(v, list) else round(v, 3)
    return {"n_reviews": len(codes), "by_name": result}


def prepare():
    if (DIR / "key.json").exists():
        raise SystemExit(f"{DIR / 'key.json'} exists, refusing to overwrite")
    val_gens = {n: read(f"runs/gen/{n}/val.jsonl") for n in NAMES}
    # "new": held-out reviews from the automatically collected categories (rows carry subset "new")
    fresh_gens = {n: read(f"runs/gen/{n}/fresh.jsonl") + read(f"runs/gen/{n}/new.jsonl") for n in NAMES}
    items = collect(val_gens, fresh_gens, read("data/dataset/val.jsonl"),
                    read("data/split/unused.jsonl") + read("data/auto/holdout.jsonl"))
    chunks, key = sheets(items)
    DIR.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(chunks):
        (DIR / f"sheet_{i}.txt").write_text(c, "utf-8")
    (DIR / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), "utf-8")
    subsets = [e["subset"] for e in key.values()]
    print(f"val {subsets.count('val')}, fresh {subsets.count('fresh')}, new {subsets.count('new')}, chunks {len(chunks)}, "
          f"replies to judge {sum(len(e['replies']) for e in key.values())}")


def score():
    key = json.loads((DIR / "key.json").read_text("utf-8"))
    passes = {}
    for f in sorted(DIR.glob("out_*.json")):
        name = f.stem[len("out_"):].rsplit("_", 1)[0]
        passes.setdefault(name, {}).update(json.loads(f.read_text("utf-8")))
    res = table(key, list(passes.values()))
    res["n_passes"] = len(passes)
    (DIR / "report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"passes {len(passes)}, reviews {res['n_reviews']}")
    for name, m in sorted(res["by_name"].items(), key=lambda kv: -kv[1]["mean"]):
        print(f"{name} mean {m['mean']} ok {m['share_ok']} good {m['share_good']} no_joke {m['no_joke']} "
              f"val {m['val_mean']} fresh {m['fresh_mean']} new {m['new_mean']} diff {m['diff']} [{m['ci'][0]}, {m['ci'][1]}]")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
    elif cmd == "score":
        score()
    else:
        raise SystemExit("usage: judge_auto.py prepare|score")


if __name__ == "__main__":
    main()
