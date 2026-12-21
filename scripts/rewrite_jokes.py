"""Replace weak training jokes on Russian complaints with the best of several candidates, picked by a blind LLM judge.

prepare: builds the candidates of every target (current unrated jokes, new jokes, jokes a human rated 1) and writes blind judge
         inputs in two shuffled variants, three parts each, plus the private key.
select:  averages the judge scores from data/rewrite/judge/out_{variant}{part}_{judge}.json and keeps the best joke per review.
build:   writes data/dataset_rewrite: probe jokes rated 2 and the selected jokes go into the curated train set, val is copied.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from judge import render  # noqa: E402
from roastlm.collect import normalize  # noqa: E402

VARIANTS = (("a", 1), ("b", 2))
PARTS = 3


def read(p):
    return [json.loads(x) for x in Path(p).read_text("utf-8").splitlines() if x.strip()]


def write(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def candidates(target, new_replies):
    pool = [(r, "current") for r in target["unrated_current"]] + [(r, "new") for r in new_replies]
    pool += [(r["reply"], "rated1") for r in target["rated"] if r["funny"] == 1]
    seen, out = set(), []
    for reply, source in pool:
        n = normalize(reply)
        if reply.strip() and n not in seen:
            seen.add(n)
            out.append((reply, source))
    return out


def pick(cands, scores_by_reply):
    scored = [{"reply": r, "score": sum(scores_by_reply[r]) / len(scores_by_reply[r]), "source": s} for r, s in cands]
    ranked = sorted(scored, key=lambda c: -c["score"])
    best = ranked[0]
    return {"reply": best["reply"], "score": round(best["score"], 2), "source": best["source"],
            "candidates": [{**c, "score": round(c["score"], 2)} for c in ranked]}


def load_candidates(data):
    targets = read(data / "rewrite/targets.jsonl")
    new = {r["review_id"]: r["replies"] for r in read(data / "rewrite/new.jsonl")}
    ids = [t["review_id"] for t in targets]
    if set(new) != set(ids):
        raise SystemExit(f"new.jsonl ids differ from targets: {len(set(new) ^ set(ids))} ids not shared")
    cands = {t["review_id"]: candidates(t, new[t["review_id"]]) for t in targets}
    short = [i for i, c in cands.items() if len(c) < 2]
    if short:
        raise SystemExit(f"fewer than 2 candidates: {short}")
    return targets, cands


def prepare(data=ROOT / "data"):
    data = Path(data)
    targets, cands = load_candidates(data)
    out = data / "rewrite/judge"
    out.mkdir(parents=True, exist_ok=True)
    key = {}
    for variant, seed in VARIANTS:
        rng = random.Random(seed)
        order = rng.sample(targets, len(targets))
        rows = []
        for t in order:
            replies = [r for r, _ in cands[t["review_id"]]]
            rows.append({**t, "options": [{"reply": r} for r in rng.sample(replies, len(replies))]})
        names = [f"R{i:03d}" for i in range(1, len(rows) + 1)]
        key[variant] = {n: {"review_id": r["review_id"], "replies": [o["reply"] for o in r["options"]]}
                        for n, r in zip(names, rows)}
        size = ceil(len(rows) / PARTS)
        for part in range(PARTS):
            sl = slice(part * size, (part + 1) * size)
            (out / f"{variant}{part + 1}.txt").write_text(render(rows[sl], names[sl]), "utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), "utf-8")
    print(f"{len(targets)} reviews, {sum(len(c) for c in cands.values())} candidates")


def read_scores(path, names):
    raw = json.loads(Path(path).read_text("utf-8"))
    for name, scores in raw.items():
        if name not in names:
            raise SystemExit(f"{path}: unknown review {name}")
        if not isinstance(scores, list) or len(scores) != len(names[name]["replies"]):
            raise SystemExit(f"{path}: {name} needs {len(names[name]['replies'])} scores")
        if not all(type(s) in (int, float) and 0 <= s <= 10 for s in scores):
            raise SystemExit(f"{path}: {name} has scores outside 0..10")
    return raw


def select(data=ROOT / "data"):
    data = Path(data)
    _, cands = load_candidates(data)
    judge_dir = data / "rewrite/judge"
    key = json.loads((judge_dir / "key.json").read_text("utf-8"))
    scores = defaultdict(lambda: defaultdict(list))
    scored = defaultdict(set)
    for path in sorted(judge_dir.glob("out_*.json")):
        variant = path.name[len("out_")]
        if variant not in key:
            raise SystemExit(f"{path.name}: unknown variant {variant}")
        for name, vals in read_scores(path, key[variant]).items():
            k = key[variant][name]
            scored[variant].add(name)
            for reply, s in zip(k["replies"], vals):
                scores[k["review_id"]][reply].append(float(s))
    for variant in scored:
        missing = sorted(set(key[variant]) - scored[variant])
        if missing:
            raise SystemExit(f"variant {variant}: no scores for {missing[:5]} ({len(missing)} in all)")
    if not scored:
        raise SystemExit("no out_*.json files")
    selected = [{"review_id": rid, **pick(c, scores[rid])} for rid, c in cands.items()]
    write(data / "rewrite/selected.jsonl", selected)
    by = defaultdict(list)
    for s in selected:
        by[s["source"]].append(s["score"])
    for source, v in sorted(by.items()):
        print(f"{source}: {len(v)} winners, mean score {sum(v) / len(v):.2f}")


def apply(row, probe_approved, selected):
    what = "unchanged"
    if probe_approved:
        row = {**row, "reply": probe_approved[0], "reply_variants": probe_approved[1:], "reply_author": "claude"}
        what = "probe_approved"
    if selected:
        assert what == "unchanged", f"{row['review_id']}: joke rated 2 and selected"
        row = {**row, "reply": selected["reply"], "reply_variants": [], "reply_author": "claude"}
        what = "selected"
    return row, what


def build(data=ROOT / "data"):
    data = Path(data)
    items = {i["review_id"]: i for i in read(data / "probe_seller/items.jsonl")}
    approved = {}
    for r in read(data / "probe_seller/ratings.jsonl"):
        approved[r["review_id"]] = [o["reply"] for o in items[r["review_id"]]["options"]
                                    if r["ratings"][o["key"]]["funny"] == 2]
    selected = {s["review_id"]: s for s in read(data / "rewrite/selected.jsonl")}
    n, out, jokes = Counter(), [], 0
    for row in read(data / "dataset_curated/train.jsonl"):
        row, what = apply(row, approved.get(row["review_id"]), selected.get(row["review_id"]))
        n[what] += 1
        jokes += row["is_complaint"] and row["language"] == "ru" and 1 + len(row.get("reply_variants", []))
        out.append(row)
    dest = data / "dataset_rewrite"
    dest.mkdir(exist_ok=True)
    write(dest / "train.jsonl", out)
    (dest / "val.jsonl").write_bytes((data / "dataset_curated/val.jsonl").read_bytes())
    print(dict(n), "jokes on Russian complaints:", jokes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "select", "build"):
        sub.add_parser(name)
    {"prepare": prepare, "select": select, "build": build}[ap.parse_args().cmd]()
