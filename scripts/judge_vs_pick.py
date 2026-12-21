"""Opus scores of the L0 samples against the user's own marks from the pick page (read-only; works on a partial pass)."""
import json
from collections import Counter

import numpy as np

from judge import metrics, read_jsonl, with_ci
from roastlm import neuronlab as nl
from roastlm.config import REPO_ROOT

D = REPO_ROOT / "data"
samples = read_jsonl(D / "neurons/samples.jsonl")
scores = json.loads((D / "neurons/scores.json").read_text("utf-8"))
opus = {(s["review_id"], r.strip()): float(np.mean(p)) for s, q in zip(samples, scores) for r, p in zip(s["replies"], q)}
marks = {r["review_id"]: r["ratings"] for r in read_jsonl(D / "pick/ratings.jsonl")}
groups, by = [], {}
for it in read_jsonl(D / "pick/items.jsonl"):
    m = marks.get(it["review_id"])
    if not m:
        continue
    g = []
    for o in it["options"]:
        if o["key"] not in m:
            continue
        h = m[o["key"]]["funny"]
        by.setdefault(o["condition"], []).append(h)
        s = opus.get((it["review_id"], o["reply"]))
        if o["condition"] == "L0_sample" and s is not None:
            g.append((s, h))
    if g:
        groups.append(g)
print("reviews marked", len(marks), "with scored samples", len(groups))
for c, v in by.items():
    print(f"{c:14s} n={len(v)} mean {np.mean(v):.2f}", dict(sorted(Counter(v).items())))
flat = [x for g in groups for x in g]
print("untied pairs", sum(a[1] != b[1] for g in groups for i, a in enumerate(g) for b in g[i + 1:]), "reviews with a funny one", sum(any(h for _, h in g) for g in groups))
for k, v in with_ci(groups).items():
    print(k, v)
print("random top1", round(np.mean([np.mean([h for _, h in g]) for g in groups]), 3))
for lo, hi in ((0, 2), (2, 4), (4, 5.5), (5.5, 11)):
    v = [h for s, h in flat if lo <= s < hi]
    print(f"opus {lo}-{hi}: n={len(v)} share funny {np.mean([h > 0 for h in v]) if v else 0:.2f}")
