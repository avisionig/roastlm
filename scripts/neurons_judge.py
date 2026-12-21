"""Blind judging of several models on val: prep mixes the replies of all configs per review, score compares them.
gen: takes the replies from runs/gen/<name>/val.jsonl (label=name); the model to compare with must be labelled base."""
import argparse
import json
from pathlib import Path

import numpy as np

from roastlm import neuronlab as nl
from roastlm.config import REPO_ROOT

OUT = REPO_ROOT / "data/neurons"


def read(configs):
    return {c: json.loads((OUT / "edit" / f"{c}.json").read_text("utf-8")) for c in configs}


def gen(pairs):
    """Replies of evaluated models to the Russian val complaints, in the format of scripts/neurons_edit.py."""
    val = [json.loads(x) for x in (REPO_ROOT / "data/dataset_plus/val.jsonl").open(encoding="utf-8")]
    ids = [r["review_id"] for r in val if r["is_complaint"] and r["language"] == "ru"]
    (OUT / "edit").mkdir(parents=True, exist_ok=True)
    for p in pairs:
        label, name = p.split("=", 1)
        got = {r["review_id"]: r["pred"] for r in map(json.loads, (REPO_ROOT / "runs/gen" / name / "val.jsonl").open(encoding="utf-8"))}
        replies = [[(got[i] or {}).get("reply")] for i in ids]
        (OUT / "edit" / f"{label}.json").write_text(json.dumps({"config": label, "gen": name, "review_ids": ids, "replies": replies}, ensure_ascii=False), "utf-8")
        print(label, name, "without a reply:", sum(r[0] is None for r in replies))


def prep(configs, dest, batch):
    runs = read(configs)
    rows = {r["review_id"]: r for r in map(json.loads, (REPO_ROOT / "data/dataset_plus/val.jsonl").open(encoding="utf-8"))}
    samples = []
    for i, rid in enumerate(runs[configs[0]]["review_ids"]):
        assert all(d["review_ids"][i] == rid for d in runs.values())
        replies = sorted({x for d in runs.values() for x in d["replies"][i] if x})
        samples.append({"review_id": rid, "product_name": rows[rid]["product_name"], "text": rows[rid]["text"], "replies": replies})
    texts, key = nl.judge_prep(samples, batch)
    Path(dest).mkdir(parents=True, exist_ok=True)
    for f, t in texts.items():
        (Path(dest) / f"{f}.txt").write_text(t, "utf-8")
    (OUT / "edit_key.json").write_text(json.dumps({"configs": configs, "samples": samples, "key": key}, ensure_ascii=False), "utf-8")
    print(len(texts), "files", sum(len(s["replies"]) for s in samples), "distinct replies")


def score(src):
    k = json.loads((OUT / "edit_key.json").read_text("utf-8"))
    outs = {f: json.loads((Path(src) / f"out_{f}.json").read_text("utf-8")) for f in k["key"]}
    sc = nl.judge_join(k["key"], outs, [len(s["replies"]) for s in k["samples"]])
    of = [{r: float(np.mean(p)) for r, p in zip(s["replies"], q)} for s, q in zip(k["samples"], sc)]
    print("agreement between the two passes", [round(x, 3) for x in nl.pair_agreement(sc)])
    # no closing quote = no joke = 0
    val = {c: np.array([[of[i].get(x, 0.0) if x else 0.0 for x in r] for i, r in enumerate(d["replies"])]) for c, d in read(k["configs"]).items()}
    idx = np.random.default_rng(0).integers(0, len(of), (5000, len(of)))
    ci = lambda v: "[%+.2f, %+.2f]" % tuple(np.percentile(v[idx].mean(1), [2.5, 97.5]))
    res = {}
    for c, v in val.items():
        d = v - val["base"]
        res[c] = {"mean": v.mean(), "greedy": v[:, 0].mean(), "share_ge5": (v >= 5).mean(), "diff": d.mean(), "diff_greedy": d[:, 0].mean()}
        print(f"{c:12s} all {v.mean():.2f} greedy {v[:, 0].mean():.2f} share>=5 {(v >= 5).mean():.2f} share<3 {(v < 3).mean():.2f} | "
              f"vs base: all {d.mean():+.2f} {ci(d.mean(1))} greedy {d[:, 0].mean():+.2f} {ci(d[:, 0])}")
    (OUT / "edit_scores.json").write_text(json.dumps(res, indent=1), "utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/neurons")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("dest")
    p.add_argument("configs", nargs="+")
    p.add_argument("--batch", type=int, default=17)
    sub.add_parser("score").add_argument("src")
    sub.add_parser("gen").add_argument("pairs", nargs="+")
    a = ap.parse_args()
    OUT = REPO_ROOT / a.dir
    if a.cmd == "prep":
        prep(a.configs, a.dest, a.batch)
    elif a.cmd == "gen":
        gen(a.pairs)
    else:
        score(a.src)
