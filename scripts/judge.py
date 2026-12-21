"""Does an LLM judge agree with the human joke ratings?

gemma:   scores the blind inputs with the teacher, one request per review (needs the gateway key).
prepare: writes blind judge inputs (no model names, no ratings) plus the private key.
score:   compares judge scores {"R01": [s1, s2, s3, s4], ...} with the human 0/1/2 ratings.
"""
import argparse
import itertools
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from roastlm.config import REPO_ROOT

DRAWS = 2000
OUT = REPO_ROOT / "data/judge"


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]


def load():
    rated = {r["review_id"]: r["ratings"] for r in read_jsonl(REPO_ROOT / "data/rating/ratings.jsonl")}
    return [{**i, "options": [{**o, "funny": rated[i["review_id"]][o["key"]]["funny"]} for o in i["options"]]}
            for i in read_jsonl(REPO_ROOT / "data/rating/items.jsonl")]


def render(rows, names, with_ratings=False):
    out = []
    for name, r in zip(names, rows):
        out.append(f"{name}\nТовар: {r['product_name']}\nОтзыв: {r['text']}")
        out += [f"  {k}. {o['reply']}" + (f"  [оценка: {o['funny']}]" if with_ratings else "")
                for k, o in enumerate(r["options"], 1)]
        out.append("")
    return "\n".join(out)


def prepare(dest):
    dest, rows, key = Path(dest), load(), {}
    for variant, seed in (("a", 1), ("b", 2)):
        rng = random.Random(seed)
        rs = [{**r, "options": rng.sample(r["options"], len(r["options"]))} for r in rng.sample(rows, len(rows))]
        names = [f"R{i:02d}" for i in range(1, len(rs) + 1)]
        key[variant] = {n: {"review_id": r["review_id"], "keys": [o["key"] for o in r["options"]]}
                        for n, r in zip(names, rs)}
        (dest / f"{variant}.txt").write_text(render(rs, names), "utf-8")
        if variant == "a":  # two folds: examples with ratings from one half, jokes to judge from the other
            half = len(rs) // 2
            for fold, (ex, te) in enumerate(((slice(half), slice(half, None)), (slice(half, None), slice(half)))):
                (dest / f"fold{fold}.txt").write_text(
                    "ПРИМЕРЫ С ОЦЕНКАМИ ЧИТАТЕЛЯ (0 не смешно, 1 нормально, 2 смешно)\n\n"
                    + render(rs[ex], [f"E{i:02d}" for i in range(1, half + 1)], True)
                    + "\nОЦЕНИТЬ\n\n" + render(rs[te], names[te]), "utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "key.json").write_text(json.dumps(key, indent=1), "utf-8")


def parse_scores(raw, n):
    m = re.search(r"\[[^\[\]]*\]", raw)
    try:
        v = json.loads(m.group()) if m else None
    except json.JSONDecodeError:
        v = None
    if not v or len(v) != n or not all(type(x) in (int, float) and 0 <= x <= 10 for x in v):
        raise ValueError(f"bad scores: {raw[:200]}")
    return v


def gemma(env):
    from label import Teacher, read_env, with_retries
    from roastlm.runlog import log_run
    teacher = Teacher(read_env(env))
    system = (REPO_ROOT / "prompts/judge.txt").read_text("utf-8")
    rows = {r["review_id"]: r for r in load()}
    key = json.loads((OUT / "key.json").read_text("utf-8"))
    with log_run("judge", {"model": teacher.model, "variants": sorted(key)}) as run:
        for variant, names in key.items():
            def one(item):
                name, k = item
                r = rows[k["review_id"]]
                by = {o["key"]: o for o in r["options"]}
                user = render([{**r, "options": [by[x] for x in k["keys"]]}], [name]).split("\n", 1)[1]
                return name, with_retries(lambda i: parse_scores(
                    teacher.ask(system, user, 0.0 if i == 0 else 0.3, 60, i), len(k["keys"])))
            with ThreadPoolExecutor(4) as ex:
                res = dict(ex.map(one, names.items()))
            (OUT / f"out_gemma_{variant}.json").write_text(json.dumps(res), "utf-8")
            run.metrics[variant] = len(res)
            print(variant, len(res), flush=True)


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def metrics(groups):
    """groups: one list of (judge score, human score) per review."""
    flat = [x for g in groups for x in g]
    pairs = [(a, b) for g in groups for a, b in itertools.combinations(g, 2) if a[1] != b[1]]
    right = sum(0.5 if a[0] == b[0] else (a[0] > b[0]) == (a[1] > b[1]) for a, b in pairs)
    top = []  # human score of the judge's favourite, ties averaged
    for g in groups:
        best = [h for s, h in g if s == max(x[0] for x in g)]
        top.append(sum(best) / len(best))
    return {"pair_acc": right / len(pairs) if pairs else float("nan"),
            "auc_not0": auc([s for s, h in flat if h > 0], [s for s, h in flat if h == 0]),
            "auc_2": auc([s for s, h in flat if h == 2], [s for s, h in flat if h < 2]),
            "top1": sum(top) / len(top)}


def with_ci(groups):
    rng = random.Random(0)
    boot = [metrics([rng.choice(groups) for _ in groups]) for _ in range(DRAWS)]
    out = {}
    for k, v in metrics(groups).items():
        d = sorted(b[k] for b in boot if b[k] == b[k])
        out[k] = [round(x, 3) for x in (v, d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1])] if d else None  # e.g. no joke rated 2
    return out


def score(files):
    """files: name=variant:path[+variant:path...]; several runs are averaged, folds are joined."""
    rows, key = load(), json.loads((OUT / "key.json").read_text("utf-8"))
    judges = {}
    for spec in files:
        name, parts = spec.split("=", 1)
        got = {}
        for part in parts.split("+"):
            variant, path = part.split(":", 1)
            for n, scores in json.loads(Path(path).read_text("utf-8")).items():
                k = key[variant][n]
                if len(scores) != len(k["keys"]):
                    raise SystemExit(f"{path}: {n} has {len(scores)} scores")
                for o, s in zip(k["keys"], scores):
                    got.setdefault((k["review_id"], o), []).append(float(s))
        judges[name] = {k: sum(v) / len(v) for k, v in got.items()}
    ids = [(r["review_id"], o["key"]) for r in rows for o in r["options"]]
    opts = {(r["review_id"], o["key"]): o for r in rows for o in r["options"]}
    judges["base: always Qwen"] = {i: float(opts[i]["condition"] == "Qwen") for i in ids}
    judges["base: shorter"] = {i: -len(opts[i]["reply"]) for i in ids}
    judges["base: longer"] = {i: len(opts[i]["reply"]) for i in ids}
    res = {}
    for name, j in judges.items():
        missing = [i for i in ids if i not in j]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} jokes without a score")
        res[name] = with_ci([[(j[r["review_id"], o["key"]], o["funny"]) for o in r["options"]] for r in rows])
        by = {}
        for i in ids:
            by.setdefault(opts[i]["condition"], []).append(j[i])
        res[name]["by_model"] = {c: round(sum(v) / len(v), 2) for c, v in sorted(by.items())}
    n_pairs = sum(a["funny"] != b["funny"] for r in rows for a, b in itertools.combinations(r["options"], 2))
    res["_info"] = {"jokes": len(ids), "pairs": n_pairs, "random_top1": round(sum(opts[i]["funny"] for i in ids) / len(ids), 3),
                    "best_possible_top1": round(sum(max(o["funny"] for o in r["options"]) for r in rows) / len(rows), 3)}
    (OUT / "report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", "utf-8")
    for name, m in res.items():
        print(name, json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").add_argument("dest")
    sub.add_parser("score").add_argument("files", nargs="*")
    sub.add_parser("gemma").add_argument("--env", default="~/cpt/token.env")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.dest)
    elif a.cmd == "gemma":
        gemma(a.env)
    else:
        score(a.files)
