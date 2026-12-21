"""Report on the blind joke ratings: per condition and paired comparisons. Stdlib plus roastlm.collect.normalize."""
import argparse
import itertools
import json
import random
from pathlib import Path

from roastlm.collect import normalize
from roastlm.config import REPO_ROOT

DRAWS = 2000
SEED = 0


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]


def train_replies(path):
    """Normalised replies found in train.jsonl: a 'reply' field, or one inside a dict field such as gold/pred/target,
    or the text of assistant messages."""
    out = set()

    def add(v):
        if isinstance(v, str) and v.strip():
            out.add(normalize(v))

    for row in _read_jsonl(path):
        add(row.get("reply"))
        for v in row.values():
            if isinstance(v, dict):
                add(v.get("reply"))
        for m in row.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "assistant":
                add(m.get("content"))
    return out


def _interval(draws):
    draws = sorted(draws)
    return [round(draws[int(0.025 * len(draws))], 4), round(draws[int(0.975 * len(draws)) - 1], 4)]


def report(items_path, ratings_path, train_path=None, partial=False, out_path=None, draws=DRAWS, seed=SEED):
    items = {i["review_id"]: i for i in _read_jsonl(items_path)}
    rated = {r["review_id"]: r["ratings"] for r in _read_jsonl(ratings_path) if r["review_id"] in items}
    missing = [i for i in items if i not in rated]
    if missing and not partial:
        raise SystemExit(f"Не оценено {len(missing)} из {len(items)} отзывов; используйте --partial, чтобы продолжить.")
    ids = [i for i in items if i in rated]
    if not ids:
        raise SystemExit("Нет оценок.")
    conds = sorted({o["condition"] for i in ids for o in items[i]["options"]})
    funny = {c: [] for c in conds}
    insult = {c: 0 for c in conds}
    replies = {c: [] for c in conds}
    for i in ids:
        for o in items[i]["options"]:
            r = rated[i][o["key"]]
            funny[o["condition"]].append(r["funny"])
            insult[o["condition"]] += bool(r["insult"])
            replies[o["condition"]].append(o["reply"])
    # one value per review per condition (each review holds every condition once)
    n = len(ids)
    rng = random.Random(seed)
    boot = [[rng.randrange(n) for _ in range(n)] for _ in range(draws)]
    mean = lambda xs: sum(xs) / len(xs)
    train = train_replies(train_path) if train_path and Path(train_path).exists() else None
    res = {"n_reviews": n, "partial": bool(missing), "conditions": {}, "pairs": {}}
    for c in conds:
        v = funny[c]
        res["conditions"][c] = {
            "n": len(v), "mean_funny": round(mean(v), 4),
            "share": {str(s): round(v.count(s) / len(v), 4) for s in (0, 1, 2)},
            "insults": insult[c],
            "ci95": _interval([mean([v[j] for j in b]) for b in boot]),
            "verbatim_in_train": None if train is None else sum(normalize(r) in train for r in replies[c]),
        }
    for a, b in itertools.combinations(conds, 2):
        d = [x - y for x, y in zip(funny[a], funny[b])]
        res["pairs"][f"{a} - {b}"] = {"mean_diff": round(mean(d), 4), "ci95": _interval([mean([d[j] for j in bt]) for bt in boot])}
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return res


def show(res):
    print(f"Отзывов: {res['n_reviews']}" + (" (частично)" if res["partial"] else ""))
    for c, s in res["conditions"].items():
        sh = s["share"]
        tr = "" if s["verbatim_in_train"] is None else f", дословно в train: {s['verbatim_in_train']}"
        print(f"{c}: n={s['n']} среднее={s['mean_funny']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] "
              f"0/1/2 = {sh['0']:.2f}/{sh['1']:.2f}/{sh['2']:.2f}, оскорбляет: {s['insults']}{tr}")
    for k, p in res["pairs"].items():
        print(f"{k}: разница {p['mean_diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]")


def _path(p):
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/rating/items.jsonl")
    ap.add_argument("--ratings", default="data/rating/ratings.jsonl")
    ap.add_argument("--train", default="data/dataset_full/train.jsonl")
    ap.add_argument("--out", default="data/rating/report.json")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    show(report(_path(a.items), _path(a.ratings), _path(a.train), a.partial, _path(a.out)))
