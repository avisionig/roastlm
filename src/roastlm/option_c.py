"""Option C metrics from saved test predictions: exact-match per field, unsupported claims, paired bootstrap. Pure Python."""
import random
from statistics import mean

CHECKED = ("is_complaint", "language", "category", "target")


def field_matches(gold, pred):
    """Four bools: is_complaint, language, set(category), set(target) equal. pred None -> all False."""
    if pred is None:
        return {k: False for k in CHECKED}
    return {
        "is_complaint": gold["is_complaint"] == pred["is_complaint"],
        "language": gold["language"] == pred["language"],
        "category": set(gold["category"]) == set(pred["category"]),
        "target": set(gold["target"]) == set(pred["target"]),
    }


def row_score(gold, pred):
    return mean(field_matches(gold, pred).values())


def is_unsupported(gold, pred):
    """Pred asserts a category or target class that gold does not have."""
    if pred is None:
        return False
    return bool(set(pred["category"]) - set(gold["category"]) or set(pred["target"]) - set(gold["target"]))


def _mean(xs):
    return mean(xs) if xs else float("nan")


def metrics(records):
    ms = [field_matches(r["gold"], r["pred"]) for r in records]
    scores = [mean(m.values()) for m in ms]
    complaints = [r for r in records if r["gold"]["is_complaint"]]
    by_language = {}
    for lang in ("ru", "kk"):
        sel = [s for r, s in zip(records, scores) if r["gold"]["language"] == lang]
        by_language[lang] = {"n": len(sel), "mean_em": _mean(sel)}
    return {
        "n": len(records),
        "valid_json": _mean([r["pred"] is not None for r in records]),
        "em_is_complaint": _mean([m["is_complaint"] for m in ms]),
        "em_category": _mean([m["category"] for m in ms]),
        "em_target": _mean([m["target"] for m in ms]),
        "em_language": _mean([m["language"] for m in ms]),
        "mean_em": _mean(scores),
        "unsupported_claim_rate": _mean([is_unsupported(r["gold"], r["pred"]) for r in complaints]),
        "n_gold_complaints": len(complaints),
        "by_language": by_language,
    }


def align(*record_lists):
    """Sort each list by review_id; raise if the id sets differ."""
    ids = [sorted(r["review_id"] for r in recs) for recs in record_lists]
    if any(i != ids[0] for i in ids[1:]):
        raise ValueError("review_id sets differ between models")
    return [sorted(recs, key=lambda r: r["review_id"]) for recs in record_lists]


def row_scores(records):
    return [row_score(r["gold"], r["pred"]) for r in records]


def paired_bootstrap(scores_a, scores_b, n_boot=10000, seed=0):
    """Mean difference a-b with 95% percentile CI; the same resampled indices are used for both."""
    if len(scores_a) != len(scores_b):
        raise ValueError("score lists differ in length")
    n = len(scores_a)
    d = [a - b for a, b in zip(scores_a, scores_b)]
    rng = random.Random(seed)
    diffs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[min(n_boot - 1, int(0.975 * n_boot))]
    return {"diff": sum(d) / n, "lo": lo, "hi": hi}
