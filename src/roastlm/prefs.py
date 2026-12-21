"""Pairs "this joke is funnier than that one" from the marks of scripts/pick.py."""
import hashlib
import random


def make_pairs(items, ratings, rows, per_review=4, seed=0):
    """Every pair: review row, chosen and rejected reply, and kind ("taught" or "sample": where the rejected one is from).

    Scores are 0, 1, 2; the user's own joke counts as 3. Half of the pairs reject the model's own samples if there are any,
    and the best jokes are used first. rows: {review_id: training row with the gold labels}.
    """
    out = []
    for it in items:
        rate = ratings.get(it["review_id"])
        if rate is None:
            continue
        rng = random.Random(f"{seed}:{it['review_id']}")
        jokes = [(rate["ratings"][o["key"]]["funny"], o["reply"], "sample" if o["condition"] == "L0_sample" else "taught")
                 for o in it["options"]]
        if rate.get("own"):
            jokes.append((3, rate["own"], "own"))
        picked = []
        for kind in ("sample", "taught"):
            cand = [(c, r) for c in jokes for r in jokes if c[0] > r[0] and r[2] == kind and c[0] >= 2]
            rng.shuffle(cand)
            cand.sort(key=lambda p: p[0][0] - p[1][0], reverse=True)  # clearest differences first
            picked.append(cand)
        sample, taught = picked
        n = min(len(sample), max(per_review // 2, per_review - len(taught)))
        for c, r in sample[:n] + taught[:per_review - n]:
            out.append({"row": rows[it["review_id"]], "chosen": c[1], "rejected": r[1], "kind": r[2], "chosen_kind": c[2]})
    return out


def is_held(review_id, share=0.15):
    return int(hashlib.sha256(("prefs:" + review_id).encode()).hexdigest(), 16) % 1000 < share * 1000
