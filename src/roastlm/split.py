"""Product-aware split. Unseen products go to test only; seen ones give 4/3/3 train/val/test + reserve to train."""
import hashlib
from difflib import SequenceMatcher

from roastlm.collect import normalize, select

N_UNSEEN = 10
# Slots for the 10 selected reviews, negatives first: 5 low -> 2 test, 1 val, 2 train; 5 high -> 1, 2, 2.
# Every second product swaps val and test, so both parts get the same rating balance.
PATTERN = ("test_seen", "val", "train", "test_seen", "train", "val", "test_seen", "train", "val", "train")
SWAP = {"test_seen": "val", "val": "test_seen", "train": "train"}


def _h(seed, s):
    return hashlib.sha256(f"split:{seed}:{s}".encode()).hexdigest()


def similar(a, b, threshold=0.9):
    a, b = normalize(a).replace("ё", "е"), normalize(b).replace("ё", "е")
    m = SequenceMatcher(None, a, b, autojunk=False)
    return m.real_quick_ratio() >= threshold and m.quick_ratio() >= threshold and m.ratio() >= threshold


def make_split(reviews, n_unseen=N_UNSEEN, seed=0, train_only=frozenset()):
    """Returns (rows with a "split" field, unused rows with a "reason" field)."""
    by = {}
    for r in reviews:
        by.setdefault(r["product_id"], []).append(r)
    eligible = sorted((p for p in by if p not in train_only), key=lambda p: _h(seed, p))
    unseen, seen = eligible[:n_unseen], eligible[n_unseen:]
    rows, unused = [], []
    for pid in by:
        if pid in train_only:
            rows += [{**r, "split": "train"} for r in by[pid]]
    for i, pid in enumerate(unseen + seen):
        chosen = select(by[pid])
        ids = {r["review_id"] for r in chosen}
        reserve = [r for r in by[pid] if r["review_id"] not in ids]
        if pid in unseen:
            rows += [{**r, "split": "test_unseen"} for r in chosen]
            unused += [{**r, "reason": "reserve of an unseen product"} for r in reserve]
            continue
        chosen.sort(key=lambda r: (r["rating"] >= 4, _h(seed, r["review_id"])))
        for r, slot in zip(chosen, PATTERN):
            rows.append({**r, "split": SWAP[slot] if i % 2 else slot})
        rows += [{**r, "split": "train"} for r in reserve]
    held_out = [r for r in rows if r["split"] != "train"]
    kept = []
    for r in rows:
        if r["split"] == "train" and any(similar(r["text"], h["text"]) for h in held_out):
            unused.append({**{k: v for k, v in r.items() if k != "split"}, "reason": "near-duplicate of val/test"})
        else:
            kept.append(r)
    return kept, unused
