"""Cleaning of automatically collected low-rated reviews. Pure functions, no I/O."""
from collections import Counter
from difflib import SequenceMatcher

from roastlm.collect import mask_pii, normalize, review_id


def compose(row) -> str:
    parts = [" ".join((row.get(k) or "").split()) for k in ("text", "plus", "minus")]
    labels = ("", "Достоинства: ", "Недостатки: ")
    return "\n".join(label + p for label, p in zip(labels, parts) if p)


def clean(raw_rows, known_texts=(), skip_products=()):
    n, out = Counter(), []
    seen = {normalize(t) for t in known_texts}
    for row in raw_rows:
        if row["product_id"] in skip_products:
            n["known_product"] += 1
        elif row["rating"] > 3:
            n["high_rating"] += 1
        elif len(normalize((row.get("minus") or "") + " " + (row.get("text") or "")).split()) < 5:
            n["short"] += 1
        else:
            text = mask_pii(compose(row))
            norm = normalize(text)
            if norm in seen:
                n["duplicate"] += 1
                continue
            seen.add(norm)
            n["kept"] += 1
            out.append({"review_id": review_id(row["product_id"], text), "product_id": row["product_id"],
                        "product_name": row["product_name"], "category": row["category"],
                        "rating": row["rating"], "text": text, "source": "kaspi_auto"})
    return out, n


def drop_similar(rows, threshold=0.7):
    kept, norms = [], []
    for row in rows:
        a = normalize(row["text"])
        for b in norms:
            if min(len(a), len(b)) / max(len(a), len(b), 1) < 0.5:
                continue
            m = SequenceMatcher(None, a, b)
            if m.real_quick_ratio() >= threshold and m.quick_ratio() >= threshold and m.ratio() >= threshold:
                break
        else:
            kept.append(row)
            norms.append(a)
    return kept, len(rows) - len(kept)
