"""Label schema. category and target are lists: a review can contain several claims."""
CATEGORIES = ("доставка", "качество", "цена", "обслуживание", "прочее")
TARGETS = ("курьер", "продавец", "товар", "прочее")
LANGUAGES = ("ru", "kk")
FIELDS = ("is_complaint", "category", "target", "language")
MULTI = {"category": CATEGORIES, "target": TARGETS}


def clean_list(value, allowed):
    """Valid list in canonical order, or None. "прочее" is only allowed on its own."""
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v in allowed for v in value):
        return None
    if len(set(value)) != len(value) or ("прочее" in value and len(value) > 1):
        return None
    return [a for a in allowed if a in value]


def clean_labels(d):
    """The four label fields if all are valid, else None."""
    if not isinstance(d, dict) or not isinstance(d.get("is_complaint"), bool) or d.get("language") not in LANGUAGES:
        return None
    out = {k: clean_list(d.get(k), allowed) for k, allowed in MULTI.items()}
    if None in out.values():
        return None
    return {"is_complaint": d["is_complaint"], **out, "language": d["language"]}


def drop_extra_other(d):
    """Models often add "прочее" next to a real class. The prompt does not forbid it, so the extra "прочее" is dropped."""
    if not isinstance(d, dict):
        return d
    fixed = {k: [v for v in d[k] if v != "прочее"] for k in MULTI
             if isinstance(d.get(k), list) and "прочее" in d[k] and len(d[k]) > 1}
    return {**d, **fixed}
