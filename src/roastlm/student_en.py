"""English version of the student task. Same labels with English names, no language field (it would be constant)."""
import json

from roastlm.config import REPO_ROOT
from roastlm.student import _first_object, macro_f1

CATEGORY = {"доставка": "delivery", "качество": "quality", "цена": "price", "обслуживание": "service", "прочее": "other"}
TARGET = {"курьер": "courier", "продавец": "seller", "товар": "product", "прочее": "other"}
MULTI = {"category": tuple(CATEGORY.values()), "target": tuple(TARGET.values())}
FIELDS = ("is_complaint", "category", "target")
KEYS = FIELDS + ("reply",)
PROMPT_PATH = REPO_ROOT / "prompts" / "student_en.txt"


def localize(row) -> dict:
    """Row with Russian label names -> the same row with English label names."""
    return {**row, "category": [CATEGORY[c] for c in row["category"]], "target": [TARGET[t] for t in row["target"]]}


def format_input(row) -> str:
    return f"Product: {row.get('product_name') or 'not specified'}\nReview: {row['text']}"


def target_json(row) -> str:
    return json.dumps({k: row[k] for k in KEYS}, ensure_ascii=False)


def build_messages(row, shots=()) -> list[dict]:
    if shots:
        raise ValueError("few-shot is not used in the English experiment")
    return [{"role": "user", "content": PROMPT_PATH.read_text("utf-8").strip() + "\n\n" + format_input(row)}]


def parse_output(text):
    """Same rules as the Russian parser: valid types and values, an extra "other" next to a real class is dropped."""
    raw = _first_object(text)
    try:
        d = json.loads(raw) if raw else None
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("is_complaint"), bool):
        return None
    out = {"is_complaint": d["is_complaint"]}
    for k, allowed in MULTI.items():
        v = d.get(k)
        v = [v] if isinstance(v, str) else v  # the untrained 1B writes a bare string; the meaning is clear
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x in allowed for x in v):
            return None
        v = [x for x in v if x != "other"] if len(v) > 1 else v
        if not v or len(set(v)) != len(v):
            return None
        out[k] = [a for a in allowed if a in v]
    if not isinstance(d.get("reply"), str) or not d["reply"].strip():
        return None
    return {**out, "reply": d["reply"]}


def score(rows, preds) -> dict:
    rows, preds = list(rows), list(preds)
    if len(rows) != len(preds):
        raise ValueError("rows and preds differ in length")
    comp = [(r, p) for r, p in zip(rows, preds) if r["is_complaint"]]
    out = {"n": len(rows), "n_complaints": len(comp), "json_valid": sum(p is not None for p in preds) / len(rows),
           "f1_is_complaint": macro_f1([{r["is_complaint"]} for r in rows], [{p["is_complaint"]} if p else None for p in preds])}
    for k in MULTI:
        out[f"f1_{k}"] = macro_f1([set(r[k]) for r, _ in comp], [set(p[k]) if p else None for _, p in comp])
    out["mean_f1"] = (out["f1_is_complaint"] + out["f1_category"] + out["f1_target"]) / 3
    return out
