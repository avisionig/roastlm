"""Student task: prompt building, output parsing and scoring. Pure Python, no torch."""
import hashlib
import json

from roastlm.config import REPO_ROOT
from roastlm.inputs import format_input
from roastlm.schema import CATEGORIES, FIELDS, MULTI, clean_labels, drop_extra_other

KEYS = FIELDS + ("reply",)
PROMPT_PATH = REPO_ROOT / "prompts" / "student.txt"


def target_json(row) -> str:
    return json.dumps({k: row[k] for k in KEYS}, ensure_ascii=False)


def build_messages(row, shots=(), instruction=None) -> list[dict]:
    if instruction is None:
        instruction = PROMPT_PATH.read_text("utf-8")
    first = instruction.strip() + "\n\n"
    messages = []
    for i, ex in enumerate([*shots, row]):
        messages.append({"role": "user", "content": (first if i == 0 else "") + format_input(ex)})
        if ex is not row:
            messages.append({"role": "assistant", "content": target_json(ex)})
    return messages


def _sha(row) -> str:
    return hashlib.sha256(row["review_id"].encode("utf-8")).hexdigest()


def _first(rows, pred):
    cands = sorted((r for r in rows if r["source"] == "kaspi" and pred(r)), key=_sha)
    return cands[0] if cands else None


def pick_shots(train_rows) -> list[dict]:
    rows = list(train_rows)

    def slot(complaint, lang, category=None):
        return _first(rows, lambda r: r["is_complaint"] == complaint and r["language"] == lang
                      and (category is None or r["category"] == [category]))

    service = slot(True, "kk", "обслуживание") or slot(True, "ru", "обслуживание")
    slots = {
        "complaint/качество/ru": slot(True, "ru", "качество"),
        "non-complaint/ru": slot(False, "ru"),
        "complaint/доставка/ru": slot(True, "ru", "доставка"),
        "non-complaint/kk": slot(False, "kk"),
        "complaint/обслуживание": service,
    }
    missing = [k for k, v in slots.items() if v is None]
    if missing:
        raise ValueError(f"cannot fill few-shot slots: {missing}")
    return list(slots.values())  # alternates complaint / non-complaint, starts with a complaint


def _first_object(text: str):
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_output(text):
    raw = _first_object(text)
    if raw is None:
        return None
    try:
        d = json.loads(raw)
    except ValueError:
        return None
    labels = clean_labels(drop_extra_other(d))
    if labels is None or not isinstance(d.get("reply"), str) or not d["reply"].strip():
        return None
    return {**labels, "reply": d["reply"]}


def macro_f1(gold, pred) -> float:
    """Macro-F1 over the classes present in gold. Items are sets of classes (one class for single-label fields).
    pred may hold None (invalid output): every gold class is missed, no false positives."""
    classes = sorted(set().union(*gold), key=str)
    total = 0.0
    for c in classes:
        tp = sum(c in g and c in (p or ()) for g, p in zip(gold, pred))
        fn = sum(c in g and c not in (p or ()) for g, p in zip(gold, pred))
        fp = sum(c not in g and c in (p or ()) for g, p in zip(gold, pred))
        total += 2 * tp / (2 * tp + fp + fn)
    return total / len(classes) if classes else 0.0


def score(rows, preds) -> dict:
    rows, preds = list(rows), list(preds)
    if len(rows) != len(preds):
        raise ValueError("rows and preds differ in length")

    def f1(field, only_complaints):
        as_set = (lambda v: set(v)) if field in MULTI else (lambda v: {v})
        pairs = [(as_set(r[field]), as_set(p[field]) if p else None) for r, p in zip(rows, preds)
                 if r["is_complaint"] or not only_complaints]
        return macro_f1([g for g, _ in pairs], [p for _, p in pairs])

    out = {
        "n": len(rows),
        "n_complaints": sum(bool(r["is_complaint"]) for r in rows),
        "json_valid": sum(p is not None for p in preds) / len(rows) if rows else 0.0,
        "f1_is_complaint": f1("is_complaint", False),
        "f1_language": f1("language", False),
        "f1_category": f1("category", True),
        "f1_target": f1("target", True),
    }
    out["mean_f1"] = (out["f1_is_complaint"] + out["f1_language"] + out["f1_category"] + out["f1_target"]) / 4
    out["n_category"] = {c: sum(1 for r in rows if r["is_complaint"] and c in r["category"])
                         for c in CATEGORIES if any(r["is_complaint"] and c in r["category"] for r in rows)}
    return out
