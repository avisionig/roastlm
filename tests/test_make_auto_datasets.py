import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "make_auto_datasets", Path(__file__).resolve().parents[1] / "scripts" / "make_auto_datasets.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

REVIEWS = [
    {"review_id": "a", "product_id": "p1", "product_name": "Телевизор", "category": "tvs", "rating": 1,
     "text": "Сломался через день", "source": "kaspi"},
    {"review_id": "b", "product_id": "p2", "product_name": "Чайник", "category": "kettles", "rating": 5,
     "text": "Отлично", "source": "kaspi"},
    {"review_id": "c", "product_id": "p3", "product_name": "Часы", "category": "watches", "rating": 2,
     "text": "Ремешок порвался", "source": "kaspi"},
]
JOKES = [{"review_id": r, "replies": [f"seller {r}", f"observer {r}"]} for r in "abc"]
LABELS = [
    {"review_id": "a", "pred": {"is_complaint": True, "category": ["quality"], "target": ["product"],
                                "language": "ru", "reply": "ignored"}},
    {"review_id": "b", "pred": {"is_complaint": False, "category": [], "target": [], "language": "ru",
                                "reply": "x"}},
    {"review_id": "c", "pred": None},
]


def kept():
    return script.auto_rows(REVIEWS, JOKES, LABELS)


def test_auto_rows_counts_and_exact_row():
    rows, n = kept()
    assert n == {"kept": 1, "not_complaint": 1, "no_label": 1}
    assert rows == [{
        "review_id": "a", "product_id": "p1", "product_name": "Телевизор", "rating": 1,
        "text": "Сломался через день", "source": "kaspi_auto", "split": "train", "shop_category": "tvs",
        "is_complaint": True, "category": ["quality"], "target": ["product"], "language": "ru",
        "reply": "seller a", "reply_variants": ["observer a"], "reply_author": "claude_agent",
    }]


def test_missing_label_entry_is_no_label():
    rows, n = script.auto_rows(REVIEWS, JOKES[:1], [])
    assert rows == [] and n == {"no_label": 1}


def test_shop_category_not_in_category():
    rows, _ = kept()
    assert rows[0]["category"] == ["quality"]
    assert rows[0]["shop_category"] == "tvs"


def test_with_reply_modes_and_no_mutation():
    rows, _ = kept()
    snapshot = [{**r, "reply_variants": list(r["reply_variants"])} for r in rows]
    assert script.with_reply(rows, "both") == snapshot
    seller = script.with_reply(rows, "seller")
    assert seller[0]["reply"] == "seller a" and seller[0]["reply_variants"] == []
    observer = script.with_reply(rows, "observer")
    assert observer[0]["reply"] == "observer a" and observer[0]["reply_variants"] == []
    assert rows == snapshot


def test_stage_rows_order_and_remark():
    rows, _ = kept()
    out = script.stage_rows(rows)
    remark = "Товар: Телевизор\nОтзыв: Сломался через день"
    assert out == [
        {"review_id": "a", "remark": remark, "punchline": "seller a"},
        {"review_id": "a", "remark": remark, "punchline": "observer a"},
    ]


def test_holdout_deterministic_and_share():
    rows = [{"review_id": f"id{i}"} for i in range(2000)]
    t1, v1 = script.holdout(rows)
    t2, v2 = script.holdout(rows)
    assert (t1, v1) == (t2, v2)
    assert len(t1) + len(v1) == 2000
    assert 0.03 * 2000 < len(v1) < 0.07 * 2000


def test_holdout_keeps_review_on_one_side():
    rows = [{"review_id": f"id{i}", "text": "t", "reply": "s", "reply_variants": ["o"]} for i in range(500)]
    train, val = script.holdout(rows)
    stage_train = {r["review_id"] for r in script.stage_rows(train)}
    stage_val = {r["review_id"] for r in script.stage_rows(val)}
    assert not stage_train & stage_val
    assert len(script.stage_rows(val)) == 2 * len(val)
