import pytest

from roastlm.schema import clean_labels, drop_extra_other
from roastlm.student import macro_f1

OK = {"is_complaint": True, "category": ["качество", "доставка"], "target": ["товар", "курьер"], "language": "ru"}


def test_canonical_order():
    out = clean_labels(OK)
    assert out["category"] == ["доставка", "качество"] and out["target"] == ["курьер", "товар"]


@pytest.mark.parametrize("bad", [
    {"category": []}, {"category": "качество"}, {"category": ["качество", "качество"]},
    {"category": ["качество", "прочее"]}, {"target": ["кот"]}, {"target": [1]}, {"language": "en"}, {"is_complaint": 1},
])
def test_invalid(bad):
    assert clean_labels({**OK, **bad}) is None


def test_multilabel_f1():
    gold = [{"a", "b"}, {"a"}, {"b"}]
    pred = [{"a"}, {"a", "b"}, None]
    # a: tp 2, fp 0, fn 0 -> 1.0; b: tp 0, fp 1, fn 2 -> 0.0
    assert macro_f1(gold, pred) == 0.5


def test_drop_extra_other():
    d = {**OK, "category": ["качество", "прочее"], "target": ["прочее"]}
    out = clean_labels(drop_extra_other(d))
    assert out["category"] == ["качество"] and out["target"] == ["прочее"]
