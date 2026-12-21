import json

from roastlm.student_en import build_messages, localize, parse_output, score, target_json

ROW = {"review_id": "a", "text": "Stale.", "product_name": "Bread", "rating": 1, "is_complaint": True,
       "category": ["доставка", "качество"], "target": ["курьер", "товар"], "reply": "Vintage."}


def test_round_trip_and_prompt():
    r = localize(ROW)
    assert json.loads(target_json(r)) == {"is_complaint": True, "category": ["delivery", "quality"],
                                          "target": ["courier", "product"], "reply": "Vintage."}
    assert parse_output(target_json(r))["category"] == ["delivery", "quality"]
    (m,) = build_messages(r)
    assert m["content"].endswith("Product: Bread\nReview: Stale.") and "rating" not in m["content"]


def test_parse_rules():
    good = target_json(localize(ROW))
    assert parse_output(good.replace('["delivery", "quality"]', '["quality", "other"]'))["category"] == ["quality"]
    assert parse_output(good.replace('["courier", "product"]', '"courier"'))["target"] == ["courier"]
    for bad in (good.replace("quality", "taste"), good.replace("true", "1"), good.replace('"Vintage."', '""'), "no"):
        assert parse_output(bad) is None


def test_score():
    a = localize(ROW)
    b = {**a, "is_complaint": False}
    assert score([a, b], [a, b])["mean_f1"] == 1.0
    s = score([a, b], [None, b])
    assert s["json_valid"] == 0.5 and s["f1_category"] == 0 and s["f1_is_complaint"] == 0.5
