import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from judge import auc, metrics, parse_scores, render


def test_parse_scores():
    assert parse_scores("```json\n[2, 5, 0, 7.5]\n```", 4) == [2, 5, 0, 7.5]
    for bad in ("[1, 2]", "нет", "[1, 2, 3, 11]", "[1, 2, 3, true]", "[1, 2, 3,]"):
        with pytest.raises(ValueError):
            parse_scores(bad, 4)


def test_render_hides_model_and_rating():
    row = {"product_name": "Чай", "text": "Плохо", "options": [{"key": "A", "condition": "Qwen", "reply": "Ок", "funny": 2}]}
    text = render([row], ["R01"])
    assert "Ок" in text and "Qwen" not in text and "2" not in text


def test_metrics():
    assert auc([2, 3], [1, 2]) == 0.875
    m = metrics([[(5, 2), (1, 0)], [(1, 1), (3, 0)]])
    assert m["pair_acc"] == 0.5 and m["top1"] == 1.0
