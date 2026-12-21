import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("label_script", Path(__file__).resolve().parents[1] / "scripts/label.py")
label = importlib.util.module_from_spec(spec)
spec.loader.exec_module(label)

GOOD = '{"is_complaint": true, "category": ["качество"], "target": ["товар"], "language": "ru"}'


def test_parse_label():
    assert label.parse_label(f"```json\n{GOOD}\n```")["category"] == ["качество"]
    for bad in ("нет", GOOD.replace("качество", "вкус"), GOOD.replace("true", '"да"')):
        with pytest.raises(ValueError):
            label.parse_label(bad)


def test_clean_reply():
    assert label.clean_reply("Ответ: «А причём тут яйца?»\n") == "А причём тут яйца?"
    for bad in ("  ", "слово " * 17):
        with pytest.raises(ValueError):
            label.clean_reply(bad)


class Fake:
    def __init__(self, complaint):
        self.complaint, self.calls = complaint, []

    def ask(self, system, user, temperature, max_tokens, seed=0):
        self.calls.append((system, user))
        return GOOD.replace("true", str(self.complaint).lower()) if "размечаешь" in system else "Рады, что понравилось."


ROW = {"review_id": "abc123", "text": "Хорошо", "product_name": "Чай", "rating": 5, "split": "train"}


def test_neutral_reply_only_for_train_non_complaints():
    fake = Fake(False)
    assert label.process(fake, ROW)["reply"] == "Рады, что понравилось."
    assert "русский" in fake.calls[-1][0]
    assert "reply" not in label.process(Fake(False), {**ROW, "split": "test_seen"})
    assert "reply" not in label.process(Fake(True), ROW)


def test_teacher_sees_product_but_not_rating():
    fake = Fake(False)
    label.process(fake, ROW)
    assert {u for _, u in fake.calls} == {"Товар: Чай\nОтзыв: Хорошо"}
    assert label.format_input({"text": "x"}) == "Товар: не указан\nОтзыв: x"
