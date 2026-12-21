import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("pick", ROOT / "pick.py")
pick = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pick)


def jl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return path


def setup(tmp_path, held=()):
    base = {"product_name": "П", "is_complaint": True, "language": "ru"}
    train = jl(tmp_path / "train.jsonl", [
        {**base, "review_id": "k", "text": "kk", "language": "kk", "reply": "Қалжың."},
        {**base, "review_id": "b", "text": "b", "reply": "Своя.", "reply_variants": ["Своя.", "Другая."]},
        {**base, "review_id": "a", "text": "a", "reply": "Главная.", "reply_variants": ["В1.", "В2.", "В3."]},
        {**base, "review_id": "p", "text": "похвала", "reply": "Рады.", "is_complaint": False}])
    test = jl(tmp_path / "test.jsonl", [{"review_id": i} for i in held])
    samples = jl(tmp_path / "s.jsonl", [{"review_id": "a", "replies": [f"Шутка {n}." for n in range(8)]}])
    return samples, train, [test], tmp_path / "items.jsonl"


def test_build_puts_training_jokes_first(tmp_path):
    args = setup(tmp_path)
    items = pick.build(*args)
    assert [i["review_id"] for i in items] == ["a", "b", "k"]  # sampled, other Russian, Kazakh; no praise
    conds = [o["condition"] for o in items[0]["options"]]
    assert len(conds) == 8 and "L0_sample" not in conds[:4] and set(conds[4:]) == {"L0_sample"}
    assert len(items[1]["options"]) == 2  # duplicate dropped
    with pytest.raises(FileExistsError):
        pick.build(*args)


def test_build_refuses_test_reviews(tmp_path):
    with pytest.raises(ValueError):
        pick.build(*setup(tmp_path, held="a"))


def test_own_joke_is_saved_restored_and_cleared(tmp_path):
    args, out = setup(tmp_path), tmp_path / "out.jsonl"
    pick.build(*args)
    r = pick.Picks(args[3], out)
    marks = {o["key"]: {"funny": 1, "insult": False} for o in next(i for i in r.public_items() if i["review_id"] == "b")["options"]}
    r.save("b", {**marks, "own": "  Моя   шутка. "})
    assert json.loads(out.read_text("utf-8")) == {"review_id": "b", "ratings": marks, "own": "Моя шутка."}
    again = next(i for i in pick.Picks(args[3], out).public_items() if i["review_id"] == "b")
    assert again["own"] == "Моя шутка." and again["saved"] == marks and all(o["taught"] for o in again["options"])
    for bad in ({**marks, "own": "x" * 301}, {"own": "без оценок"}):
        with pytest.raises(ValueError):
            r.save("b", bad)
    assert r.own["b"] == "Моя шутка."  # a refused save changes nothing
    r.save("b", {**marks, "own": " "})
    assert "own" not in json.loads(out.read_text("utf-8"))
