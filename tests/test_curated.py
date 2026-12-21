import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("mc", Path(__file__).resolve().parents[1] / "scripts/make_curated.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)
ITEM = {"options": [{"key": k, "reply": f"j{k}"} for k in "ABC"]}
ROW = {"reply": "old", "reply_variants": ["x"], "category": ["цена"]}


def marks(a, b, c, **kw):
    return {"ratings": {k: {"funny": v} for k, v in zip("ABC", (a, b, c))}, **kw}


def test_curate():
    assert mc.curate(ROW, ITEM, marks(1, 2, 0)) == ({"reply": "jB", "reply_variants": [], "category": ["цена"]}, "curated")
    assert mc.curate(ROW, ITEM, marks(0, 2, 2, own="моя"))[0]["reply_variants"] == ["jB", "jC"]
    assert mc.curate(ROW, ITEM, marks(1, 0, 0))[0]["reply"] == "jA"
    assert mc.curate(ROW, ITEM, marks(0, 0, 0)) == ({"reply": "old", "reply_variants": [], "category": ["цена"]}, "nothing_liked")
