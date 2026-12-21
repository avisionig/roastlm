import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "judge_auto_script", Path(__file__).resolve().parents[1] / "scripts" / "judge_auto.py")
ja = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ja)

A, B, C = ja.NAMES[0], ja.NAMES[1], ja.NAMES[2]


def pred(reply, complaint=True):
    return {"is_complaint": complaint, "category": "x", "target": "y", "language": "ru", "reply": reply}


def gen(rid, p, complaint=True, lang="ru"):
    return {"review_id": rid, "split": "val", "raw": "", "pred": p,
            "gold": {"is_complaint": complaint, "language": lang}}


def review(rid, text="плохой товар", product="Чай"):
    return {"review_id": rid, "product_name": product, "text": text}


def test_joke():
    assert ja.joke(pred("  шутка ")) == "шутка"
    assert ja.joke(None) is None
    assert ja.joke(pred("шутка", complaint=False)) is None
    assert ja.joke(pred("   ")) is None
    assert ja.joke(pred(None)) is None
    assert ja.joke({"is_complaint": True}) is None


def test_collect_val_filter():
    val_rows = [review("v1"), review("v2"), review("v3"), review("v4")]
    gens = {A: [gen("v1", pred("a")), gen("v2", pred("a"), complaint=False),
                gen("v3", pred("a"), lang="kk"), gen("v4", None)]}
    items = ja.collect(gens, {}, val_rows, [])
    assert [i["review_id"] for i in items] == ["v1", "v4"]
    assert items[0]["subset"] == "val"
    assert items[0]["jokes"][A] == "a"
    assert items[0]["jokes"][B] is None  # no gen row at all
    assert items[1]["jokes"][A] is None


def test_collect_fresh_filter():
    rows = [review("f1"), review("f2", text="Жақсы, бірақ нашар"), review("f3")]
    full = {n: [{"review_id": "f1", "pred": pred("j")}, {"review_id": "f2", "pred": pred("j")}]
            for n in ja.NAMES}
    few = ja.MIN_JOKING - 1
    for n in ja.NAMES[few:]:
        full[n].append({"review_id": "f3", "pred": None})
    for n in ja.NAMES[:few]:
        full[n].append({"review_id": "f3", "pred": pred("j")})
    items = ja.collect({}, full, [], rows)
    # f2 has a Kazakh letter, f3 has only MIN_JOKING - 1 jokes
    assert [i["review_id"] for i in items] == ["f1"]
    assert items[0]["subset"] == "fresh"
    # missing gen row counts as None
    only = {n: [{"review_id": "f1", "pred": pred("j")}] for n in ja.NAMES[:ja.MIN_JOKING]}
    items = ja.collect({}, {**only}, [], [review("f1")])
    assert len(items) == 1 and items[0]["jokes"][ja.NAMES[-1]] is None
    items = ja.collect({}, {n: [] for n in ja.NAMES}, [], [review("f1")])
    assert items == []


def test_collect_order():
    val_rows = [review("v2"), review("v1")]
    gens = {A: [gen("v1", pred("a")), gen("v2", pred("a"))]}
    fresh = {n: [{"review_id": "f", "pred": pred("j")}] for n in ja.NAMES}
    items = ja.collect(gens, fresh, val_rows, [review("f")])
    assert [i["review_id"] for i in items] == ["v2", "v1", "f"]


def item(rid, jokes, subset="val", product="Чай", text="плохо"):
    return {"review_id": rid, "subset": subset, "product_name": product, "text": text,
            "jokes": {n: jokes.get(n) for n in ja.NAMES}}


def test_sheets_merge_none_skip():
    items = [item("a", {A: "Привет!", B: "привет", C: "Другая"}),
             item("empty", {}),
             item("b", {A: "x"}, subset="fresh")]
    chunks, key = ja.sheets(items)
    assert list(key) == ["R001", "R002"]
    e = key["R001"]
    assert e["review_id"] == "a" and e["subset"] == "val"
    assert sorted(e["replies"]) == ["Другая", "Привет!"]
    assert e["by_name"][A] == e["by_name"][B]
    assert e["replies"][e["by_name"][A]] == "Привет!"
    assert e["replies"][e["by_name"][C]] == "Другая"
    assert e["by_name"][ja.NAMES[3]] is None
    assert key["R002"]["review_id"] == "b" and key["R002"]["subset"] == "fresh"
    assert len(chunks) == 1


def test_sheets_text_format():
    chunks, key = ja.sheets([item("a", {A: "один", B: "два"}, product=None, text="строка1\nстрока2")])
    r = key["R001"]["replies"]
    assert chunks[0] == f"R001\nТовар: не указан\nОтзыв: строка1 / строка2\n  1. {r[0]}\n  2. {r[1]}\n"
    chunks, _ = ja.sheets([item("a", {A: "один"}), item("b", {A: "два"})])
    assert chunks[0] == "R001\nТовар: Чай\nОтзыв: плохо\n  1. один\n\nR002\nТовар: Чай\nОтзыв: плохо\n  1. два\n"


def test_sheets_chunks_and_determinism():
    items = [item(f"r{i}", {A: f"a{i}", B: f"b{i}", C: f"c{i}"}) for i in range(ja.CHUNK + 1)]
    chunks, key = ja.sheets(items)
    assert len(chunks) == 2
    assert chunks[1].startswith(f"R{ja.CHUNK + 1:03d}\n")
    assert ja.sheets(items) == (chunks, key)
    assert ja.sheets(items, seed=1)[1] != key


def make_key():
    return {
        "R001": {"review_id": "a", "subset": "val", "replies": ["x", "y"], "by_name": {A: 0, B: 1, C: None}},
        "R002": {"review_id": "b", "subset": "fresh", "replies": ["z"], "by_name": {A: 0, B: 0, C: 0}},
    }


def test_table_means_and_none():
    key = make_key()
    p1 = {"R001": [8, 2], "R002": [4]}
    p2 = {"R001": [6, 4], "R002": [6]}
    t = ja.table(key, [p1, p2])
    assert t["n_reviews"] == 2
    a, b, c = t["by_name"][A], t["by_name"][B], t["by_name"][C]
    assert a["mean"] == 6.0 and a["val_mean"] == 7.0 and a["fresh_mean"] == 5.0
    assert b["mean"] == 4.0 and b["val_mean"] == 3.0 and b["fresh_mean"] == 5.0
    assert c["mean"] == 2.5 and c["val_mean"] == 0.0 and c["no_joke"] == 0.5
    assert a["diff"] == 0.0 and a["ci"] == [0.0, 0.0]
    assert b["diff"] == -2.0
    assert c["diff"] == -3.5
    assert b["ci"][0] <= b["diff"] <= b["ci"][1]


def test_table_missing_code_and_bad_length():
    key = make_key()
    t = ja.table(key, [{"R001": [8, 2], "R002": [4]}, {"R001": [6, 4]}])
    assert t["n_reviews"] == 1
    t = ja.table(key, [{"R001": [8], "R002": [4]}])
    assert t["n_reviews"] == 1
    assert t["by_name"][A]["mean"] == 4.0


def test_table_thresholds_and_diff_sign():
    key = {f"R{i}": {"review_id": str(i), "subset": "val", "replies": ["x", "y"], "by_name": {A: 0, B: 1}}
           for i in range(1, 5)}
    judged = [{"R1": [3.9, 4], "R2": [4, 7], "R3": [6.9, 10], "R4": [7, 3]}]
    t = ja.table(key, judged)["by_name"]
    assert t[A]["share_ok"] == 0.75 and t[A]["share_good"] == 0.25
    assert t[B]["share_ok"] == 0.75 and t[B]["share_good"] == 0.5
    assert t[B]["diff"] > 0 > t[ja.NAMES[3]]["diff"]  # B beats control; a name with no jokes loses
    assert t[ja.NAMES[3]]["no_joke"] == 1.0
