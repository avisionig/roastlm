import importlib.util
import json
import re
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("rj", Path(__file__).resolve().parents[1] / "scripts/rewrite_jokes.py")
rj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rj)


def target(rid, current=(), rated=()):
    return {"review_id": rid, "group": "unrated", "product_name": f"товар {rid}", "text": f"отзыв {rid}",
            "rated": [{"funny": f, "reply": r, "condition": "Qwen"} for f, r in rated], "unrated_current": list(current)}


def test_candidates():
    t = target("x", ["Шутка один.", "  "], [(0, "плохая"), (1, "средняя"), (2, "ха")])
    got = rj.candidates(t, ["шутка ОДИН!", "новая", ""])
    assert got == [("Шутка один.", "current"), ("новая", "new"), ("средняя", "rated1")]


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def make_data(tmp_path, n=6):
    ts = [target(f"id{i}", [f"текущая {i}"], [(1, f"средняя {i}"), (0, f"плохая {i}")]) for i in range(n)]
    write_jsonl(tmp_path / "rewrite/targets.jsonl", ts)
    write_jsonl(tmp_path / "rewrite/new.jsonl", [{"review_id": t["review_id"], "replies": [f"новая {t['review_id'][2:]}"]} for t in ts])
    return tmp_path


def test_prepare(tmp_path):
    rj.prepare(make_data(tmp_path))
    out = tmp_path / "rewrite/judge"
    assert sorted(p.name for p in out.glob("*.txt")) == [f"{v}{i}.txt" for v in "ab" for i in (1, 2, 3)]
    key = json.loads((out / "key.json").read_text("utf-8"))
    for v in "ab":
        names = list(key[v])
        assert names == [f"R{i:03d}" for i in range(1, 7)]
        assert sorted(k["review_id"] for k in key[v].values()) == [f"id{i}" for i in range(6)]
        text = "\n".join((out / f"{v}{i}.txt").read_text("utf-8") for i in (1, 2, 3))
        assert re.findall(r"^R\d+$", text, re.M) == names
        for n, k in key[v].items():
            block = text.split(n + "\n", 1)[1].split("\n\n", 1)[0]
            assert re.findall(r"^  \d+\. (.*)$", block, re.M) == k["replies"]
            assert len(k["replies"]) == 3
        assert "плохая" not in text
    assert "current" not in text and "rated" not in text
    assert (out / "a1.txt").read_text("utf-8").count("Отзыв:") == 2


def test_prepare_fails(tmp_path):
    d = make_data(tmp_path)
    write_jsonl(d / "rewrite/new.jsonl", [{"review_id": "id0", "replies": ["x"]}])
    with pytest.raises(SystemExit):
        rj.prepare(d)


def write_out(d, fname, table):
    key = json.loads((d / "rewrite/judge/key.json").read_text("utf-8"))[fname[4]]
    part = int(fname[5])
    names = list(key)[(part - 1) * 2:part * 2]
    (d / "rewrite/judge" / fname).write_text(json.dumps(
        {n: [table.get(r.split()[0], 5) for r in key[n]["replies"]] for n in names}), "utf-8")


def test_select_average_and_missing(tmp_path):
    d = make_data(tmp_path)
    rj.prepare(d)
    write_out(d, "out_a1_x.json", {"новая": 8})
    write_out(d, "out_a2_y.json", {"новая": 8})
    with pytest.raises(SystemExit, match="variant a"):
        rj.select(d)
    write_out(d, "out_a3_x.json", {"новая": 8})
    write_out(d, "out_a1_y.json", {"новая": 2, "текущая": 6})
    rj.select(d)
    sel = rj.read(d / "rewrite/selected.jsonl")
    assert len(sel) == 6
    key = json.loads((d / "rewrite/judge/key.json").read_text("utf-8"))["a"]
    part1 = {key[n]["review_id"] for n in list(key)[:2]}
    for s in sel:
        assert s["candidates"][0]["score"] == s["score"]
        want = ("текущая", "current", 5.5) if s["review_id"] in part1 else ("новая", "new", 8.0)
        assert (s["reply"].split()[0], s["source"], s["score"]) == want


def test_select_second_variant_must_cover_all(tmp_path):
    d = make_data(tmp_path)
    rj.prepare(d)
    for part in (1, 2, 3):
        write_out(d, f"out_a{part}_x.json", {"новая": 8})
    write_out(d, "out_b1_x.json", {"новая": 8})
    with pytest.raises(SystemExit, match="variant b"):
        rj.select(d)


def test_select_validation(tmp_path):
    d = make_data(tmp_path)
    rj.prepare(d)
    for part in (1, 2, 3):
        write_out(d, f"out_a{part}_x.json", {})
    p = d / "rewrite/judge/out_a1_x.json"
    raw = json.loads(p.read_text("utf-8"))
    raw["R001"] = [5, 5]
    p.write_text(json.dumps(raw), "utf-8")
    with pytest.raises(SystemExit, match="out_a1_x.json: R001"):
        rj.select(d)
    raw["R001"] = [5, 5, 11]
    p.write_text(json.dumps(raw), "utf-8")
    with pytest.raises(SystemExit, match="R001"):
        rj.select(d)


def test_pick_mean_and_tie():
    cands = [("a", "current"), ("b", "new"), ("c", "rated1")]
    w = rj.pick(cands, {"a": [4, 6], "b": [10, 0], "c": [5, 5]})
    assert (w["reply"], w["source"], w["score"]) == ("a", "current", 5.0)
    assert [c["reply"] for c in w["candidates"]] == ["a", "b", "c"]
    assert rj.pick(cands, {"a": [1], "b": [7, 8], "c": [7.5]})["reply"] == "b"


ROW = {"review_id": "r1", "is_complaint": True, "language": "ru", "reply": "old", "reply_variants": ["v"], "reply_author": "x"}


def test_apply():
    row, what = rj.apply(ROW, ["p1", "p2", "p3"], None)
    assert what == "probe_approved"
    assert (row["reply"], row["reply_variants"], row["reply_author"]) == ("p1", ["p2", "p3"], "claude")
    row, what = rj.apply(ROW, [], {"reply": "s"})
    assert (what, row["reply"], row["reply_variants"], row["reply_author"]) == ("selected", "s", [], "claude")
    assert rj.apply(ROW, [], None) == (ROW, "unchanged")
    assert rj.apply(ROW, None, None) == (ROW, "unchanged")
    with pytest.raises(AssertionError):
        rj.apply(ROW, ["p"], {"reply": "s"})


def test_build(tmp_path):
    d = tmp_path
    rows = [{**ROW, "review_id": f"r{i}"} for i in range(1, 5)] + [{**ROW, "review_id": "kk", "language": "kk"}]
    write_jsonl(d / "dataset_curated/train.jsonl", rows)
    (d / "dataset_curated/val.jsonl").write_bytes(b'{"a": 1}\n')
    opts = [{"key": k, "condition": "c", "reply": f"o{k}"} for k in "ABC"]
    write_jsonl(d / "probe_seller/items.jsonl", [{"review_id": r, "options": opts} for r in ("r1", "r2")])
    write_jsonl(d / "probe_seller/ratings.jsonl", [
        {"review_id": "r1", "ratings": {"A": {"funny": 2}, "B": {"funny": 1}, "C": {"funny": 2}}},
        {"review_id": "r2", "ratings": {k: {"funny": 0} for k in "ABC"}}])
    write_jsonl(d / "rewrite/selected.jsonl", [{"review_id": "r2", "reply": "sel"}])
    rj.build(d)
    out = {r["review_id"]: r for r in rj.read(d / "dataset_rewrite/train.jsonl")}
    assert list(out) == ["r1", "r2", "r3", "r4", "kk"]
    assert (out["r1"]["reply"], out["r1"]["reply_variants"]) == ("oA", ["oC"])
    assert (out["r2"]["reply"], out["r2"]["reply_variants"]) == ("sel", [])
    assert out["r3"] == ROW | {"review_id": "r3"}
    assert (d / "dataset_rewrite/val.jsonl").read_bytes() == b'{"a": 1}\n'
