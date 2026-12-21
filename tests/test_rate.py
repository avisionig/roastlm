import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rate = load("rate")
rep = load("rate_report")

NAMES = {"L0": "gen_aaa", "HL": "gen_bbb", "E2B": "gen_ccc", "Qwen": "gen_ddd"}
N_REV = 12


def jl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")


@pytest.fixture
def env(tmp_path):
    split, gen = tmp_path / "split", tmp_path / "gen"
    jl(split / "test_seen.jsonl", [{"review_id": f"r{i}", "text": f"текст {i}", "product_name": "Чай"} for i in range(6)])
    jl(split / "test_unseen.jsonl", [{"review_id": f"r{i}", "text": f"текст {i}", "product_name": "Чай"} for i in range(6, N_REV)])
    tags = {g: t for g, t in zip(NAMES.values(), ["альфа", "бета", "гамма", "дельта"])}
    for gname in NAMES.values():
        rows = []
        for i in range(N_REV):
            pred = {"reply": f"{tags[gname]} шутка {i}", "x": 1}
            if i == 3 and gname == "gen_ccc":
                pred = None  # r3 dropped
            rows.append({"review_id": f"r{i}", "split": "seen", "raw": "", "pred": pred,
                         "gold": {"is_complaint": i != 5}})  # r5 not a complaint
        jl(gen / gname / "test.jsonl", rows)
    return tmp_path, gen, split


def build(env, n=30, name="items.jsonl"):
    tmp, gen, split = env
    return rate.build(NAMES, n, gen, split, tmp / "rating" / name)


def test_build_filter_deterministic_no_overwrite(env):
    items = build(env)
    ids = [i["review_id"] for i in items]
    assert len(ids) == N_REV - 2 and "r3" not in ids and "r5" not in ids
    again = build(env, name="items2.jsonl")
    assert items == again
    assert len(build(env, n=4, name="i3.jsonl")) == 4
    assert [i["review_id"] for i in build(env, n=4, name="i4.jsonl")] == ids[:4]
    with pytest.raises(FileExistsError):
        build(env)
    for it in items:
        assert [o["key"] for o in it["options"]] == list("ABCD")
        assert sorted(o["condition"] for o in it["options"]) == sorted(NAMES)


def test_shuffle_differs_and_duplicates_kept(env):
    items = build(env)
    orders = {tuple(o["condition"] for o in it["options"]) for it in items}
    assert len(orders) > 1
    tmp, gen, split = env
    rows = [json.loads(line) for line in (gen / "gen_bbb" / "test.jsonl").read_text("utf-8").splitlines()]
    rows[0]["pred"]["reply"] = "альфа шутка 0"
    jl(gen / "gen_bbb" / "test.jsonl", rows)
    out = rate.build(NAMES, 30, gen, split, tmp / "dup.jsonl")
    it = next(i for i in out if i["review_id"] == "r0")
    assert [o["reply"] for o in it["options"]].count("альфа шутка 0") == 2


@pytest.fixture
def ratings(env):
    build(env)
    tmp = env[0]
    return rate.Ratings(tmp / "rating" / "items.jsonl", tmp / "rating" / "ratings.jsonl")


def full(funny=1, insult=False):
    return {k: {"funny": funny, "insult": insult} for k in "ABCD"}


def start(r):
    hosts = set()
    srv = rate.make_server(r, 0, hosts)
    port = srv.server_address[1]
    hosts.update({f"localhost:{port}", f"127.0.0.1:{port}"})
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def post(port, body, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/save", data=body.encode(), headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_server_no_leak_and_validation(ratings, env):
    srv, port = start(ratings)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/items") as r:
            raw = r.read().decode()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            page = r.read().decode()
        items = json.loads(raw)
        assert len(items) == N_REV - 2
        assert set(items[0]) == {"review_id", "product_name", "text", "options", "saved"}
        assert set(items[0]["options"][0]) == {"key", "reply"}
        errs = []
        rid = items[0]["review_id"]
        for body in [
            {"review_id": "nope", "ratings": full()},
            {"review_id": rid, "ratings": {k: v for k, v in full().items() if k != "D"}},
            {"review_id": rid, "ratings": {**full(), "A": {"funny": 3, "insult": False}}},
            {"review_id": rid, "ratings": {**full(), "A": {"funny": True, "insult": False}}},
            {"review_id": rid, "ratings": {**full(), "A": {"funny": 1, "insult": 1}}},
            {"review_id": rid, "ratings": {**full(), "Z": {"funny": 1, "insult": False}}},
        ]:
            code, data = post(port, json.dumps(body))
            assert code == 400 and data["error"]
            errs.append(data["error"])
        code, data = post(port, "{не json")
        assert code == 400
        errs.append(data["error"])
        code, _ = post(port, json.dumps({"review_id": rid, "ratings": full()}), {"Origin": "http://evil.example"})
        assert code == 403
        assert not (env[0] / "rating" / "ratings.jsonl").exists()
        everything = raw + page + "".join(errs)
        for s in list(NAMES) + list(NAMES.values()) + ["condition"]:
            assert s not in everything
    finally:
        srv.shutdown()
        srv.server_close()


def test_resume_replace_and_stored_row(ratings, env):
    srv, port = start(ratings)
    try:
        rid = ratings.public_items()[0]["review_id"]
        code, data = post(port, json.dumps({"review_id": rid, "ratings": full(2)}))
        assert code == 200 and data == {"done": 1, "total": N_REV - 2}
        code, _ = post(port, json.dumps({"review_id": rid, "ratings": full(0, True)}))
        assert code == 200
    finally:
        srv.shutdown()
        srv.server_close()
    out = env[0] / "rating" / "ratings.jsonl"
    lines = out.read_text("utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert set(row) == {"review_id", "ratings"} and row["ratings"] == full(0, True)
    assert "condition" not in lines[0] and not list(out.parent.glob("*.tmp"))
    again = rate.Ratings(env[0] / "rating" / "items.jsonl", out)
    assert again.public_items()[0]["saved"] == full(0, True) and again.counts()["done"] == 1


def test_report_hand_computed(tmp_path):
    items = [{"review_id": f"r{i}", "product_name": "p", "text": "t",
              "options": [{"key": "A", "condition": "X", "reply": f"Шутка Х {i}!"},
                          {"key": "B", "condition": "Y", "reply": "Из train"}]} for i in range(2)]
    jl(tmp_path / "items.jsonl", items)
    rt = [{"review_id": "r0", "ratings": {"A": {"funny": 2, "insult": False}, "B": {"funny": 0, "insult": True}}},
          {"review_id": "r1", "ratings": {"A": {"funny": 1, "insult": False}, "B": {"funny": 0, "insult": False}}}]
    jl(tmp_path / "ratings.jsonl", rt[:1])
    jl(tmp_path / "train.jsonl", [{"reply": "из  TRAIN."}, {"other": 1}])
    with pytest.raises(SystemExit):
        rep.report(tmp_path / "items.jsonl", tmp_path / "ratings.jsonl", tmp_path / "train.jsonl")
    jl(tmp_path / "ratings.jsonl", rt)
    res = rep.report(tmp_path / "items.jsonl", tmp_path / "ratings.jsonl", tmp_path / "train.jsonl",
                     out_path=tmp_path / "out" / "report.json")
    x, y = res["conditions"]["X"], res["conditions"]["Y"]
    assert x["n"] == 2 and x["mean_funny"] == 1.5 and x["share"] == {"0": 0.0, "1": 0.5, "2": 0.5} and x["insults"] == 0
    assert y["mean_funny"] == 0 and y["insults"] == 1 and y["share"]["0"] == 1.0
    assert x["verbatim_in_train"] == 0 and y["verbatim_in_train"] == 2
    p = res["pairs"]["X - Y"]
    assert p["mean_diff"] == 1.5
    lo, hi = p["ci95"]
    assert 1.0 <= lo <= 1.5 <= hi <= 2.0
    assert json.loads((tmp_path / "out" / "report.json").read_text("utf-8")) == res
    assert rep.report(tmp_path / "items.jsonl", tmp_path / "ratings.jsonl", tmp_path / "train.jsonl") == res
