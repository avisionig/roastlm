import hashlib
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "review_script", Path(__file__).resolve().parents[1] / "scripts" / "review.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

OK_FIELDS = {"is_complaint": True, "category": ["качество"], "target": ["товар"], "language": "ru"}


def row(i, split):
    return {"review_id": f"r{i}", "product_id": "p", "product_name": "Чай чёрный", "rating": 1,
            "text": f"отзыв номер {i}\nвторая строка", "source": "kaspi", "split": split,
            "is_complaint": True, "category": ["доставка"], "target": ["курьер"], "language": "ru"}


@pytest.fixture
def paths(tmp_path):
    for name, split, rng in (("test_seen", "seen", range(0, 5)), ("test_unseen", "unseen", range(5, 10))):
        (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(row(i, split), ensure_ascii=False) for i in rng) + "\n", "utf-8")
    return [tmp_path / "test_seen.jsonl", tmp_path / "test_unseen.jsonl"], tmp_path / "out" / "test.jsonl"


def ids(reviews):
    return [i["review_id"] for i in reviews.items()]


def test_order_is_deterministic_and_mixed(paths):
    drafts, out = paths
    a = ids(script.Reviews(drafts, out))
    assert a == ids(script.Reviews(drafts[::-1], out))
    assert a == sorted(a, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    splits = ["seen" if int(i[1:]) < 5 else "unseen" for i in a]
    assert splits != sorted(splits)


def test_save_resume_overwrite(paths):
    drafts, out = paths
    r = script.Reviews(drafts, out)
    rid = ids(r)[0]
    r.save(rid, OK_FIELDS, "ok")
    assert r.counts() == {"done": 1, "skipped": 0, "total": 10}
    r.save(rid, {**OK_FIELDS, "category": ["цена"]}, "ok")
    lines = out.read_text("utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["category"] == ["цена"]
    again = script.Reviews(drafts, out)
    assert again.counts()["done"] == 1
    assert again.items()[0]["saved"]["category"] == ["цена"]
    assert not list(out.parent.glob("*.tmp"))


def test_changed_hint_and_status(paths):
    drafts, out = paths
    r = script.Reviews(drafts, out)
    a, b = ids(r)[:2]
    r.save(a, OK_FIELDS, "ok")
    same = {"is_complaint": True, "category": ["доставка"], "target": ["курьер"], "language": "ru"}
    r.save(b, same, "skipped")
    rows = {json.loads(line)["review_id"]: json.loads(line) for line in out.read_text("utf-8").splitlines()}
    assert rows[a]["changed"] is True and rows[a]["status"] == "ok"
    assert rows[b]["changed"] is False and rows[b]["status"] == "skipped"
    assert rows[b]["hint"] == same and rows[a]["split"] in ("seen", "unseen")
    assert set(rows[a]) == {"review_id", "split", "text", "is_complaint", "category", "target",
                            "language", "status", "hint", "changed"}
    assert r.counts() == {"done": 1, "skipped": 1, "total": 10}


def test_validation(paths):
    drafts, out = paths
    r = script.Reviews(drafts, out)
    rid = ids(r)[0]
    for rid_, fields, status in [
        ("nope", OK_FIELDS, "ok"),
        (rid, OK_FIELDS, "done"),
        (rid, {**OK_FIELDS, "category": ["x"]}, "ok"),
        (rid, {**OK_FIELDS, "target": ["x"]}, "ok"),
        (rid, {**OK_FIELDS, "language": "en"}, "ok"),
        (rid, {**OK_FIELDS, "is_complaint": "yes"}, "ok"),
        (rid, {"category": ["цена"]}, "ok"),
    ]:
        with pytest.raises(ValueError):
            r.save(rid_, fields, status)
    assert not out.exists()


def start(reviews):
    hosts = set()
    srv = script.make_server(reviews, 0, hosts)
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


def test_server(paths):
    drafts, out = paths
    reviews = script.Reviews(drafts, out)
    srv, port = start(reviews)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/items") as r:
            raw = r.read().decode()
        items = json.loads(raw)
        assert len(items) == 10 and set(items[0]) == {"review_id", "product_name", "text", "hint", "saved"}
        for s in ("rating", "split", "seen"):
            assert s not in raw
        body = json.dumps({"review_id": items[0]["review_id"], "status": "ok", **OK_FIELDS})
        code, data = post(port, body)
        assert code == 200 and data == {"done": 1, "skipped": 0, "total": 10}
        code, _ = post(port, body, {"Origin": "http://evil.example"})
        assert code == 403
        code, data = post(port, "{не json")
        assert code == 400 and data["error"]
        code, data = post(port, json.dumps({"review_id": "nope", "status": "ok", **OK_FIELDS}))
        assert code == 400 and data["error"]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/items") as r:
            assert json.load(r)[0]["saved"]["status"] == "ok"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            assert "Правила" in r.read().decode()
    finally:
        srv.shutdown()
        srv.server_close()
