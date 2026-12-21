import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from roastlm.collect import Store, mask_pii, normalize, parse_page, select

spec = importlib.util.spec_from_file_location(
    "collect_script", Path(__file__).resolve().parents[1] / "scripts" / "collect.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def review(stars, text, label="Комментарий: ", extra=""):
    return (f'<div class="reviews__review"><header class="reviews__review-meta">'
            f'<div class="rating  _{stars}0"></div><div class="reviews__author">Сидор К.</div>'
            f'<div class="reviews__date">18.12.2026</div></header>'
            f'<div class="reviews__review-text"><p><b>{label}</b>{text}</p>{extra}'
            f'<footer class="reviews__like-rating"><p>0 человек посчитал отзыв полезным</p></footer>'
            f'</div></div>')


def page(reviews, pid="123456", name="Тестовый чай, 100 г"):
    return (f'<div class="item__sku">Код товара: {pid}</div><h1 class="item__heading">{name}</h1>'
            + "".join(reviews))


def test_parse_basic():
    reply = '<div class="seller"><p>Ответ продавца: спасибо</p></div>'
    extra = "<p><b>Достоинства: </b>вкусный  чай</p><p><b>Недостатки: </b>дорогой</p>"
    html = page([review(5, "Отличный   чай", extra=extra + reply), review(1, "Ужасно")])
    r = parse_page(html)
    assert r["product_id"] == "123456"
    assert r["product_name"] == "Тестовый чай, 100 г"
    assert r["reviews"][0] == {"rating": 5, "text": "Отличный чай\nДостоинства: вкусный чай\nНедостатки: дорогой"}
    assert r["reviews"][1]["rating"] == 1
    dumped = json.dumps(r, ensure_ascii=False)
    for s in ("Сидор", "18.12.2026", "полезным", "продавца"):
        assert s not in dumped


def test_parse_id_from_link_and_errors():
    html = '<a href="/shop/p/chai-chernyj-555777/">x</a><h1 class="item__heading">Чай</h1>' + review(4, "хорошо")
    assert parse_page(html)["product_id"] == "555777"
    with pytest.raises(ValueError):
        parse_page("<html>ничего</html>")
    with pytest.raises(ValueError):
        parse_page('<div class="item__sku">Код товара: 1</div>')


def test_mask_pii():
    assert mask_pii("пишите a.b@mail.ru") == "пишите [email]"
    assert mask_pii("тел +7 (701) 123-45-67 и 8 777 123 45 67") == "тел [телефон] и [телефон]"
    assert mask_pii("карта 1234567890123") == "карта [номер]"
    for s in ("1 500 тг", "2 литра", "2026", "25 кг", "артикул 12345"):
        assert mask_pii(s) == s


def test_normalize():
    assert normalize("  Ұнады!!  Супер, 5/5 ") == "ұнады супер 5 5"


def test_store_dedup_and_privacy(tmp_path):
    store = Store(tmp_path)
    html = page([review(5, "Отличный чай"), review(5, "отличный чай!"), review(2, "ок"), review(1, "Плохой вкус")])
    res = store.add(parse_page(html))
    assert (res["added"], res["duplicates"], res["skipped"]) == (2, 1, 1)
    again = store.add(parse_page(html))
    assert again["added"] == 0
    other = store.add(parse_page(page([review(5, "Отличный чай")], pid="999", name="Другой")))
    assert other["added"] == 0 and other["duplicates"] == 1
    assert len(Store(tmp_path).pasted) == 2
    for f in ("pasted.jsonl", "reviews.jsonl"):
        content = (tmp_path / f).read_text("utf-8")
        assert "Сидор" not in content and "18.12.2026" not in content
        row = json.loads(content.splitlines()[0])
        assert set(row) == {"review_id", "product_id", "product_name", "rating", "text"}


def mk(n_low, n_high):
    rows = [{"review_id": f"l{i}", "rating": 1} for i in range(n_low)]
    return rows + [{"review_id": f"h{i}", "rating": 5} for i in range(n_high)]


def test_select():
    s = select(mk(8, 8))
    assert len(s) == 10 and sum(r["rating"] <= 3 for r in s) == 5
    s = select(mk(2, 20))
    assert len(s) == 10 and sum(r["rating"] <= 3 for r in s) == 2
    s = select(mk(20, 1))
    assert len(s) == 10 and sum(r["rating"] >= 4 for r in s) == 1
    assert len(select(mk(1, 2))) == 3
    rows = mk(7, 9)
    assert select(rows) == select(rows[::-1])


def test_progress(tmp_path):
    store = Store(tmp_path)
    store.add(parse_page(page([review(1, f"плохо номер {w}") for w in "абвгд"]
                              + [review(5, f"супер номер {w}") for w in "еёжзи"])))
    store.add(parse_page(page([review(5, f"класс вариант {w}") for w in "абвгдежз"], pid="2", name="Другой")))
    pr = store.progress()
    assert pr["complete"] == 1 and pr["total"] == 2 and pr["target"] == 50
    second = [p for p in pr["products"] if p["product_id"] == "2"][0]
    assert second["need_low"] == 5 and not second["complete"]


def test_progress_complete_rules(tmp_path):
    def one(sub, n_low, n_high):
        rs = [review(1, f"плохо слово {w}") for w in "абвгдежзик"[:n_low]]
        rs += [review(5, f"супер слово {w}") for w in "абвгдежзик"[:n_high]]
        store = Store(tmp_path / sub)
        store.add(parse_page(page(rs)))
        return store.progress()["products"][0]
    few_low = one("a", 2, 10)
    assert few_low["complete"] and few_low["need_low"] == 3
    only_low = one("b", 10, 0)
    assert not only_low["complete"] and only_low["need_high"] == 5


def start(tmp_path):
    # port 0 is bound first, then the allowed hosts are set from the real port
    hosts = set()
    srv = script.make_server(Store(tmp_path), 0, hosts)
    port = srv.server_address[1]
    hosts.update({f"localhost:{port}", f"127.0.0.1:{port}"})
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def post(port, body, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/paste", data=body.encode(), headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_server(tmp_path):
    srv, port = start(tmp_path)
    try:
        code, data = post(port, page([review(5, "Отличный чай")]))
        assert code == 200 and data["added"] == 1 and data["progress"]["total"] == 1
        code, _ = post(port, page([review(5, "Другой отзыв")]), {"Origin": "http://evil.example"})
        assert code == 403
        code, data = post(port, "<html>мусор</html>")
        assert code == 400 and data["error"]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/progress") as r:
            assert json.load(r)["total"] == 1
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            assert "Cmd+A" in r.read().decode()
    finally:
        srv.shutdown()
        srv.server_close()
