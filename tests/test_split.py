from collections import Counter

from roastlm.split import make_split, similar


def data(n_products=12, n_low=10, n_high=9):
    return [{"review_id": f"{p}-{i}", "product_id": str(p), "rating": 1 if i < n_low else 5,
             "text": f"{hash((p, i)) & 0xffffffffffff:x} {p * 7919 + i * 104729}"}
            for p in range(n_products) for i in range(n_low + n_high)]


def test_split_structure():
    reviews = data()
    rows, unused = make_split(reviews, n_unseen=3, train_only={"0"})
    assert len(rows) + len(unused) == len(reviews)
    products = {s: {r["product_id"] for r in rows if r["split"] == s} for s in {r["split"] for r in rows}}
    assert len(products["test_unseen"]) == 3
    assert not products["test_unseen"] & (products["train"] | products["val"] | products["test_seen"])
    assert all("0" not in products[s] for s in ("val", "test_seen", "test_unseen"))
    n = Counter(r["split"] for r in rows)
    assert (n["val"], n["test_seen"], n["test_unseen"]) == (24, 24, 30)
    low = Counter(r["split"] for r in rows if r["rating"] <= 3)
    assert low["val"] == low["test_seen"] == 12 and low["test_unseen"] == 15


def test_split_is_deterministic_and_order_independent():
    reviews = data()
    key = lambda out: {r["review_id"]: r["split"] for r in out[0]}
    assert key(make_split(reviews)) == key(make_split(reviews[::-1]))


def test_near_duplicates_leave_train():
    reviews = data(n_products=4)
    rows, _ = make_split(reviews, n_unseen=1, train_only=set())
    held = next(r for r in rows if r["split"] == "test_unseen")
    copy = {"review_id": "copy", "product_id": "pet", "rating": 1, "text": held["text"] + "!"}
    rows, unused = make_split(reviews + [copy], n_unseen=1, train_only={"pet"})
    assert "copy" not in {r["review_id"] for r in rows}
    assert "copy" in {r["review_id"] for r in unused}


def test_similar():
    assert similar("Всё отлично, спасибо!", "все отлично спасибо")
    assert not similar("Привезли гнилые", "Привезли вовремя, спасибо")
