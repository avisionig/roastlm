from roastlm.auto import clean, compose, drop_similar
from roastlm.collect import review_id


def raw(**kw):
    row = {"review_id": "x", "product_id": "1", "product_name": "Чай", "category": "Еда", "rating": 1,
           "plus": "", "minus": "", "text": "очень плохой чай совсем не вкусный"}
    return {**row, **kw}


def test_compose():
    assert compose({"text": "  Плохо   очень ", "plus": "вкус", "minus": "цена  высокая"}) == \
        "Плохо очень\nДостоинства: вкус\nНедостатки: цена высокая"
    assert compose({"text": None, "plus": " ", "minus": "дорого"}) == "Недостатки: дорого"
    assert compose({"text": "", "plus": None, "minus": None}) == ""


def test_clean_reasons_and_kept():
    rows = [raw(product_id="9"), raw(rating=4), raw(text="плохо", minus="дорого"),
            raw(), raw(text="ОЧЕНЬ плохой чай, совсем не вкусный!"), raw(product_id="2", plus="вкус", text="а б в г д")]
    out, n = clean(rows, skip_products={"9"})
    assert dict(n) == {"known_product": 1, "high_rating": 1, "short": 1, "kept": 2, "duplicate": 1}
    text = "очень плохой чай совсем не вкусный"
    assert out[0] == {"review_id": review_id("1", text), "product_id": "1", "product_name": "Чай",
                      "category": "Еда", "rating": 1, "text": text, "source": "kaspi_auto"}
    assert out[1]["text"] == "а б в г д\nДостоинства: вкус"


def test_clean_short_counts_only_text_and_minus():
    out, n = clean([raw(text="плохо", minus="", plus="много слов в достоинствах тут")])
    assert not out and n["short"] == 1


def test_clean_masks_pii():
    out, _ = clean([raw(text="звоните +7 701 123 45 67 очень плохой товар")])
    assert out[0]["text"] == "звоните [телефон] очень плохой товар"


def test_clean_known_texts():
    out, n = clean([raw()], known_texts=["Очень плохой чай, совсем не вкусный."])
    assert not out and n["duplicate"] == 1


def test_drop_similar():
    a = {"text": "очень плохой чай совсем не вкусный и дорогой"}
    b = {"text": "Очень плохой чай, совсем не вкусный и дорогой!!"}
    c = {"text": "доставка задержалась на две недели, курьер грубил"}
    out, dropped = drop_similar([a, b, c])
    assert out == [a, c] and dropped == 1
    assert drop_similar([b, a])[0] == [b]
