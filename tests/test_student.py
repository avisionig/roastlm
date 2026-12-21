import json

import pytest

from roastlm.student import (build_messages, macro_f1, parse_output, pick_shots, score,
                             target_json)


def row(rid="a1", complaint=True, cat="качество", target="товар", lang="ru", source="kaspi", **kw):
    return {"review_id": rid, "text": f"text {rid}", "product_name": "Хлеб", "rating": 1, "source": source,
            "is_complaint": complaint, "category": [cat], "target": [target], "language": lang,
            "reply": f"reply {rid}", **kw}


GOOD = '{"is_complaint": true, "category": ["цена"], "target": ["товар"], "language": "ru", "reply": "ок"}'


def test_target_json_order_and_unicode():
    s = target_json(row())
    assert "\n" not in s and "\\u" not in s
    assert list(json.loads(s)) == ["is_complaint", "category", "target", "language", "reply"]


def test_build_messages_zero_shot():
    (m,) = build_messages(row(), instruction="  INSTR \n")
    assert m["role"] == "user"
    assert m["content"] == "INSTR\n\nТовар: Хлеб\nОтзыв: text a1"
    assert "rating" not in m["content"].lower()


def test_build_messages_shots_instruction_once_no_rating():
    shots = [row("s1"), row("s2", complaint=False)]
    msgs = build_messages(row(), shots, instruction="INSTR")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert sum("INSTR" in m["content"] for m in msgs) == 1
    assert msgs[0]["content"].startswith("INSTR\n\n")
    assert msgs[2]["content"] == "Товар: Хлеб\nОтзыв: text s2"
    assert msgs[1]["content"] == target_json(shots[0])
    assert not any("rating" in m["content"].lower() for m in msgs)


def test_build_messages_real_prompt_and_missing_product():
    r = row()
    del r["product_name"]
    (m,) = build_messages(r)
    assert "JSON" in m["content"] and "Товар: не указан" in m["content"]


def test_parse_ok_fences_and_text_around():
    assert parse_output(GOOD)["category"] == ["цена"]
    assert parse_output(f"Вот:\n```json\n{GOOD}\n```\nготово") is not None
    assert parse_output(GOOD + " {junk") is not None


def test_parse_braces_inside_strings():
    s = '{"is_complaint": false, "category": ["прочее"], "target": ["прочее"], "language": "kk", "reply": "a } b { \\" }"}'
    assert parse_output(s)["reply"] == 'a } b { " }'


@pytest.mark.parametrize("bad", [
    "no json", "{", "[1]", '{"a": 1',
    GOOD.replace('"цена"', '"погода"'),
    GOOD.replace('"ru"', '"en"'),
    GOOD.replace('"товар"', '"курьер2"'),
    GOOD.replace('"target": ["товар"], ', ""),
    GOOD.replace("true", '"true"'),
    GOOD.replace("true", "1"),
    GOOD.replace('"ок"', '""'),
    GOOD.replace('"ок"', "5"),
])
def test_parse_invalid(bad):
    assert parse_output(bad) is None


def test_parse_first_object_only():
    assert parse_output('{"x": 1} ' + GOOD) is None


def mk(g, p):
    pred = None if p is None else {**{k: g[k] for k in ("is_complaint", "category", "target", "language")}, **p}
    return pred


def test_score_hand_computed():
    rows = [
        row("1", True, "качество", "товар", "ru"),
        row("2", True, "доставка", "курьер", "ru"),
        row("3", False, "прочее", "прочее", "kk"),
        row("4", True, "доставка", "курьер", "kk"),
    ]
    preds = [
        mk(rows[0], {}),                                   # all right
        mk(rows[1], {"category": ["качество"]}),             # category wrong
        mk(rows[2], {"is_complaint": True}),               # complaint wrong
        None,                                              # invalid
    ]
    s = score(rows, preds)
    assert s["n"] == 4 and s["n_complaints"] == 3
    assert s["n_category"] == {"доставка": 2, "качество": 1}
    assert s["json_valid"] == 0.75
    # is_complaint: True gold [1,1,0,1], pred [T,T,T,None]: True tp=2 fn=1 fp=1 -> 4/6; False tp=0 -> 0
    assert s["f1_is_complaint"] == pytest.approx((4 / 6 + 0) / 2)
    # language: gold [ru,ru,kk,kk], pred [ru,ru,kk,None]: ru f1=1; kk tp=1 fn=1 -> 2/3
    assert s["f1_language"] == pytest.approx((1 + 2 / 3) / 2)
    # category on complaints 1,2,4: gold [кач,дос,дос], pred [кач,кач,None]
    # кач tp=1 fp=1 -> 2/3; дос tp=0 -> 0
    assert s["f1_category"] == pytest.approx((2 / 3 + 0) / 2)
    # target: gold [тов,кур,кур], pred [тов,кур,None]: тов 1; кур tp=1 fn=1 -> 2/3
    assert s["f1_target"] == pytest.approx((1 + 2 / 3) / 2)
    four = [s["f1_is_complaint"], s["f1_language"], s["f1_category"], s["f1_target"]]
    assert s["mean_f1"] == pytest.approx(sum(four) / 4)


def test_score_all_invalid():
    rows = [row("1"), row("2", False, "прочее", "прочее", "kk")]
    s = score(rows, [None, None])
    assert s["json_valid"] == 0 and s["mean_f1"] == 0


def test_macro_f1_perfect():
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0


def pool():
    rows = []
    for i in range(6):
        rows += [row(f"q{i}", True, "качество", lang="ru"), row(f"d{i}", True, "доставка", lang="ru"),
                 row(f"s{i}", True, "обслуживание", lang="ru"), row(f"n{i}", False, "прочее", lang="ru"),
                 row(f"k{i}", False, "прочее", lang="kk")]
    rows.append(row("zz", True, "качество", lang="ru", source="kazsandra"))
    return rows


def test_pick_shots_deterministic_and_shape():
    a = pick_shots(pool())
    b = pick_shots(list(reversed(pool())))
    assert [r["review_id"] for r in a] == [r["review_id"] for r in b]
    assert len({r["review_id"] for r in a}) == 5
    assert [r["is_complaint"] for r in a] == [True, False, True, False, True]
    assert (a[0]["category"], a[2]["category"], a[4]["category"]) == (["качество"], ["доставка"], ["обслуживание"])
    assert (a[1]["language"], a[3]["language"], a[4]["language"]) == ("ru", "kk", "ru")
    assert all(r["source"] == "kaspi" for r in a)


def test_pick_shots_prefers_kk_service():
    rows = pool() + [row("sk", True, "обслуживание", lang="kk")]
    assert pick_shots(rows)[4]["review_id"] == "sk"


def test_pick_shots_missing_slot():
    with pytest.raises(ValueError):
        pick_shots([r for r in pool() if r["category"] != ["доставка"]])
