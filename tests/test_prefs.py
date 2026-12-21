from roastlm.prefs import is_held, make_pairs

ROWS = {"a": {"review_id": "a"}, "b": {"review_id": "b"}}


def item(rid, conds):
    return {"review_id": rid, "options": [{"key": k, "condition": c, "reply": f"{rid}{k}"} for k, c in zip("ABCDEFGH", conds)]}


def rated(rid, scores, **kw):
    return {"review_id": rid, "ratings": {k: {"funny": s} for k, s in zip("ABCDEFGH", scores)}, **kw}


def test_pairs_prefer_higher_marks_and_own_jokes():
    items = [item("a", ["train_main"] * 4 + ["L0_sample"] * 4), item("b", ["train_main"])]
    ratings = {"a": rated("a", [2, 0, 1, 0, 0, 0, 2, 0], own="моя"), "b": rated("b", [0])}
    pairs = make_pairs(items, ratings, ROWS)
    score = {"aA": 2, "aC": 1, "aG": 2, "моя": 3}
    assert len(pairs) == 4 and [p["kind"] for p in pairs].count("sample") == 2
    assert all(score.get(p["chosen"], 0) > score.get(p["rejected"], 0) for p in pairs)
    assert any(p["chosen"] == "моя" for p in pairs) and all(p["row"]["review_id"] == "a" for p in pairs)


def test_unmarked_or_flat_reviews_give_nothing():
    it = [item("a", ["train_main"] * 3)]
    assert make_pairs(it, {}, ROWS) == []
    assert make_pairs(it, {"a": rated("a", [2, 2, 2])}, ROWS) == []


def test_held_share_is_stable():
    held = [is_held(str(i)) for i in range(2000)]
    assert held == [is_held(str(i)) for i in range(2000)] and 0.12 < sum(held) / 2000 < 0.18
