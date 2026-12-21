import pytest

from roastlm.option_c import align, field_matches, metrics, paired_bootstrap


def g(c=True, cat=("a",), tgt=("x",), lang="ru"):
    return {"is_complaint": c, "category": list(cat), "target": list(tgt), "language": lang}


def rec(i, gold, pred):
    return {"review_id": str(i), "gold": gold, "pred": pred}


def test_field_matches_none():
    assert field_matches(g(), None) == dict.fromkeys(["is_complaint", "language", "category", "target"], False)


def test_field_matches_sets():
    p = g(cat=("b", "a"))
    assert field_matches(g(cat=("a", "b")), p)["category"]
    assert not field_matches(g(cat=("a",)), p)["category"]
    assert all(field_matches(g(), g()).values())


def test_metrics_and_unsupported():
    recs = [
        rec(1, g(), g()),                      # perfect
        rec(2, g(), g(cat=("a", "b"))),        # extra category -> unsupported
        rec(3, g(), None),                     # invalid
        rec(4, g(c=False, cat=(), tgt=(), lang="kk"), g(c=False, cat=(), tgt=(), lang="kk")),
    ]
    m = metrics(recs)
    assert m["n"] == 4 and m["n_gold_complaints"] == 3
    assert m["valid_json"] == 0.75
    assert m["unsupported_claim_rate"] == pytest.approx(1 / 3)
    assert m["mean_em"] == pytest.approx((1 + 0.75 + 0 + 1) / 4)
    assert m["by_language"]["kk"] == {"n": 1, "mean_em": 1.0}
    assert m["by_language"]["ru"]["n"] == 3


def test_bootstrap():
    a = [1, 0.5, 0.75, 0.25, 1, 0]
    b = [0.5, 0.5, 1, 0, 0.75, 0.25]
    assert paired_bootstrap(a, b, 500, 1) == paired_bootstrap(a, b, 500, 1)
    r = paired_bootstrap(a, a, 200)
    assert r == {"diff": 0, "lo": 0, "hi": 0}


def test_align_error():
    a = [rec(1, g(), None)]
    with pytest.raises(ValueError):
        align(a, [rec(2, g(), None)])
    x, y = align([rec(2, g(), None), rec(1, g(), None)], [rec(1, g(), None), rec(2, g(), None)])
    assert [r["review_id"] for r in x] == ["1", "2"] == [r["review_id"] for r in y]
