import numpy as np
import pytest

from roastlm import neuronlab as nl
from roastlm import student


def test_extract_reply():
    assert nl.extract_reply('Привет, мир" , "x"') == "Привет, мир"
    assert nl.extract_reply('Он сказал \\"да\\" и ушёл\\n"}') == 'Он сказал "да" и ушёл'
    assert nl.extract_reply("  пробелы  \"") == "пробелы"
    assert nl.extract_reply("нет кавычки") is None
    assert nl.extract_reply('экранир \\"') is None
    assert nl.extract_reply('"') is None
    assert nl.has_close('a\\\\"') and not nl.has_close('a\\"')


def test_prefix_matches_target_json():
    row = {"is_complaint": True, "category": ["качество"], "target": ["товар"], "language": "ru", "reply": 'Он "ок".'}
    p = nl.reply_prefix(row)
    assert p.endswith('"reply": "') and student.target_json(row).startswith(p)
    assert nl.escape_reply('Он "ок".') == 'Он \\"ок\\".\"'


def test_centre_and_keep():
    review = np.array([0, 0, 0, 1, 1, 2, 3, 3])
    y = np.array([1.0, 2, 3, 5, 7, 4, 2, 2])
    x = np.stack([y, y * 2], 1).copy()
    nl.centre(x, review)
    assert np.allclose(x[:3, 0], [-1, 0, 1]) and np.allclose(x[3:5, 1], [-2, 2]) and x[5, 0] == 0
    for s, e in nl.blocks(review):
        assert np.allclose(x[s:e].mean(0), 0)
    assert nl.keep_rows(review, y).tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    with pytest.raises(ValueError):
        nl.blocks(np.array([0, 1, 0]))


def test_pair_accuracy_ties():
    review = np.array([0, 0, 0, 1, 1])
    y = np.array([1, 2, 2, 5, 3])
    # review 0: pairs (0,1) (0,2) untied, (1,2) tied in y; review 1: one pair
    assert nl.pair_accuracy([1, 2, 3, 9, 1], y, review) == 1.0
    assert nl.pair_accuracy([3, 2, 1, 1, 9], y, review) == 0.0
    # all predictions tied: every untied pair counts 0.5
    assert nl.pair_accuracy([0, 0, 0, 0, 0], y, review) == 0.5
    # (0,1) right, (0,2) tie -> 0.5, (3,4) wrong
    assert nl.pair_accuracy([0, 1, 0, 0, 1], y, review) == pytest.approx((1 + 0.5 + 0) / 3)


def test_group_folds_no_leak():
    rng = np.random.default_rng(0)
    product = rng.integers(0, 30, 200).astype(str)
    fold = nl.group_folds(product, 5, 0)
    assert set(fold) == set(range(5))
    for p in set(product):
        assert len(set(fold[product == p])) == 1
    with pytest.raises(ValueError):
        nl.group_folds(["a", "b"], 5)


def synth(signal, nrev=70, per=6, L=2, W=40, seed=0):
    rng = np.random.default_rng(seed)
    N = nrev * per
    review = np.repeat(np.arange(nrev), per)
    product = np.repeat(np.arange(nrev) % 15, per).astype(str)
    X = rng.normal(size=(N, L * W)).astype(np.float32) + rng.normal(size=(nrev, 1))[review] * 3
    R = rng.normal(size=(N, L * 8)).astype(np.float32)
    y = rng.normal(size=N)
    if signal:
        y = X[:, 5] - X[:, W + 7] + 0.5 * rng.normal(size=N)  # neurons 5 of layer 0 and 7 of layer 1
        R[:, 3] += y
    ntok, lp = rng.integers(5, 30, N), rng.normal(size=N)
    return X, R, y, review, product, ntok, lp


def test_planted_signal_and_noise():
    X, R, y, review, product, ntok, lp = synth(True)
    res = nl.analyse(X, R, y, review, product, ntok, lp, 40, 8, ks=(2, 10), nperm=10)
    best = res["raw"]["neurons"]["all"]["k2"]
    assert best["acc"] > 0.8 and best["acc"] > best["null_p95"] + 0.1
    assert res["raw"]["resid"]["max_layers"]["dir"]["acc"] > 0.6
    assert res["confound_adjusted"]["neurons"]["all"]["k2"]["acc"] > 0.8
    X, R, y, review, product, ntok, lp = synth(False, nrev=150, seed=1)
    res = nl.analyse(X, R, y, review, product, ntok, lp, 40, 8, ks=(2, 10), nperm=10)
    for k in ("k2", "k10"):
        assert abs(res["raw"]["neurons"]["all"][k]["acc"] - 0.5) < 0.06
    assert abs(res["raw"]["neurons"]["all"]["k10"]["null_mean"] - 0.5) < 0.05


def test_top_neurons_finds_planted():
    X, R, y, review, *_ = synth(True)
    nl.centre(X, review)
    top = nl.top_neurons(X, nl.centre(y.copy(), review), 40, 2)
    assert {(t["layer"], t["index"]) for t in top} == {(0, 5), (1, 7)}


def samples():
    return [{"review_id": f"r{i}", "product_id": "p", "product_name": f"T{i}", "text": f"текст {i}",
             "replies": [f"ответ {i}.{j}" for j in range(2 + i % 3)]} for i in range(7)]


def test_judge_round_trip():
    s = samples()
    texts, key = nl.judge_prep(s, 3)
    assert sorted(texts) == ["a0", "a1", "a2", "b0", "b1", "b2"]
    assert all(len(v) <= 3 for v in key.values()) and "R003" in key["a0"]
    assert "оценк" not in texts["a0"] and "Товар: T" in texts["a0"]
    assert [key["a0"], key["b0"]] != [key["b0"], key["a0"]]
    # a judge that scores a reply by its true index: score = 1 + 0.5 * j (a), 10 - j (b)
    outs = {}
    for f, names in key.items():
        outs[f] = {n: [(1 + 0.5 * j) if f[0] == "a" else 10 - j for j in k["replies"]] for n, k in names.items()}
        for n, k in names.items():  # the text shown in this order matches the key
            i = k["review_index"]
            shown = [s[i]["replies"][j] for j in k["replies"]]
            for pos, r in enumerate(shown, 1):
                assert f"  {pos}. {r}" in texts[f]
    scores = nl.judge_join(key, outs, [len(r["replies"]) for r in s])
    for rev in scores:
        assert [p[0] for p in rev] == [1 + 0.5 * j for j in range(len(rev))]
        assert [p[1] for p in rev] == [10 - j for j in range(len(rev))]
    agree, both, total = nl.pair_agreement(scores)
    assert agree == 0.0 and both == total
    assert nl.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    outs["a0"]["R001"] = outs["a0"]["R001"][:-1]
    with pytest.raises(ValueError):
        nl.judge_join(key, outs, [len(r["replies"]) for r in s])
    outs["a0"]["R001"] = [11] * len(key["a0"]["R001"]["replies"])
    with pytest.raises(ValueError):
        nl.judge_join(key, outs, [len(r["replies"]) for r in s])
