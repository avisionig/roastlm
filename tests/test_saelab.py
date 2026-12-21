import json

import pytest
import torch

from roastlm import saelab as S


def test_refusal_direction_orthogonalised():
    torch.manual_seed(0)
    good, bad = torch.randn(3, 16) + 2, torch.randn(3, 16) - 1
    r = S.refusal_direction(good, bad)
    assert r.shape == (3, 16)
    assert torch.allclose(r.norm(dim=-1), torch.ones(3), atol=1e-6)
    assert torch.allclose((r * torch.nn.functional.normalize(good, dim=-1)).sum(-1), torch.zeros(3), atol=1e-6)
    # manual: 1-d case
    d = bad[0] - good[0]
    d = d / d.norm()
    g = good[0] / good[0].norm()
    d = d - (d @ g) * g
    assert torch.allclose(r[0], d / d.norm(), atol=1e-5)


def test_projection_share():
    r = torch.tensor([1.0, 0, 0, 0])
    diff = torch.tensor([[3.0, 4.0, 0, 0], [0, 0, 0, 0.0]])
    assert S.projection_share(diff, r) == pytest.approx(9 / 25)
    assert S.projection_share(diff, torch.tensor([2.0, 0, 0, 0])) == pytest.approx(9 / 25)  # direction is normalised
    assert S.projection_share(torch.randn(5000, 64), torch.randn(64)) == pytest.approx(1 / 64, rel=0.2)


def test_pair_accumulator_chunks_match_direct():
    torch.manual_seed(1)
    x, y, r = torch.randn(50, 8) + 3, torch.randn(50, 8) + 3, torch.randn(8)
    acc = S.PairAccumulator(r)
    acc.update(x[:20], y[:20])
    acc.update(x[20:], y[20:])
    res = acc.result()
    diff = y - x
    assert res["rel_change"] == pytest.approx(float((diff.norm(dim=-1) / x.norm(dim=-1)).mean()), rel=1e-5)
    assert res["refusal_share"] == pytest.approx(S.projection_share(diff, r), rel=1e-5)
    m = diff.mean(0)
    assert res["cos_mean_diff_refusal"] == pytest.approx(float(m @ S.unit(r) / m.norm()), rel=1e-4)


def make_sae(d=4, n=6):
    torch.manual_seed(2)
    return S.JumpReLUSAE(torch.randn(d, n), torch.randn(n), torch.rand(n), torch.randn(n, d), torch.randn(d))


def test_jumprelu_encode_decode():
    sae = make_sae()
    sae.check(4, 6)
    x = torch.randn(10, 4)
    pre = x @ sae.w_enc + sae.b_enc
    z = sae.encode(x)
    for i in range(10):
        for j in range(6):
            want = pre[i, j] if pre[i, j] > sae.threshold[j] else 0.0
            assert z[i, j] == pytest.approx(float(want))
    assert (z != 0).any() and (z == 0).any()
    assert torch.allclose(sae.decode(z), z @ sae.w_dec + sae.b_dec)
    with pytest.raises(ValueError):
        sae.check(5, 6)


def test_sae_load(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from roastlm import config as C
    monkeypatch.setattr(C, "D_SAE", 6)
    monkeypatch.setattr(C, "D_MODEL", 4)
    sae = make_sae()
    d = tmp_path / "resid_post" / C.sae_id(7)
    d.mkdir(parents=True)
    save_file({"w_enc": sae.w_enc, "b_enc": sae.b_enc, "threshold": sae.threshold, "w_dec": sae.w_dec,
               "b_dec": sae.b_dec}, str(d / "params.safetensors"))
    cfg = {"architecture": "jump_relu", "width": 6, "hf_hook_point_out": "model.layers.7.output"}
    (d / "config.json").write_text(json.dumps(cfg))
    got = S.JumpReLUSAE.load(tmp_path, 7)
    assert torch.equal(got.w_enc, sae.w_enc)
    cfg["hf_hook_point_out"] = "model.layers.8.output"
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        S.JumpReLUSAE.load(tmp_path, 7)


def test_feature_stats_and_fidelity_vs_direct():
    sae = make_sae()
    torch.manual_seed(3)
    x = torch.randn(37, 4)
    z = sae.encode(x)
    fs = S.FeatureStats(6)
    fid = S.Fidelity(4)
    for i in range(0, 37, 10):
        zc = z[i:i + 10]
        fs.update(zc)
        fid.update(x[i:i + 10], sae.decode(zc), zc)
    assert torch.allclose(fs.rate(), (z != 0).float().mean(0))
    assert torch.allclose(fs.mean(), z.mean(0), atol=1e-6)
    xhat = sae.decode(z)
    want = 1 - ((x - xhat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    res = fid.result()
    assert res["evr"] == pytest.approx(float(want), rel=1e-4)
    assert res["l0"] == pytest.approx(float((z != 0).sum(-1).float().mean()))


def test_top_features_eligibility():
    ma = torch.tensor([0.0, 1.0, 5.0, 0.0, 2.0])
    mb = torch.tensor([9.0, 3.0, 1.0, 0.5, 2.0])
    ra = torch.tensor([0.0, 0.5, 0.5, 0.0005, 0.2])
    rb = torch.tensor([0.0005, 0.5, 0.5, 0.0009, 0.2])  # features 0 and 3 are below 0.1% in both
    cos = torch.arange(5).float() / 10
    out = S.top_features(ma, mb, ra, rb, cos, k=2, min_rate=0.001)
    assert out["n_eligible"] == 3
    assert [f["feature"] for f in out["increase"]] == [1, 4]
    assert [f["feature"] for f in out["decrease"]] == [2, 4]
    f = out["increase"][0]
    assert (f["mean_a"], f["mean_b"], f["rate_a"], f["rate_b"], f["dec_cos_refusal"]) == (1.0, 3.0, 0.5, 0.5, pytest.approx(0.1))
    # one condition firing on at least 0.1% is enough
    rb2 = torch.tensor([0.001, 0.5, 0.5, 0.0009, 0.2])
    assert S.top_features(ma, mb, ra, rb2, cos, k=1)["increase"][0]["feature"] == 0


def test_pearson():
    a = torch.tensor([1.0, 2, 3, 4])
    assert S.pearson(a, 2 * a + 1) == pytest.approx(1.0)
    assert S.pearson(a, -a) == pytest.approx(-1.0)
    assert S.pearson(a, torch.ones(4)) != S.pearson(a, torch.ones(4))  # nan


def test_auc():
    assert S.auc(torch.tensor([3.0, 4]), torch.tensor([1.0, 2])) == 1.0
    assert S.auc(torch.tensor([1.0, 2]), torch.tensor([3.0, 4])) == 0.0
    assert S.auc(torch.tensor([1.0, 3]), torch.tensor([2.0, 2])) == 0.5
    assert S.auc(torch.tensor([1.0]), torch.tensor([1.0])) == 0.5
    with pytest.raises(ValueError):
        S.auc(torch.tensor([]), torch.tensor([1.0]))


def test_boundary_index():
    text = "инструкция один два Товар: молоко Отзыв: плохо"
    enc = lambda s: [hash(w) % 1000 for w in s.split()]
    assert S.boundary_index(enc, text, "Товар:") == 3

    def bad(s):  # tokenisation merges across the boundary
        return [hash(w) % 1000 for w in s.replace("два Товар:", "дваТовар:").split()] if s.startswith("инс") and "Товар" in s \
            else [hash(w) % 1000 for w in s.split()]
    with pytest.raises(ValueError):
        S.boundary_index(bad, text, "Товар:")
    with pytest.raises(ValueError):
        S.boundary_index(enc, text, "Нету:")
