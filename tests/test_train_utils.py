import pytest
import torch

from roastlm.modeling import mask_labels, pad_right


def test_mask_labels():
    assert mask_labels([2, 5, 6], [2, 5, 6, 7, 8, 106]) == [-100, -100, -100, 7, 8, 106]


def test_mask_labels_prefix_mismatch():
    with pytest.raises(ValueError):
        mask_labels([2, 5], [2, 9, 7])


def test_pad_right():
    ids, mask, labels = pad_right([([2, 5, 7], [-100, -100, 7]), ([2, 7], [-100, 7])], pad_id=0)
    assert ids.tolist() == [[2, 5, 7], [2, 7, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert labels.tolist() == [[-100, -100, 7], [-100, 7, -100]]
    assert ids.dtype == torch.long


def test_lr_schedule():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("train_lora", pathlib.Path(__file__).parents[1] / "scripts/train_lora.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f = mod.lr_factor
    assert f(0, 100, 5) == pytest.approx(0.2) and f(4, 100, 5) == 1.0 and f(5, 100, 5) == 1.0
    assert f(100, 100, 5) == pytest.approx(0.0, abs=1e-9)


def test_reply_versions_rotate():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("tl", Path(__file__).resolve().parents[1] / "scripts/train_lora.py")
    tl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tl)
    v = tl.reply_versions({"reply": "a", "reply_variants": ["b", "c", "d"], "x": 1})
    assert [r["reply"] for r in v] == ["a", "b", "c", "d"] and all(r["x"] == 1 for r in v)
    assert sorted(tl.pick_version(v, e, 7)["reply"] for e in range(4)) == ["a", "b", "c", "d"]
    one = tl.reply_versions({"reply": "a"})
    assert all(tl.pick_version(one, e, 3)["reply"] == "a" for e in range(4))
