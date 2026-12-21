import importlib.util
import math
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "joke_trace_script", Path(__file__).resolve().parents[1] / "scripts" / "joke_trace.py")
jt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jt)


def test_jokeness_is_plus_minus_one_at_class_means():
    mj, mp = torch.tensor([3.0, 1.0]), torch.tensor([1.0, 1.0])
    d, mid = mj - mp, (mj + mp) / 2
    assert jt.jokeness(mj, mid, d).item() == 1.0
    assert jt.jokeness(mp, mid, d).item() == -1.0
    assert jt.jokeness(mid, mid, d).item() == 0.0


def test_jokeness_broadcasts_over_layers_and_positions():
    d, mid, h = torch.ones(3, 1, 4), torch.zeros(3, 1, 4), torch.ones(3, 5, 4)
    assert jt.jokeness(h, mid, d).shape == (3, 5)


def test_first_stable_top1():
    assert jt.first_stable_top1([False, True, False, True, True]) == 3
    assert jt.first_stable_top1([True, True, True]) == 0
    assert jt.first_stable_top1([True, True, False]) is None
    assert jt.first_stable_top1([]) is None


def test_segment_bounds():
    offsets = [(0, 3), (3, 8), (8, 12), (12, 16), (16, 22), (22, 25)]  # prompt = first 4 tokens, 16 chars
    assert jt.segment_bounds(offsets, (3, 12), 4, 16, 3) == (1, 5)
    assert jt.segment_bounds(offsets, (3, 12), 4, 16, None) == (1, 6)
    assert jt.segment_bounds(offsets, (3, 12), 4, 16, 9) == (1, 6)  # marker ends after the last token start


def test_pretty():
    assert jt.pretty("\n") == "⏎"
    assert jt.pretty(" слово") == "·слово"
    assert jt.pretty("a b") == "a b"


def test_rnd():
    assert jt.rnd({"a": [0.123456, float("nan")], "b": 3}) == {"a": [0.1235, None], "b": 3}
    assert math.isclose(jt.rnd(1.00004), 1.0)
