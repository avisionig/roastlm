import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from neurons_edit import parse, plan


def test_parse():
    assert parse("base") == (0, "a", 0.0, None)
    assert parse("k50a0.5r3") == (50, "a", 0.5, 3)


def test_plan():
    mean, sd, norms = np.full((2, 60), 4.0), np.full((2, 60), 1.0), np.ones((2, 60))
    mean[1, 5] = -4.0
    neurons = [{"layer": 0, "index": 3, "r": -0.4}, {"layer": 1, "index": 5, "r": -0.3}]
    assert plan("base", neurons, mean, sd, norms) == []
    assert plan("k2a0.5", neurons, mean, sd, norms) == [(0, 3, 0.5), (1, 5, 1.5)]
    assert plan("k2a3", neurons, mean, sd, norms)[0][2] == 0.0
    assert plan("k2s1", neurons, mean, sd, norms) == [(0, 3, 0.75), (1, 5, 1.25)]
    control = plan("k2s1r0", neurons, mean, sd, norms)
    assert [(l, f) for l, _, f in control] == [(0, 0.75), (1, 1.25)]
    assert not {(l, j) for l, j, _ in control} & {(0, 3), (1, 5)}
