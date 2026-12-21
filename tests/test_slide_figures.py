import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "slide_figures_script", Path(__file__).resolve().parents[1] / "scripts" / "slide_figures.py")
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)

NS = "{http://www.w3.org/2000/svg}"
AUC = {"L0": [0.6] * 12 + [1.0] * 14, "B0": [0.6 + 0.01 * i for i in range(26)]}
LAYERS = {"labels": [0.1 * (i / 25) + 0.8 * (i == 25) for i in range(26)],
          "reply_joke": [0.0] * 20 + [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
          "reply_polite": [0.0] * 20 + [0.2, 0.4, 0.6, 0.7, 0.8, 0.9]}
FINAL = {"joke": {"mean": 0.6, "lo": 0.55, "hi": 0.66}, "polite": {"mean": 0.98, "lo": 0.97, "hi": 0.99}}


def texts(svg):
    """(x0, x1, y_top, y_bottom, content) per text, widths estimated at 0.58 * font size per char."""
    out = []
    for t in ET.fromstring(svg).iter(NS + "text"):
        size, x, y, s = float(t.get("font-size")), float(t.get("x")), float(t.get("y")), t.text
        w = sf.est_w(s, size)
        a = {"start": x, "middle": x - w / 2, "end": x - w}[t.get("text-anchor")]
        out.append((a, a + w, y - size * 0.8, y, s))
    return out


def figures():
    return [sf.fig_layers_scheme(), sf.fig_decision_by_layer(AUC, 210),
            sf.fig_words_by_layer(LAYERS, 60, 150), sf.fig_confidence(FINAL, 150, 60)]


def test_fmt_decimal_comma():
    assert sf.fmt(0.98) == "0,98"
    assert sf.fmt(1, 1) == "1,0"


def test_scale():
    assert sf.scale(0.5, 0, 1, 10, 20) == 15
    assert sf.scale(0, 0, 1, 100, 0) == 100


def test_polyline_points():
    assert sf.polyline_points([0, 1], [0, 1], (0, 1, 0, 10), (0, 1, 100, 0)) == "0.0,100.0 10.0,0.0"


def test_spread_labels():
    assert sf.spread_labels([0, 100], 34) == [0, 100]
    out = sf.spread_labels([100, 110, 105], 20)
    assert out[0] < out[2] < out[1]  # order of the inputs is kept
    assert min(b - a for a, b in zip(sorted(out), sorted(out)[1:])) >= 20 - 1e-9
    assert abs(sum(out) - 315) < 1e-9  # moved symmetrically, as little as possible


def test_token_groups():
    # prompt: 2 tokens, 10 chars; answer starts at char 10: '{"a": 1, "reply": "hi"}'
    offsets = [(0, 5), (5, 10), (10, 14), (14, 24), (24, 26), (26, 29), (29, 31)]
    lab, rep = sf.token_groups(offsets, 2, 10, 14, 19)  # marker ends at 24, reply ends at char 29
    assert lab == [2, 3] and rep == [4, 5]


def test_bootstrap_mean():
    mu, lo, hi = sf.bootstrap_mean([0.5, 0.6, 0.7, 0.8])
    assert abs(mu - 0.65) < 1e-9 and lo <= mu <= hi
    assert sf.bootstrap_mean([0.3] * 5) == (0.3, 0.3, 0.3) or abs(sf.bootstrap_mean([0.3] * 5)[1] - 0.3) < 1e-9
    assert sf.bootstrap_mean([0.1, 0.9]) == sf.bootstrap_mean([0.1, 0.9])  # seeded


def test_figures_parse_and_have_titles():
    titles = ["Модель рано решает", "К 12-му слою", "Метки готовы раньше", "В словах шутки"]
    for svg, title in zip(figures(), titles):
        ET.fromstring(svg)
        assert title in svg


def test_figures_fit_and_no_text_overlap():
    for svg in figures():
        ts = texts(svg)
        for a in ts:
            assert a[1] <= 1560 and a[0] >= 0, a
        for i, a in enumerate(ts):
            for b in ts[i + 1:]:
                assert not (a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]), (a, b)


def test_numbers_use_decimal_comma():
    for svg in figures():
        for _, _, _, _, s in texts(svg):
            assert not re.search(r"\d\.\d", s), s
