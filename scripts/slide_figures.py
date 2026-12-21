"""Four presentation-ready figures (16:9 SVG + PNG) on how the tuned 1B (L0) decides to joke.

measure: one teacher-forced pass over the stored test answers, logit-lens probability of the actual next token per layer
         (labels vs reply words, jokes vs polite) -> runs/slides/slide_data.json. Needs the model.
draw:    runs/trace/trace.json + slide_data.json -> runs/slides/0N_*.svg and .png. No model.
"""
import argparse
import html
import json
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from roastlm.runlog import log_run

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/slides"
GEN = "L0plus_r16_s0"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
N_LAYERS = 26

BLUE, ORANGE, GRAY, LIGHT = "#257de0", "#f47230", "#878787", "#efefef"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
FONT = "-apple-system, 'Helvetica Neue', Arial, sans-serif"
RIGHT_LIMIT = 1560

# (first_layer, last_layer, title, subtitle, colour, side)
STAGES = [
    (0, 11, "Читает отзыв", "решения ещё нет", GRAY, "above"),
    (12, 12, "Решает: шутка или вежливо", "слой 12", BLUE, "below"),
    (17, 24, "Проставляет метки", "уверенно", BLUE, "above"),   # labels: lens probability 0.18 at layer 16, 0.64 at 17
    (22, 25, "Подбирает слова шутки", "неуверенно", ORANGE, "below"),  # joke words: 0.17 at 21, 0.25 at 22, 0.67 at 25
]


# ---------- pure helpers ----------

def fmt(x, digits=2):
    """Number with a decimal comma."""
    return f"{x:.{digits}f}".replace(".", ",")


def scale(v, v0, v1, p0, p1):
    """Linear map of v from [v0, v1] to [p0, p1]."""
    return p0 + (v - v0) * (p1 - p0) / (v1 - v0)


def polyline_points(xs, ys, xr, yr):
    """SVG points string. xr / yr: (v0, v1, p0, p1) for scale()."""
    return " ".join(f"{scale(x, *xr):.1f},{scale(y, *yr):.1f}" for x, y in zip(xs, ys))


def spread_labels(ys, min_gap):
    """Label positions at least min_gap apart, same order as ys, total squared move minimal (pool adjacent violators)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    blocks = []  # [sum, count] of ys[i] - k * min_gap, merged until non-decreasing
    for k, i in enumerate(order):
        blocks.append([ys[i] - k * min_gap, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    flat = [s / c for s, c in blocks for _ in range(c)]
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = flat[k] + k * min_gap
    return out


def token_groups(offsets, n_prompt, answer_offset, marker_end, reply_end):
    """Token indices (into prompt+answer) of the answer part before the reply text and of the reply text itself.
    offsets: char (start, end) per token; marker_end / reply_end: char positions inside the answer
    (just after the opening quote of the reply / start of the final closing quote and brace)."""
    cut, stop = answer_offset + marker_end, answer_offset + reply_end
    labels, reply = [], []
    for i in range(n_prompt, len(offsets)):
        s = offsets[i][0]
        if s < cut:
            labels.append(i)
        elif s < stop:
            reply.append(i)
    return labels, reply


def bootstrap_mean(values, n=2000, seed=0):
    """(mean, lo, hi): mean and 95% percentile bootstrap interval over items."""
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(values) / k, means[int(0.025 * n)], means[int(0.975 * n) - 1]


# ---------- svg building blocks ----------

def est_w(s, size):
    """Rough text width in px."""
    return 0.58 * size * len(s)


def T(x, y, s, size=24, weight=400, fill=INK, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{html.escape(s)}</text>')


def frame(title, subtitle, note, body):
    # shrink the title if the rough estimate would run past the right margin
    size = min(44, int((RIGHT_LIMIT - 80) / (0.58 * len(title))))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" '
             f'font-family="{html.escape(FONT)}">',
             '<rect x="0" y="0" width="1600" height="900" fill="#ffffff"/>',
             T(80, 90, title, size, 600)]
    if subtitle:
        parts.append(T(80, 140, subtitle, 26, 400, MUTED))
    parts += body
    parts.append(T(80, 860, note, 20, 400, MUTED))
    parts.append("</svg>")
    return "\n".join(parts)


def swatch(x, y, colour, size=22):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{size}" height="{size}" rx="4" fill="{colour}"/>'


# ---------- figure 1 ----------

def fig_layers_scheme(stages=STAGES):
    x0, pitch, cy, ch = 80, 1440 / N_LAYERS, 430, 70
    body = []
    colour_of = {}
    for a, b, _, _, col, _ in stages:
        if a == b:
            colour_of[a] = col
    for l in range(N_LAYERS):
        body.append(f'<rect x="{x0 + l * pitch + 2:.1f}" y="{cy}" width="{pitch - 4:.1f}" height="{ch}" rx="8" '
                    f'fill="{colour_of.get(l, LIGHT)}"/>')
        if l in (0, 5, 10, 12, 15, 20, 25):
            body.append(T(x0 + (l + 0.5) * pitch, cy + 45, str(l), 24, 400, INK, "middle"))
    for a, b, title, sub, col, side in stages:
        bx0, bx1 = x0 + a * pitch + 2, x0 + (b + 1) * pitch - 2
        mid = (bx0 + bx1) / 2
        subtitle = sub if a == b else f"слои {a}–{b} · {sub}"
        w = max(est_w(title, 30), est_w(subtitle, 24)) + 44
        bx = min(max(mid - w / 2, 80), 1520 - w)
        if side == "above":
            bar_y, box_y, y_from, y_to = cy - 22, 215, cy - 22, 215 + 110
        else:
            bar_y, box_y, y_from, y_to = cy + ch + 14, 600, cy + ch + 14 + 8, 600
        body.append(f'<rect x="{bx0:.1f}" y="{bar_y}" width="{bx1 - bx0:.1f}" height="8" rx="4" fill="{col}"/>')
        body.append(f'<line x1="{mid:.1f}" y1="{y_from}" x2="{mid:.1f}" y2="{y_to}" stroke="{col}" stroke-width="2" '
                    'stroke-dasharray="8 6"/>')
        body.append(f'<rect x="{bx:.1f}" y="{box_y}" width="{w:.1f}" height="110" rx="12" fill="#ffffff" '
                    f'stroke="{col}" stroke-width="3"/>')
        body.append(T(bx + 22, box_y + 46, title, 30, 600))
        body.append(T(bx + 22, box_y + 86, subtitle, 24, 400, MUTED))
    lx = 112 + est_w("решено уверенно", 24) + 60  # second legend item
    body.append(swatch(80, 770, BLUE) + T(112, 790, "решено уверенно", 24))
    body.append(swatch(lx, 770, ORANGE) + T(lx + 32, 790, "подбирается неуверенно", 24))
    return frame("Модель рано решает пошутить и поздно подбирает слова", None,
                 "gemma-3-1b + LoRA, 26 слоёв. Послойный трейс на отзывах теста.", body)


# ---------- line charts (figures 2, 3) ----------

PX0, PX1, PY0, PY1 = 150, 1120, 250, 720


def line_chart(title, subtitle, note, series, yr, yticks, xticks, vline=None):
    """series: (label, ys, colour, stroke_width, markers). yr = (ymin, ymax)."""
    xr = (0, N_LAYERS - 1, PX0, PX1)
    yv = (yr[0], yr[1], PY1, PY0)
    body = []
    for t in yticks:
        y = scale(t, *yv)
        body.append(f'<line x1="{PX0}" y1="{y:.1f}" x2="{PX1}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(T(PX0 - 18, y + 8, fmt(t, 1), 24, 400, MUTED, "end"))
    for t in xticks:
        body.append(T(scale(t, *xr), PY1 + 44, str(t), 24, 400, MUTED, "middle"))
    body.append(T((PX0 + PX1) / 2, PY1 + 92, "слой", 24, 400, MUTED, "middle"))
    if vline is not None:
        x = scale(vline, *xr)
        body.append(f'<line x1="{x:.1f}" y1="{PY0}" x2="{x:.1f}" y2="{PY1}" stroke="{GRAY}" stroke-width="2" '
                    'stroke-dasharray="8 6"/>')
        body.append(T(x, PY0 - 16, f"слой {vline}", 24, 400, INK, "middle"))
    for label, ys, col, sw, marks in series:
        pts = polyline_points(range(N_LAYERS), ys, xr, yv)
        body.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" '
                    'stroke-linejoin="round" stroke-linecap="round"/>')
        if marks:
            body += [f'<circle cx="{scale(i, *xr):.1f}" cy="{scale(y, *yv):.1f}" r="9" fill="{col}"/>'
                     for i, y in enumerate(ys)]
    ends = spread_labels([scale(s[1][-1], *yv) for s in series], 40)
    for (label, _, col, _, _), cy in zip(series, ends):
        body.append(swatch(PX1 + 24, cy - 11, col))
        body.append(T(PX1 + 58, cy + 9, label, 26))
    return frame(title, subtitle, note, body)


def fig_decision_by_layer(auc, n_test):
    return line_chart(
        "К 12-му слою модель уже знает, будет ли шутить",
        f"Насколько по активациям до первого слова ответа можно предсказать шутку (AUC, {n_test} отзывов теста)",
        "0,5 это угадывание, 1,0 безошибочно. Направление построено на val, проверено на тесте.",
        [("до обучения", auc["B0"], GRAY, 4, False), ("после обучения", auc["L0"], BLUE, 5, True)],
        (0.5, 1.0), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [0, 5, 10, 12, 15, 20, 25], vline=12)


def fig_words_by_layer(by_layer, n_joke, n_polite):
    return line_chart(
        "Метки готовы раньше, слова шутки появляются в самом конце",
        f"Вероятность токена, который модель в итоге напишет, по слоям (logit lens, {n_joke + n_polite} отзывов теста)",
        f"Среднее по отзывам. Шуток {n_joke}, вежливых ответов {n_polite}.",
        [("метки", by_layer["labels"], GRAY, 4, False),
         ("слова вежливого ответа", by_layer["reply_polite"], BLUE, 5, False),
         ("слова шутки", by_layer["reply_joke"], ORANGE, 5, False)],
        (0.0, 1.0), [0, 0.2, 0.4, 0.6, 0.8, 1.0], [0, 5, 10, 15, 20, 25])


# ---------- figure 4 ----------

def fig_confidence(final, n_joke, n_polite):
    bx0, bw, bh = 350, 1000, 110
    body = []
    for t in (0, 0.25, 0.5, 0.75, 1):
        x = bx0 + t * bw
        body.append(f'<line x1="{x:.1f}" y1="220" x2="{x:.1f}" y2="700" stroke="{GRID}" stroke-width="1"/>')
        body.append(T(x, 740, f"{t:g}".replace(".", ","), 24, 400, MUTED, "middle"))
    for name, key, col, yc in (("вежливый ответ", "polite", BLUE, 340), ("шутка", "joke", ORANGE, 570)):
        d = final[key]
        w = d["mean"] * bw
        y = yc - bh / 2
        body.append(T(bx0 - 28, yc + 11, name, 30, 400, INK, "end"))
        body.append(f'<path d="M{bx0},{y} h{w - 8:.1f} a8,8 0 0 1 8,8 v{bh - 16} a8,8 0 0 1 -8,8 h{-(w - 8):.1f} z" '
                    f'fill="{col}"/>')
        lo, hi = bx0 + d["lo"] * bw, bx0 + d["hi"] * bw
        body.append(f'<path d="M{lo:.1f},{yc} H{hi:.1f} M{lo:.1f},{yc - 16} v32 M{hi:.1f},{yc - 16} v32" '
                    f'stroke="{INK}" stroke-width="3" fill="none"/>')
        body.append(T(max(hi, bx0 + w) + 24, yc + 22, fmt(d["mean"]), 64, 600))
    return frame("В словах шутки модель уверена меньше, чем в вежливой фразе",
                 "Средняя вероятность слова ответа на выходе модели",
                 f"{n_polite} вежливых ответов и {n_joke} шуток на отзывах теста; отрезок: 95% интервал.", body)


# ---------- png ----------

def to_png(svg_path):
    png = svg_path.with_suffix(".png")
    if not Path(CHROME).exists():
        print(f"warning: Chrome not found, kept {svg_path.name} only")
        return False
    tmp = tempfile.mkdtemp()
    try:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--window-size=1600,900", f"--user-data-dir={tmp}", f"--screenshot={png.resolve()}",
                        f"file://{svg_path.resolve()}"], capture_output=True, timeout=60, check=True)
        return png.exists()
    except (subprocess.SubprocessError, OSError) as e:
        print(f"warning: PNG conversion failed for {svg_path.name}: {type(e).__name__}")
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- steps ----------

def measure(args):
    import torch
    from joke_trace import MARK, joined, lens_parts, load_model, read, residuals
    from roastlm import config as C
    from roastlm.modeling import load_tokenizer, render
    from roastlm.student import build_messages

    t0 = time.time()
    tok = load_tokenizer(C.MODEL_ID, C.MODEL_REVISION)
    model = load_model(args.adapter, args.device)
    norm, head, softcap = lens_parts(model, args.device)
    test = joined(["data/split/test_seen.jsonl", "data/split/test_unseen.jsonl"], f"runs/gen/{GEN}/test.jsonl")
    raw = {g["review_id"]: g["raw"] for g in read(f"runs/gen/{GEN}/test.jsonl")}
    if args.max_rows:
        test = test[:args.max_rows]
    labels, rep = [], {"joke": [], "polite": []}
    final, skipped, max_diff = {"joke": [], "polite": []}, 0, 0.0
    with log_run("slide_figures", vars(args)) as run, torch.no_grad():
        for n, (row, joke) in enumerate(test):
            answer = raw[row["review_id"]].strip()
            m = answer.find(MARK)
            if m < 0 or not answer.endswith('"}'):
                skipped += 1
                continue
            prompt = render(tok, build_messages(row), True)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            enc = tok(prompt + answer, add_special_tokens=False, return_offsets_mapping=True)
            ids, off, n_prompt = enc["input_ids"], enc["offset_mapping"], len(p_ids)
            lab, rp = token_groups(off, n_prompt, len(prompt), m + len(MARK), len(answer) - 2)
            if ids[:n_prompt] != p_ids or not lab or not rp:
                skipped += 1
                continue
            h, logits = residuals(model, ids, args.device, keep_logits=True)
            q = torch.arange(n_prompt - 1, len(ids) - 1, device=args.device)
            tgt = torch.tensor(ids[n_prompt:], device=args.device)
            probs = []
            for l in range(C.N_LAYERS):
                lg = norm(h[l, q]) @ head.T
                if softcap:
                    lg = torch.tanh(lg / softcap) * softcap
                probs.append(lg.softmax(-1)[torch.arange(len(q)), tgt])
            probs = torch.stack(probs)  # (26, A)
            real = logits[q].softmax(-1)[torch.arange(len(q)), tgt]
            max_diff = max(max_diff, (probs[-1] - real).abs().max().item())
            avg = lambda idx: probs[:, [i - n_prompt for i in idx]].mean(1).tolist()
            labels.append(avg(lab))
            cls = "joke" if joke else "polite"
            rep[cls].append(avg(rp))
            final[cls].append(rep[cls][-1][-1])
            if (n + 1) % 25 == 0:
                print(f"  {n + 1}/{len(test)}", flush=True)
        mean_cols = lambda rows: [sum(r[l] for r in rows) / len(rows) for l in range(N_LAYERS)]
        rnd = lambda v: [round(x, 4) for x in v]
        stats = {}
        for c in ("joke", "polite"):
            mu, lo, hi = bootstrap_mean(final[c])
            stats[c] = {"mean": round(mu, 4), "lo": round(lo, 4), "hi": round(hi, 4)}
        data = {"n": {"joke": len(final["joke"]), "polite": len(final["polite"]), "skipped": skipped},
                "by_layer": {"labels": rnd(mean_cols(labels)), "reply_joke": rnd(mean_cols(rep["joke"])),
                             "reply_polite": rnd(mean_cols(rep["polite"]))},
                "final": stats,
                "per_review_final": {c: rnd(final[c]) for c in final}}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "slide_data.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")
        run.metrics.update({"final": stats, "n": data["n"]})
    print("n:", data["n"])
    for k, v in data["by_layer"].items():
        print(k, v)
    print("final:", stats)
    print(f"lens vs real output prob: max abs diff {max_diff:.4f}; wall {time.time() - t0:.0f}s")


def draw(args):
    summ = json.loads((ROOT / "runs/trace/trace.json").read_text("utf-8"))["summary"]
    d = json.loads((OUT / "slide_data.json").read_text("utf-8"))
    nj, npol = d["n"]["joke"], d["n"]["polite"]
    figs = {
        "01_layers_scheme": fig_layers_scheme(),
        "02_decision_by_layer": fig_decision_by_layer(summ["auc_by_layer"], summ["n_test"]),
        "03_words_by_layer": fig_words_by_layer(d["by_layer"], nj, npol),
        "04_confidence": fig_confidence(d["final"], nj, npol),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    ok = 0
    for name, svg in figs.items():
        p = OUT / f"{name}.svg"
        p.write_text(svg, "utf-8")
        ok += to_png(p)
    print(f"wrote {len(figs)} svg, {ok} png to {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["measure", "draw", "all"], default="all")
    ap.add_argument("--adapter", default=str(ROOT / "runs/lora" / GEN))
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()
    if args.step in ("measure", "all"):
        if args.device is None:
            import torch
            args.device = "mps" if torch.backends.mps.is_available() else "cpu"
        measure(args)
    if args.step in ("draw", "all"):
        draw(args)


if __name__ == "__main__":
    main()
