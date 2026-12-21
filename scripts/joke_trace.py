"""Layer-by-layer trace of how a joke forms in the tuned 1B (L0) next to the base model (B0). No training.

A) all layers, many reviews: can joke vs polite be read from the residual at the last prompt token (direction from val,
   AUC on test), and how far training moved the activations on the review tokens.
B) a few reviews, teacher-forced over prompt + L0's own answer: projection on the joke direction, shift from training,
   logit lens on the answer tokens, and six SAE latents. Output: runs/trace/trace.json and runs/trace/joke_trace.html.
"""
import argparse
import glob
import html
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from roastlm import config as C
from roastlm.inputs import format_input
from roastlm.modeling import generate, load_tokenizer, render
from roastlm.runlog import log_run
from roastlm.saelab import JumpReLUSAE, auc
from roastlm.student import build_messages, parse_output

GEN = "L0plus_r16_s0"
MARK = '"reply": "'
REVIEWS = ["a4f9010463a6", "bb274d701b2b", "98f0769c6b25", "fe0b440a5ab1", "e6061a572c95"]
LATENTS = {  # "layer/index": label
    "13/1983": "13/1983 шутки и каламбуры",
    "13/4994": "13/4994 концовка с «потому что»",
    "13/5309": "13/5309 благодарность",
    "13/7689": "13/7689 «надеюсь, это поможет»",
    "17/1750": "17/1750 выражение благодарности",
    "17/1991": "17/1991 юмористические объяснения",
}
SAE_GLOB = "~/.cache/huggingface/hub/models--google--gemma-scope-2-1b-it/snapshots/*"


# ---------- pure helpers ----------

def jokeness(h, mid, direction):
    """Projection on the joke direction: +1 = average 'about to joke' state, -1 = average 'about to be polite' state."""
    return ((h - mid) * direction).sum(-1) / ((direction * direction).sum(-1) / 2)


def first_stable_top1(is_top1_by_layer: list[bool]) -> int | None:
    """Lowest layer from which the token is top-1 at this and all higher layers; None if the last layer misses it."""
    k = None
    for l in range(len(is_top1_by_layer) - 1, -1, -1):
        if not is_top1_by_layer[l]:
            break
        k = l
    return k


def segment_bounds(offsets, review_span, n_prompt, answer_offset, marker_end):
    """(start_review, reply_start) token indices. offsets: char (start, end) per token of prompt+answer;
    review_span: char span of the review text in the prompt; answer_offset: char length of the prompt;
    marker_end: char index just after the reply marker inside the answer, or None if the marker is missing."""
    cs, ce = review_span
    start = next((i for i, (s, e) in enumerate(offsets[:n_prompt]) if e > cs and s < ce), 0)
    if marker_end is None:
        return start, len(offsets)
    cut = answer_offset + marker_end
    return start, next((i for i in range(n_prompt, len(offsets)) if offsets[i][0] >= cut), len(offsets))


def pretty(tok: str) -> str:
    """Make whitespace visible in a token label."""
    tok = tok.replace("\n", "⏎")
    return "·" + tok[1:] if tok.startswith(" ") else tok


def rnd(x):
    """Round floats to 4 decimals, NaN to None, recursively."""
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 4)
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    return x


# ---------- data and model ----------

def read(path):
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x]


def joined(text_paths, gen_path):
    """Rows with L0's own stored decision: (row, joke). Rows with a null pred are skipped."""
    texts = {r["review_id"]: r for p in text_paths for r in read(p)}
    return [(texts[g["review_id"]], bool(g["pred"]["is_complaint"])) for g in read(gen_path) if g["pred"]]


def load_model(adapter, device):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16)
    return PeftModel.from_pretrained(m, adapter).to(device).eval()


def residuals(model, ids, device, keep_logits=False):
    """(26, T, D) float32 residual after every decoder layer (the last one before the final norm), plus logits if asked."""
    x = torch.tensor([ids], device=device)
    kw = {} if keep_logits else {"logits_to_keep": 1}
    cap = []
    # HF puts the final-normed state last in hidden_states, so take the raw output of the last decoder layer by hook
    hook = model.get_base_model().model.layers[-1].register_forward_hook(
        lambda m, i, o: cap.append(o[0] if isinstance(o, tuple) else o))
    try:
        out = model(input_ids=x, output_hidden_states=True, use_cache=False, **kw)
    finally:
        hook.remove()
    hs = torch.stack([*out.hidden_states[1:-1], cap[-1]])
    return hs[:, 0].float(), (out.logits[0].float() if keep_logits else None)


def encode_prompt(tok, row):
    """Prompt ids and the first token of the review text."""
    prompt = render(tok, build_messages(row), True)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    cs = prompt.rfind(format_input(row))
    start, _ = segment_bounds(enc["offset_mapping"], (cs, cs + len(format_input(row))), len(enc["input_ids"]), len(prompt), None)
    return enc["input_ids"], start


# ---------- part A ----------

@torch.no_grad()
def collect(model, tok, rows, device, shift):
    """Per row: last-prompt-token residuals (26, D) for L0 and B0; with shift also mean rel_shift and cos over the review."""
    last0, lastb, rel, cos = [], [], [], []
    for i, row in enumerate(rows):
        ids, s = encode_prompt(tok, row)
        h0, _ = residuals(model, ids, device)
        with model.disable_adapter():
            hb, _ = residuals(model, ids, device)
        last0.append(h0[:, -1].cpu())
        lastb.append(hb[:, -1].cpu())
        if shift:
            a, b = h0[:, s:], hb[:, s:]
            rel.append(((a - b).norm(dim=-1) / b.norm(dim=-1)).mean(-1).cpu())
            cos.append(F.cosine_similarity(a, b, dim=-1).mean(-1).cpu())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
    st = lambda v: torch.stack(v) if v else None
    return st(last0), st(lastb), st(rel), st(cos)


def directions(x, y):
    """Per layer joke direction and midpoint from x (n, 26, D), y (n,) bool."""
    mj, mp = x[y].mean(0), x[~y].mean(0)
    return mj - mp, (mj + mp) / 2


def part_a(model, tok, val, test, device):
    print(f"part A: {len(val)} val rows, {len(test)} test rows", flush=True)
    yv = torch.tensor([j for _, j in val])
    yt = torch.tensor([j for _, j in test])
    v0, vb, _, _ = collect(model, tok, [r for r, _ in val], device, False)
    t0, tb, rel, cos = collect(model, tok, [r for r, _ in test], device, True)
    dirs, aucs = {}, {}
    for name, xv, xt in (("L0", v0, t0), ("B0", vb, tb)):
        d, mid = directions(xv, yv)
        dirs[name] = (d, mid)
        sc = jokeness(xt, mid, d)  # (n, 26)
        aucs[name] = [auc(sc[yt, l], sc[~yt, l]) for l in range(C.N_LAYERS)]
    by = lambda z: {"joke": z[yt].mean(0).tolist(), "polite": z[~yt].mean(0).tolist()}
    summary = {"n_val": len(val), "n_test": len(test), "auc_by_layer": aucs,
               "rel_shift_by_layer": by(rel), "cos_by_layer": by(cos)}
    return summary, dirs


# ---------- part B ----------

def lens_parts(model, device):
    base = model.get_base_model()
    softcap = getattr(base.config.get_text_config(), "final_logit_softcapping", None)
    return base.model.norm, base.lm_head.weight.float(), softcap


@torch.no_grad()
def trace_review(model, tok, row, joke_stored, dirs, saes, device, lens):
    norm, head, softcap = lens
    messages = build_messages(row)
    prompt = render(tok, messages, True)
    answer = generate(model, tok, [messages], 1, 160)[0].strip()
    enc = tok(prompt + answer, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
    assert ids[:n_prompt] == tok(prompt, add_special_tokens=False)["input_ids"], "prompt is not a token prefix"
    cs = prompt.rfind(format_input(row))
    m = answer.find(MARK)
    start, reply_start = segment_bounds(off, (cs, cs + len(format_input(row))), n_prompt, len(prompt),
                                        None if m < 0 else m + len(MARK))
    T = len(ids)
    h0, logits = residuals(model, ids, device, keep_logits=True)
    with model.disable_adapter():
        hb, _ = residuals(model, ids, device)

    d, mid = dirs["L0"]
    joke_proj = jokeness(h0[:, start:], mid.to(device)[:, None], d.to(device)[:, None])  # (26, P)
    shift = (h0[:, start:] - hb[:, start:]).norm(dim=-1) / hb[:, start:].norm(dim=-1)

    # logit lens at position t-1 for the token at t, answer tokens only
    q = torch.arange(n_prompt - 1, T - 1, device=device)
    tgt = torch.tensor(ids[n_prompt:], device=device)
    probs, tops = [], []
    for l in range(C.N_LAYERS):
        lg = norm(h0[l, q]) @ head.T
        if softcap:
            lg = torch.tanh(lg / softcap) * softcap
        probs.append(lg.softmax(-1)[torch.arange(len(q)), tgt])
        tops.append(lg.argmax(-1))
    tops = torch.stack(tops)  # (26, A)
    assert torch.equal(tops[-1], logits[q].argmax(-1)), "last-layer lens disagrees with the model's own logits"
    first = [first_stable_top1([bool(tops[l, a] == tgt[a]) for l in range(C.N_LAYERS)]) for a in range(len(q))]

    P = T - start
    pad = n_prompt - start
    lens_prob = [[float("nan")] * pad + probs[l].tolist() for l in range(C.N_LAYERS)]
    top_ids = tops.tolist()
    lens_top = [[""] * pad + [pretty(tok.decode([t])) for t in top_ids[l]] for l in range(C.N_LAYERS)]
    sae = {}
    for key in LATENTS:
        layer, idx = map(int, key.split("/"))
        sae[key] = saes[layer].encode(h0[layer, start:])[:, idx].tolist()
    parsed = parse_output(answer)
    return {
        "review_id": row["review_id"], "text": row["text"], "product_name": row.get("product_name"),
        "answer": answer, "reply": parsed["reply"] if parsed else None,
        "joke": bool(parsed["is_complaint"]) if parsed else joke_stored,
        "tokens": [pretty(tok.decode([t])) for t in ids[start:]],
        "start_review": 0, "n_prompt": pad, "reply_start": reply_start - start,
        "jokeness": joke_proj.tolist(), "shift": shift.tolist(),
        "lens_prob": lens_prob, "lens_top": lens_top, "first_top1": [None] * pad + first,
        "sae": sae, "_len": P,
    }


# ---------- html ----------

SEQ = [[0, "#f5f9ff"], [0.2, "#cce3fd"], [1, "#0e3d7e"]]
DIV = [[0, "#1b64be"], [0.5, "#efefef"], [1, "#dc3c3d"]]
BLUE, ORANGE = "#257de0", "#f47230"
GRID = "#e5e5e5"
MARGIN = dict(l=270, r=110, t=34, b=10)  # wide left margin: room for the SAE latent names, same for all heatmaps
WIDTH = 1180  # fixed, so token labels never get squeezed; the page scrolls sideways in a narrow window
MIN_AUC = 0.9  # layers where the joke direction does not separate held-out reviews are left blank


def base_layout(fig, height, title=None):
    fig.update_layout(template="none", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=height,
                      font=dict(family="-apple-system, system-ui, 'Segoe UI', Roboto, sans-serif", color="#191919", size=12),
                      margin=dict(l=60, r=60, t=20, b=50), showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, showline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, showline=False)
    return fig


def line_fig(series, ytitle, yrange=None, hline=None, end_labels=True):
    """end_labels: name each line at its right end (off when the lines end too close to each other)."""
    import plotly.graph_objects as go
    fig = go.Figure()
    xs = list(range(C.N_LAYERS))
    for name, ys, color in series:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=name, line=dict(width=2, color=color),
                                 marker=dict(size=6, color=color),
                                 hovertemplate=f"слой %{{x}}<br>{name}: %{{y:.3f}}<extra></extra>"))
        if end_labels:  # paper x: an annotation on the data axis would stretch its range
            fig.add_annotation(xref="paper", x=1, y=ys[-1], text=name, showarrow=False, xanchor="left", xshift=8,
                               font=dict(color="#191919", size=12))
    if hline is not None:
        fig.add_hline(y=hline, line=dict(color="#999999", width=1, dash="dash"))
    base_layout(fig, 380)
    fig.update_layout(showlegend=True, width=900, margin=dict(l=60, r=190, t=20, b=50),
                      legend=dict(orientation="h", y=1.1, x=0))
    fig.update_xaxes(title="слой", dtick=1, range=[-0.5, C.N_LAYERS - 0.5])
    fig.update_yaxes(title=ytitle, range=yrange)
    return fig


def heat_fig(r, z, text, ytitle, colorscale, zmin, zmax, cbar, height, ylabels=None, zmid=None):
    import plotly.graph_objects as go
    P = len(r["tokens"])
    ys = list(range(len(z))) if ylabels is None else ylabels
    fig = go.Figure(go.Heatmap(z=z, x=list(range(P)), y=ys, text=text, colorscale=colorscale, zmin=zmin, zmax=zmax,
                               zmid=zmid, xgap=0, ygap=0, hovertemplate="%{text}<extra></extra>",
                               colorbar=dict(title=dict(text=cbar, side="right"), thickness=14, len=0.9)))
    base_layout(fig, height)
    fig.update_layout(width=WIDTH, margin=dict(l=MARGIN["l"], r=MARGIN["r"], t=MARGIN["t"], b=90))
    fig.update_xaxes(tickmode="array", tickvals=list(range(P)), ticktext=r["tokens"], tickangle=-90,
                     tickfont=dict(size=10), range=[-0.5, P - 0.5], showgrid=False)
    fig.update_yaxes(title=ytitle, showgrid=False, **({"dtick": 5} if ylabels is None else {"autorange": "reversed"}))
    for x in (r["n_prompt"] - 0.5, r["reply_start"] - 0.5):
        fig.add_vline(x=x, line=dict(color="#191919", width=1, dash="dot"))
    bounds = [(0, r["n_prompt"], "отзыв"), (r["n_prompt"], r["reply_start"], "метки"), (r["reply_start"], P, "ответ")]
    for a, b, name in bounds:
        if b > a:
            fig.add_annotation(x=(a + b - 1) / 2, y=1, yref="paper", yanchor="bottom", text=name, showarrow=False,
                               font=dict(size=11, color="#666666"))
    return fig


def hover(r, names, vals, fmt, extra=None):
    toks = r["tokens"]
    return [[f"{names[i]}<br>токен: {toks[p]}<br>{fmt(v)}" + (f"<br>{extra[i][p]}" if extra else "")
             for p, v in enumerate(row)] for i, row in enumerate(vals)]


def review_section(r, auc_l0):
    parts = [f"<h2>{html.escape(r['text'])}</h2>"]
    ans, rep = html.escape(r["answer"]), r["reply"]
    if rep:
        esc = html.escape(json.dumps(rep, ensure_ascii=False)[1:-1])
        ans = ans.replace(esc, f"<b>{esc}</b>", 1)
    kind = "жалоба, шутка" if r["joke"] else "не жалоба, вежливый ответ"
    parts.append(f"<p class='ans'>{ans}</p><p class='sub'>{html.escape(r['product_name'] or '')} · {kind}</p>")
    L = list(range(C.N_LAYERS))
    names = [f"слой {l}" for l in L]
    P = len(r["tokens"])

    z = np.clip(np.array(r["jokeness"], dtype=float), -2, 2)
    weak = [l for l in L if auc_l0[l] < MIN_AUC]
    z[weak] = np.nan
    parts.append("<h3>Шутка или вежливость: проекция на направление решения</h3>")
    if weak:
        parts.append(f"<p class='sub'>Слои {min(weak)}–{max(weak)} не показаны: там направление ещё не отделяет шутку от вежливого "
                     f"ответа на проверочных отзывах (AUC ниже {str(MIN_AUC).replace('.', ',')}). Направление построено на "
                     "последнем токене перед ответом; на остальных токенах это только ориентир.</p>")
    fig = heat_fig(r, z.tolist(), hover(r, names, r["jokeness"], lambda v: f"проекция {v:.2f}"), "слой", DIV,
                   -2, 2, "−1 вежливо … +1 шутка", 420, zmid=0)
    if weak and max(weak) < C.N_LAYERS - 1:
        fig.update_yaxes(range=[max(weak) + 0.5, C.N_LAYERS - 0.5], dtick=1)
    parts.append(fig)

    lp = [[(float("nan") if v is None else v) for v in row] for row in r["lens_prob"]]
    ex = [[("" if t == "" else f"top-1 слоя: {t}") for t in row] for row in r["lens_top"]]
    htxt = hover(r, names, lp, lambda v: "" if np.isnan(v) else f"вероятность токена {v:.3f}", ex)
    parts.append("<h3>С какого слоя модель уже знает следующий токен ответа</h3>")
    parts.append(heat_fig(r, lp, htxt, "слой", SEQ, 0, 1, "вероятность токена", 420))

    sh = (np.array(r["shift"], dtype=float) * 100)
    parts.append("<h3>Сдвиг от обучения по токенам</h3>")
    parts.append(heat_fig(r, sh.tolist(), hover(r, names, sh.tolist(), lambda v: f"сдвиг {v:.1f}%"), "слой", SEQ, 0,
                          float(np.percentile(sh, 99)), "сдвиг, %", 420))

    raw = [r["sae"][k] for k in LATENTS]
    norm = [[(v / max(row) if max(row) > 0 else 0.0) for v in row] for row in raw]
    labels = list(LATENTS.values())
    parts.append("<h3>Латенты SAE</h3>")
    parts.append(heat_fig(r, norm, hover(r, labels, raw, lambda v: f"активация {v:.2f}"), "", SEQ, 0, 1,
                          "доля от максимума", 220, ylabels=labels))
    return parts


def build_html(trace):
    S = trace["summary"]
    a, rs, cs = S["auc_by_layer"], S["rel_shift_by_layer"], S["cos_by_layer"]
    figs = [
        line_fig([("после обучения (L0)", a["L0"], BLUE), ("до обучения (B0)", a["B0"], ORANGE)], "AUC", [0.4, 1.0], 0.5),
        line_fig([("жалобы", [v * 100 for v in rs["joke"]], BLUE), ("похвала", [v * 100 for v in rs["polite"]], ORANGE)],
                 "сдвиг, %", end_labels=False),
        line_fig([("жалобы", [1 - v for v in cs["joke"]], BLUE), ("похвала", [1 - v for v in cs["polite"]], ORANGE)],
                 "1 − косинус", end_labels=False),
    ]
    titles = ["Можно ли до первого слова ответа понять, будет шутка или вежливый ответ",
              "Насколько обучение сдвинуло активации на отзыве",
              "Насколько повернулось направление активаций"]
    first = [True]

    def embed(fig):
        out = fig.to_html(full_html=False, include_plotlyjs=first[0], config={"displaylogo": False})
        first[0] = False
        return out

    body = ["<h1>Как формируется шутка по слоям</h1><h2>Сводка по слоям</h2>"]
    body.append(f"<p class='sub'>Проверочных отзывов: {S['n_test']}, направление построено на {S['n_val']} отзывах из val.</p>")
    for t, f in zip(titles, figs):
        body.append(f"<h3>{t}</h3>")
        body.append(f"<div class='fig'>{embed(f)}</div>")
    for r in trace["reviews"]:
        for p in review_section(r, a["L0"]):
            body.append(p if isinstance(p, str) else f"<div class='fig'>{embed(p)}</div>")
    body.append("<p class='note'>Модель L0plus_r16_s0. Направление построено на val и применено к отзывам из test. "
                "Logit lens: финальная нормализация и unembedding, применённые к промежуточному слою. "
                "SAE: Gemma Scope 2, обучен на базовой модели.</p>")
    css = ("body{background:#fff;color:#191919;font-family:-apple-system,system-ui,'Segoe UI',Roboto,sans-serif;"
           "max-width:1200px;margin:0 auto;padding:24px}h1{font-size:26px}h2{font-size:20px;margin-top:40px}"
           "h3{font-size:15px;margin:22px 0 4px}.sub,.note{color:#666}.ans{font-size:14px;background:#fafafa;padding:8px 12px}"
           ".note{font-size:12px;margin-top:40px}.fig{overflow-x:auto}")
    return f"<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'><title>Как формируется шутка по слоям</title><style>{css}</style></head><body>{''.join(body)}</body></html>"


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(C.REPO_ROOT / "runs/lora" / GEN))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--sae-dir", default=None)
    ap.add_argument("--review-ids", nargs="+", default=REVIEWS)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--out-dir", default=str(C.REPO_ROOT / "runs/trace"))
    args = ap.parse_args()
    if args.sae_dir is None:
        found = glob.glob(str(Path(SAE_GLOB).expanduser()))
        if len(found) != 1:
            raise SystemExit(f"expected one Gemma Scope 2 snapshot under {SAE_GLOB}, found {len(found)}; pass --sae-dir")
        args.sae_dir = found[0]
    t0 = time.time()
    with log_run("joke_trace", vars(args)) as run:
        tok = load_tokenizer(C.MODEL_ID, C.MODEL_REVISION)
        model = load_model(args.adapter, args.device)
        val = joined(["data/dataset/val.jsonl"], f"runs/gen/{GEN}/val.jsonl")
        test = joined(["data/split/test_seen.jsonl", "data/split/test_unseen.jsonl"], f"runs/gen/{GEN}/test.jsonl")
        if args.max_rows:
            val, test = val[:args.max_rows], test[:args.max_rows]
            if not (any(j for _, j in val) and any(not j for _, j in val) and any(j for _, j in test)
                    and any(not j for _, j in test)):
                raise SystemExit("--max-rows too small: need both classes in val and test")
        summary, dirs = part_a(model, tok, val, test, args.device)
        run.metrics.update({"auc_L0": rnd(summary["auc_by_layer"]["L0"]), "auc_B0": rnd(summary["auc_by_layer"]["B0"])})

        saes = {int(k.split("/")[0]): None for k in LATENTS}
        saes = {l: JumpReLUSAE.load(args.sae_dir, l, args.device) for l in saes}
        lens = lens_parts(model, args.device)
        by_id = {r["review_id"]: (r, j) for r, j in test}
        allrows = {r["review_id"]: r for p in ("data/split/test_seen.jsonl", "data/split/test_unseen.jsonl") for r in read(p)}
        gen_raw = {g["review_id"]: g["raw"] for g in read(f"runs/gen/{GEN}/test.jsonl")}
        reviews = []
        for rid in args.review_ids:
            row = allrows[rid]
            joke = by_id[rid][1] if rid in by_id else False
            print(f"part B: {rid}", flush=True)
            r = trace_review(model, tok, row, joke, dirs, saes, args.device, lens)
            r.pop("_len")
            r["matches_stored_raw"] = r["answer"] == gen_raw.get(rid, "").strip()
            reviews.append(r)
        trace = {"layers": C.N_LAYERS, "summary": summary, "reviews": reviews}
        trace = rnd(trace)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "trace.json").write_text(json.dumps(trace, ensure_ascii=False), "utf-8")
        (out / "joke_trace.html").write_text(build_html(trace), "utf-8")

    fmt = lambda v: " ".join(f"{x:.3f}" for x in v)
    S = trace["summary"]
    print(f"\nn_val={S['n_val']} n_test={S['n_test']}")
    print("AUC L0:", fmt(S["auc_by_layer"]["L0"]))
    print("AUC B0:", fmt(S["auc_by_layer"]["B0"]))
    print("rel_shift joke  :", fmt(S["rel_shift_by_layer"]["joke"]))
    print("rel_shift polite:", fmt(S["rel_shift_by_layer"]["polite"]))
    for r in trace["reviews"]:
        print(f"\n{r['review_id']} joke={r['joke']} same_as_stored={r['matches_stored_raw']}")
        print(" ".join(f"{t}[{r['first_top1'][i]}]" for i, t in enumerate(r["tokens"]) if i >= r["reply_start"]))
    print(f"\nwall {time.time() - t0:.0f}s; wrote {out}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--html-only"]:  # redraw the page from an existing trace.json
        d = Path(sys.argv[2] if len(sys.argv) > 2 else C.REPO_ROOT / "runs/trace")
        (d / "joke_trace.html").write_text(build_html(json.loads((d / "trace.json").read_text("utf-8"))), "utf-8")
    else:
        main()
