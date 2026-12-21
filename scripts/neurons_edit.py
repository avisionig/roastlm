"""Rescale the neurons found by scripts/neurons.py in the merged L0 model and measure the effect on val.

Edit: column j of mlp.down_proj is multiplied by max(0, 1 + a * sign(r_j) * sign(mean activation_j)), so the neuron pushes
further in the direction that went with better jokes. No training. Controls rescale random neurons of the same layers with
the same factors, matched on |mean activation| * column norm.
Mode s instead of a: the factor moves the mean activation by a standard deviations of that neuron, clipped to 0..2; neurons
with a large constant activation are then not thrown far outside their usual range.
Config names: base, k50s1 (mode s), k50a1 (top 50 neurons, a = 1), k50a1r0 (its random control, seed 0).
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from neurons import load, prompt_of, read_jsonl
from roastlm import modeling, neuronlab as nl, student
from roastlm.config import REPO_ROOT
from roastlm.runlog import log_run

OUT = REPO_ROOT / "data/neurons"


def parse(name):
    if name == "base":
        return 0, "a", 0.0, None
    m = re.fullmatch(r"k(\d+)([as])([\d.]+)(?:r(\d+))?", name)
    if not m:
        raise SystemExit(f"bad config {name}")
    return int(m[1]), m[2], float(m[3]), None if m[4] is None else int(m[4])


def plan(name, neurons, mean, sd, norms):
    """[(layer, index, factor)] for a config. mean, sd, norms: (layers, width)."""
    k, mode, a, seed = parse(name)
    if k > len(neurons):
        raise SystemExit(f"only {len(neurons)} neurons saved")
    found = {(n["layer"], n["index"]) for n in neurons}
    rng, used, out = np.random.default_rng(seed), set(), []
    for n in neurons[:k]:
        l, j = n["layer"], n["index"]
        step = a * np.sign(n["r"]) * np.sign(mean[l, j])
        factor = max(0.0, 1 + step) if mode == "a" else float(np.clip(1 + step * sd[l, j] / max(abs(mean[l, j]), 1e-6), 0, 2))
        if seed is not None:
            size = np.abs(mean[l]) * norms[l]
            near = [int(i) for i in np.argsort(np.abs(size - size[j])) if (l, int(i)) not in found | used][:20]
            j = int(rng.choice(near))
            used.add((l, j))
        out.append((l, j, float(factor)))
    return out


@torch.no_grad()
def jokes(model, tok, rows, samples, temperature, seed):
    """Per row: the greedy reply, then `samples` sampled ones (None if there is no closing quote)."""
    tok.padding_side = "left"
    enc = tok([prompt_of(tok, r) for r in rows], add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
    cut = lambda g: [nl.extract_reply(t) for t in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    greedy = cut(model.generate(**enc, do_sample=False, max_new_tokens=48, pad_token_id=tok.pad_token_id))
    torch.manual_seed(seed)
    more = cut(model.generate(**enc, do_sample=True, temperature=temperature, top_p=0.95, top_k=0, max_new_tokens=48,
                              num_return_sequences=samples, pad_token_id=tok.pad_token_id)) if samples else []
    return [[g, *more[i * samples:(i + 1) * samples]] for i, g in enumerate(greedy)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--model", default="models/gemma-3-1b-it")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    neurons = json.loads((OUT / "neurons.json").read_text("utf-8"))
    acts = np.load(OUT / "acts.npz")["mlp"].astype(np.float32)
    mean, sd = acts.mean(0), acts.std(0)
    del acts
    val = read_jsonl(REPO_ROOT / "data/dataset_plus/val.jsonl")
    ru = [r for r in val if r["is_complaint"] and r["language"] == "ru"]
    tok, model = load(args.model, "cuda")
    down = [layer.mlp.down_proj.weight for layer in model.model.layers]
    norms = np.stack([w.norm(dim=0).cpu().numpy() for w in down])
    (OUT / "edit").mkdir(exist_ok=True)
    for name in args.configs:
        with log_run("neurons", {"cmd": "edit", "config": name, "samples": args.samples, "temperature": args.temperature}) as run:
            edits = plan(name, neurons, mean, sd, norms)
            saved = [(l, j, down[l].data[:, j].clone()) for l, j, _ in edits]
            for l, j, f in edits:
                down[l].data[:, j] *= f
            replies = jokes(model, tok, ru, args.samples, args.temperature, 0)
            preds = [student.parse_output(t) for t in modeling.generate(model, tok, [student.build_messages(r) for r in val], 16, 160)]
            m = student.score(val, preds)
            for l, j, w in saved:
                down[l].data[:, j] = w
            run.metrics.update({"mean_f1": m["mean_f1"], "json_valid": m["json_valid"], "edits": len(edits)})
            (OUT / "edit" / f"{name}.json").write_text(json.dumps(
                {"config": name, "metrics": m, "edits": edits, "review_ids": [r["review_id"] for r in ru], "replies": replies},
                ensure_ascii=False), "utf-8")
            bad = sum(x is None for r in replies for x in r)
            print(f"{name:10s} F1 {m['mean_f1']:.3f} json {m['json_valid']:.3f} no-close {bad} | "
                  + " | ".join(r[0] or "-" for r in replies[:4]), flush=True)


if __name__ == "__main__":
    main()
