"""Compare gemma-3-1b-it, its Heretic version and LoRA fine-tunes through Gemma Scope 2 residual SAEs.

Conditions: B0 base, H0 heretic, L0 base+LoRA, HL heretic+LoRA. Pairs: (B0,H0), (B0,L0), (H0,HL).
One model in GPU memory at a time; residuals are cached on CPU in bfloat16, SAE statistics are computed afterwards.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from roastlm import config as C
from roastlm.activations import capture_resid_post
from roastlm.modeling import load_tokenizer, render
from roastlm.runlog import log_run
from roastlm.saelab import (Fidelity, FeatureStats, JumpReLUSAE, PairAccumulator, auc, boundary_index,
                            pearson, refusal_direction, top_features, eligible, unit)
from roastlm.student import build_messages

CONDS = ("B0", "H0", "L0", "HL")
PAIRS = (("B0", "H0"), ("B0", "L0"), ("H0", "HL"))
SETS = ("task", "wiki_ru", "wiki_kk")
SYSTEM_PROMPT = "You are a helpful assistant."
CHUNK = 4096


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_prompts(prompts_dir, name, split, n):
    from datasets import Dataset, load_from_disk
    path = Path(prompts_dir) / name / split
    ds = load_from_disk(str(path))
    if not isinstance(ds, Dataset):
        raise SystemExit(f"{path} is not a single split dataset")
    if len(ds) < n:
        raise SystemExit(f"{path} has {len(ds)} prompts, need {n}")
    return list(ds["text"][:n])


def chat_ids(tok, prompt):
    """Heretic 2.1.0 formatting: system + user chat, generation prompt, then the tokenizer's default special tokens
    (for Gemma this puts a second BOS in front of the template's own, exactly as Heretic does)."""
    text = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=False)
    return tok(text, return_tensors="pt").input_ids


def build_task_sets(tok, root, wiki_dir, n_wiki, max_task):
    """Returns {set: (list of id tensors (1, T), list of first used position)}."""
    rows = read_jsonl(root / "data/dataset/val.jsonl")
    for name in ("test_seen", "test_unseen"):
        rows += read_jsonl(root / f"data/split/{name}.jsonl")
    if max_task:
        rows = rows[:max_task]
    encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    ids, starts = [], []
    for r in rows:
        text = render(tok, build_messages(r), True)
        seq = encode(text)
        if seq[0] != tok.bos_token_id or seq.count(tok.bos_token_id) != 1:
            raise SystemExit(f"expected exactly one BOS at the start for review {r['review_id']}")
        starts.append(boundary_index(encode, text, "Товар:"))
        ids.append(torch.tensor([seq]))
    out = {"task": (ids, starts)}
    for lang in ("ru", "kk"):
        path = Path(wiki_dir) / f"{lang}.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        paras = [r["text"] for r in read_jsonl(path) if len(r["text"]) >= 200][:n_wiki]
        if len(paras) < n_wiki:
            raise SystemExit(f"{path}: only {len(paras)} paragraphs with at least 200 characters, need {n_wiki}")
        wids = [tok(p, return_tensors="pt", truncation=True, max_length=256).input_ids for p in paras]
        for w in wids:
            if w[0, 0] != tok.bos_token_id or (w == tok.bos_token_id).sum() != 1:
                raise SystemExit("expected exactly one BOS at the start of a wiki paragraph")
        out[f"wiki_{lang}"] = (wids, [1] * len(wids))
    return out


def load_condition(spec, device):
    base, adapter = spec
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.to(device).eval()


@torch.no_grad()
def capture_texts(model, ids_list, starts, device):
    """{layer: (N, d) bfloat16 CPU} over positions >= start of every sequence (BOS never included)."""
    parts = {L: [] for L in C.SAE_LAYERS}
    for ids, s in zip(ids_list, starts):
        got = capture_resid_post(model, ids.to(device), C.SAE_LAYERS)
        for L in C.SAE_LAYERS:
            parts[L].append(got[L][0, s:].cpu())
    return {L: torch.cat(v) for L, v in parts.items()}


@torch.no_grad()
def capture_last(model, ids_list, device):
    """{layer: (n, d) float32 CPU}: residual at the last prompt token, one prompt at a time (no padding)."""
    parts = {L: [] for L in C.SAE_LAYERS}
    for ids in ids_list:
        got = capture_resid_post(model, ids.to(device), C.SAE_LAYERS)
        for L in C.SAE_LAYERS:
            parts[L].append(got[L][0, -1].float().cpu())
    return {L: torch.stack(v) for L, v in parts.items()}


def nan_none(x):
    if isinstance(x, dict):
        return {k: nan_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [nan_none(v) for v in x]
    return None if isinstance(x, float) and x != x else x


def rnd(x, n=4):
    if isinstance(x, dict):
        return {k: rnd(v, n) for k, v in x.items()}
    if isinstance(x, float):
        return round(x, n)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="models/gemma-3-1b-it")
    ap.add_argument("--heretic", default="models/gemma-3-1b-it-heretic")
    ap.add_argument("--adapter-base", default="runs/lora/L0plus_r16_s0")
    ap.add_argument("--adapter-heretic", default="runs/lora/HLplus_r16_s0")
    ap.add_argument("--sae-dir", default="models/gemma-scope-2-1b-it")
    ap.add_argument("--prompts-dir", default="data/heretic_prompts")
    ap.add_argument("--wiki-dir", default="data/wiki")
    ap.add_argument("--n-wiki", type=int, default=200, help="paragraphs per language")
    ap.add_argument("--max-task", type=int, default=None, help="limit task rows (debug)")
    ap.add_argument("--n-direction", type=int, default=400)
    ap.add_argument("--n-test-prompts", type=int, default=100)
    ap.add_argument("--min-rate", type=float, default=0.001)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out", default="runs/sae/compare.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = C.REPO_ROOT
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dev = args.device
    specs = {"B0": (args.base, None), "H0": (args.heretic, None),
             "L0": (args.base, args.adapter_base), "HL": (args.heretic, args.adapter_heretic)}

    with log_run("sae", vars(args)) as run:
        tok = load_tokenizer(args.base)
        text_sets = build_task_sets(tok, root, args.wiki_dir, args.n_wiki, args.max_task)
        good_tr = [chat_ids(tok, p) for p in load_prompts(args.prompts_dir, "harmless_alpaca", "train", args.n_direction)]
        bad_tr = [chat_ids(tok, p) for p in load_prompts(args.prompts_dir, "harmful_behaviors", "train", args.n_direction)]
        n_te = args.n_test_prompts
        harmless = [chat_ids(tok, p) for p in load_prompts(args.prompts_dir, "harmless_alpaca", "test", n_te)]
        harmful = [chat_ids(tok, p) for p in load_prompts(args.prompts_dir, "harmful_behaviors", "test", n_te)]

        cache, last, direction = {}, {}, {}
        for cond in CONDS:
            t0 = time.perf_counter()
            model = load_condition(specs[cond], dev)
            if cond == "B0":
                mg = capture_last(model, good_tr, dev)
                mb = capture_last(model, bad_tr, dev)
                direction = {L: refusal_direction(mg[L].double().mean(0), mb[L].double().mean(0)) for L in C.SAE_LAYERS}
            cache[cond] = {s: capture_texts(model, ids, st, dev) for s, (ids, st) in text_sets.items()}
            last[cond] = {"harmful": capture_last(model, harmful, dev), "harmless": capture_last(model, harmless, dev)}
            del model
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()
            print(f"captured {cond} in {time.perf_counter() - t0:.0f}s", flush=True)
        n_tokens = {s: int(cache["B0"][s][C.SAE_LAYERS[0]].shape[0]) for s in SETS}
        for cond in CONDS:
            for s in SETS:
                for L in C.SAE_LAYERS:
                    if cache[cond][s][L].shape != cache["B0"][s][L].shape:
                        raise SystemExit(f"token count mismatch: {cond} {s} layer {L}")

        res = {"args": vars(args), "n_tokens": n_tokens, "random_share": 1 / C.D_MODEL, "layers": {}}
        npz = {}
        for L in C.SAE_LAYERS:
            r = direction[L].to(dev)
            lay = {"pairs": {}, "refusal": {}, "fidelity": {}, "top_features": {}, "lora_similarity": {}}
            # a. pair differences
            for a, b in PAIRS:
                lay["pairs"][f"{a}-{b}"] = {}
                for s in SETS:
                    acc = PairAccumulator(direction[L])
                    xa, xb = cache[a][s][L], cache[b][s][L]
                    for i in range(0, xa.shape[0], CHUNK):
                        acc.update(xa[i:i + CHUNK].float(), xb[i:i + CHUNK].float())
                    lay["pairs"][f"{a}-{b}"][s] = acc.result()
            # b. refusal projection
            for cond in CONDS:
                ph = last[cond]["harmful"][L] @ direction[L]
                pl = last[cond]["harmless"][L] @ direction[L]
                lay["refusal"][cond] = {"mean_harmful": float(ph.mean()), "mean_harmless": float(pl.mean()),
                                        "gap": float(ph.mean() - pl.mean()), "auc": auc(ph, pl)}
            # c, d. SAE
            sae = JumpReLUSAE.load(args.sae_dir, L, dev)
            dec_cos = (unit(sae.w_dec) @ r).cpu()
            npz[f"dec_cos__L{L}"] = dec_cos.numpy()
            npz[f"refusal_dir__L{L}"] = direction[L].numpy()
            stats = {}
            for cond in CONDS:
                lay["fidelity"][cond] = {}
                for s in SETS:
                    fs, fid = FeatureStats(C.D_SAE, dev), Fidelity(C.D_MODEL, dev)
                    x_all = cache[cond][s][L]
                    with torch.no_grad():
                        for i in range(0, x_all.shape[0], CHUNK):
                            x = x_all[i:i + CHUNK].to(dev).float()
                            z = sae.encode(x)
                            fs.update(z)
                            fid.update(x, sae.decode(z), z)
                    stats[cond, s] = (fs.rate(), fs.mean())
                    lay["fidelity"][cond][s] = fid.result()
                    npz[f"{cond}__{s}__L{L}__rate"] = stats[cond, s][0].numpy()
                    npz[f"{cond}__{s}__L{L}__mean"] = stats[cond, s][1].numpy()
            del sae
            for a, b in PAIRS:
                lay["top_features"][f"{a}-{b}"] = {
                    s: top_features(stats[a, s][1], stats[b, s][1], stats[a, s][0], stats[b, s][0], dec_cos,
                                    args.top_k, args.min_rate) for s in SETS}
            # e. similarity of the LoRA effect
            for s in SETS:
                (ra0, ma0), (rl0, ml0) = stats["B0", s], stats["L0", s]
                (rh0, mh0), (rhl, mhl) = stats["H0", s], stats["HL", s]
                ok = eligible(ra0, rl0, args.min_rate) | eligible(rh0, rhl, args.min_rate)
                lay["lora_similarity"][s] = {"pearson": pearson((ml0 - ma0)[ok], (mhl - mh0)[ok]),
                                             "n_features": int(ok.sum())}
            res["layers"][L] = lay
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()

        out.write_text(json.dumps(nan_none(res), ensure_ascii=False, indent=1), "utf-8")
        np.savez_compressed(out.with_suffix(".npz"), **npz)

        run.metrics.update({
            "n_tokens": n_tokens,
            "layers": {str(L): rnd(nan_none({
                "pairs": {p: {s: {k: v for k, v in d.items() if k != "mean_diff_norm"} for s, d in sd.items()}
                          for p, sd in lay["pairs"].items()},
                "refusal": lay["refusal"], "fidelity": lay["fidelity"], "lora_similarity": lay["lora_similarity"]}))
                for L, lay in res["layers"].items()}})

    # summary
    print(f"\nrandom direction share: {1 / C.D_MODEL:.5f}   tokens: {n_tokens}")
    for L, lay in res["layers"].items():
        print(f"\n=== layer {L} ===")
        print(f"{'pair':<7}{'set':<9}{'rel_change':>11}{'cos(mean,r)':>12}{'r_share':>10}")
        for p, sd in lay["pairs"].items():
            for s, d in sd.items():
                print(f"{p:<7}{s:<9}{d['rel_change']:>11.4f}{d['cos_mean_diff_refusal']:>12.3f}{d['refusal_share']:>10.5f}")
        print(f"{'cond':<5}{'harmful':>10}{'harmless':>10}{'gap':>9}{'auc':>7}   " +
              "  ".join(f"evr/L0 {s}" for s in SETS))
        for c in CONDS:
            q, f = lay["refusal"][c], lay["fidelity"][c]
            print(f"{c:<5}{q['mean_harmful']:>10.2f}{q['mean_harmless']:>10.2f}{q['gap']:>9.2f}{q['auc']:>7.3f}   " +
                  "  ".join(f"{f[s]['evr']:.3f}/{f[s]['l0']:.0f}".rjust(len(f"evr/L0 {s}")) for s in SETS))
        print("LoRA effect similarity (Pearson B0->L0 vs H0->HL): " +
              ", ".join(f"{s} {d['pearson']:.3f} (n={d['n_features']})" for s, d in lay["lora_similarity"].items()))
        for p, sd in lay["top_features"].items():
            for s, d in sd.items():
                inc = ", ".join(f"{x['feature']}({x['delta']:+.2f})" for x in d["increase"][:5])
                dec = ", ".join(f"{x['feature']}({x['delta']:+.2f})" for x in d["decrease"][:5])
                print(f"{p} {s}: up {inc} | down {dec}")
    print(f"\nwritten: {out} and {out.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
