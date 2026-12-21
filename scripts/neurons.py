"""Neuron search in the merged L0 model: which MLP neurons go with jokes that an LLM judge scores higher?

sample:     n sampled replies per review of the find split -> samples.jsonl
acts:       mean MLP-input (down_proj) and residual activations over the reply tokens -> acts.npz
judge-prep: blind judge inputs in two shuffles, key stays in the out dir
judge-join: judge outputs -> scores.json, agreement between the two shuffles
analyse:    within-review cross-validated neuron / residual analysis with a permutation null
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from roastlm import modeling, neuronlab as nl, student
from roastlm.config import MODEL_ID, MODEL_REVISION, N_LAYERS, REPO_ROOT
from roastlm.runlog import log_run

ADAPTER = REPO_ROOT / "runs/lora/L0plus_r16_s0"
MAX_NEW = 48
D_MLP = 6912


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]


def find_rows():
    """Russian complaints of dataset_full/train that are not in dataset_plus (never touches test data)."""
    full = read_jsonl(REPO_ROOT / "data/dataset_full/train.jsonl")
    plus = {r["review_id"] for r in read_jsonl(REPO_ROOT / "data/dataset_plus/train.jsonl")}
    val = {r["review_id"] for r in read_jsonl(REPO_ROOT / "data/dataset_plus/val.jsonl")}
    rows = [r for r in full if r["language"] == "ru" and r["is_complaint"] and r["review_id"] not in plus]
    assert not any(r["review_id"] in val for r in rows), "find rows overlap dataset_plus val"
    assert all(r.get("product_id") for r in rows), "rows without product_id"
    return rows


def load(model_id, device):
    """Merged L0 in float32 (modeling.load_model would use bfloat16)."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    rev = MODEL_REVISION if model_id == MODEL_ID else None
    tok = modeling.load_tokenizer(model_id, rev)
    m = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.float32)
    m = PeftModel.from_pretrained(m, ADAPTER).merge_and_unload()
    return tok, m.to(device).eval()


def prompt_of(tok, row):
    return modeling.render(tok, student.build_messages(row), True) + nl.reply_prefix(row)


def ids_of(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def prefix_failures(tok, rows):
    bad = sum(not nl.is_prefix(ids_of(tok, prompt_of(tok, r)), ids_of(tok, prompt_of(tok, r) + r["reply"] + '"}'))
              for r in rows)
    print(f"prefix check: {bad} of {len(rows)} rows fail", flush=True)
    return bad


def pick_device(arg):
    return arg or ("cuda" if torch.cuda.is_available() else "mps")


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def cmd_sample(a):
    from transformers import StoppingCriteria, StoppingCriteriaList
    out, device = Path(a.out_dir), pick_device(a.device)
    out.mkdir(parents=True, exist_ok=True)
    rows = find_rows()
    rows = rows[:a.limit] if a.limit else rows
    cfg = {k: v for k, v in vars(a).items() if k != "fn"} | {"device": device}
    with log_run("neurons", {"cmd": "sample", **cfg}) as run:
        tok, model = load(a.model, device)
        run.metrics["prefix_failures"] = prefix_failures(tok, rows)

        class Closed(StoppingCriteria):  # per sequence: the reply has its closing quote
            def __init__(self, start):
                self.start = start

            def __call__(self, ids, scores, **kw):
                texts = tok.batch_decode(ids[:, self.start:], skip_special_tokens=True)
                return torch.tensor([nl.has_close(t) for t in texts], device=ids.device)

        kept = dropped = dups = 0
        samples, t0 = [], time.time()
        for i, row in enumerate(rows):
            ids = torch.tensor([ids_of(tok, prompt_of(tok, row))], device=device)
            torch.manual_seed(a.seed * 100003 + i)
            with torch.no_grad():
                gen = model.generate(ids, do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=0,
                                     max_new_tokens=MAX_NEW, num_return_sequences=a.n, pad_token_id=tok.pad_token_id,
                                     stopping_criteria=StoppingCriteriaList([Closed(ids.shape[1])]))
            replies = []
            for text in tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True):
                r = nl.extract_reply(text)
                if r is None:
                    dropped += 1
                elif r in replies:
                    dups += 1
                else:
                    replies.append(r)
            kept += len(replies)
            samples.append({"review_id": row["review_id"], "product_id": row["product_id"],
                            "product_name": row["product_name"], "text": row["text"], "replies": replies})
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(rows)} {(time.time() - t0) / (i + 1):.1f}s/review", flush=True)
        sync(device)
        sec = (time.time() - t0) / max(1, len(rows))
        (out / "samples.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples), "utf-8")
        run.metrics |= {"reviews": len(rows), "replies": kept, "dropped": dropped, "duplicates": dups, "s_per_review": sec}
        print(f"reviews {len(rows)} replies {kept} dropped {dropped} duplicates {dups} {sec:.2f}s/review")


def cmd_acts(a):
    out, device = Path(a.out_dir), pick_device(a.device)
    samples = read_jsonl(out / "samples.jsonl")
    samples = samples[:a.limit] if a.limit else samples
    rows = {r["review_id"]: r for r in find_rows()}
    cfg = {k: v for k, v in vars(a).items() if k != "fn"} | {"device": device}
    with log_run("neurons", {"cmd": "acts", **cfg}) as run:
        tok, model = load(a.model, device)
        inner = model.model
        softcap = getattr(model.config, "final_logit_softcapping", None)
        n = sum(len(s["replies"]) for s in samples)
        mlp = np.zeros((n, N_LAYERS, D_MLP), np.float16)
        resid = np.zeros((n, N_LAYERS, model.config.hidden_size), np.float32)
        logprob, n_tok = np.zeros(n, np.float32), np.zeros(n, np.int32)
        ri, pi = np.zeros(n, np.int32), np.zeros(n, np.int32)
        state, got_mlp, got_res, handles = {}, {}, {}, []

        def pre(layer):
            def hook(mod, args):
                got_mlp[layer] = (args[0].float() * state["w"]).sum(1)
            return hook

        def post(layer):
            def hook(mod, args, output):
                got_res[layer] = ((output[0] if isinstance(output, tuple) else output).float() * state["w"]).sum(1)
            return hook

        for l, layer in enumerate(inner.layers):
            handles += [layer.mlp.down_proj.register_forward_pre_hook(pre(l)), layer.register_forward_hook(post(l))]
        t0, row_i, peak = time.time(), 0, 0.0
        with torch.no_grad():
            for si, s in enumerate(samples):
                if not s["replies"]:
                    continue
                prefix = ids_of(tok, prompt_of(tok, rows[s["review_id"]]))
                tails = [ids_of(tok, nl.escape_reply(r)) for r in s["replies"]]
                seqs = [prefix + t for t in tails]
                n_rep = [nl.n_reply_tokens(len(t)) for t in tails]
                T = max(map(len, seqs))
                ids = torch.tensor([x + [tok.pad_token_id] * (T - len(x)) for x in seqs], device=device)
                att = torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x in seqs], device=device)
                w = torch.zeros(len(seqs), T, 1, device=device)
                for b, k in enumerate(n_rep):  # weight 1/n on the reply tokens
                    w[b, len(prefix):len(prefix) + k] = 1 / k
                state["w"] = w
                h = inner(input_ids=ids, attention_mask=att).last_hidden_state
                for b, k in enumerate(n_rep):  # mean log-probability of the reply tokens
                    logits = model.lm_head(h[b, len(prefix) - 1:len(prefix) - 1 + k]).float()
                    if softcap:
                        logits = torch.tanh(logits / softcap) * softcap
                    tgt = ids[b, len(prefix):len(prefix) + k]
                    logprob[row_i + b] = (logits.log_softmax(-1).gather(1, tgt[:, None]).mean()).item()
                m = torch.stack([got_mlp[l] for l in range(N_LAYERS)], 1).cpu().numpy()
                r = torch.stack([got_res[l] for l in range(N_LAYERS)], 1).cpu().numpy()
                peak = max(peak, float(np.abs(m).max()))
                if not np.isfinite(m).all() or np.abs(m).max() > 6e4:
                    raise ValueError("MLP activations do not fit in float16")
                mlp[row_i:row_i + len(seqs)], resid[row_i:row_i + len(seqs)] = m, r
                n_tok[row_i:row_i + len(seqs)] = n_rep
                ri[row_i:row_i + len(seqs)], pi[row_i:row_i + len(seqs)] = si, range(len(seqs))
                row_i += len(seqs)
                if (si + 1) % 10 == 0:
                    print(f"{si + 1}/{len(samples)} {(time.time() - t0) / (si + 1):.1f}s/review", flush=True)
        for h in handles:
            h.remove()
        np.savez(out / "acts.npz", mlp=mlp, resid=resid, logprob=logprob, n_tok=n_tok, review_index=ri, reply_index=pi)
        run.metrics |= {"replies": n, "max_abs_mlp": peak, "max_abs_resid": float(np.abs(resid).max())}
        print(f"replies {n} max|mlp| {peak:.1f} max|resid| {np.abs(resid).max():.1f} {time.time() - t0:.0f}s")


def cmd_judge_prep(a):
    out, dest = Path(a.out_dir), Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    with log_run("neurons", {"cmd": "judge-prep", "batch": a.batch}) as run:
        texts, key = nl.judge_prep(read_jsonl(out / "samples.jsonl"), a.batch)
        for f, t in texts.items():
            (dest / f"{f}.txt").write_text(t, "utf-8")
        (out / "key.json").write_text(json.dumps(key), "utf-8")
        run.metrics["files"] = len(texts)
        print(f"{len(texts)} files in {dest}")


def cmd_judge_join(a):
    out, src = Path(a.out_dir), Path(a.src)
    samples = read_jsonl(out / "samples.jsonl")
    with log_run("neurons", {"cmd": "judge-join"}) as run:
        key = json.loads((out / "key.json").read_text("utf-8"))
        outs = {f: json.loads((src / f"out_{f}.json").read_text("utf-8")) for f in key}
        scores = nl.judge_join(key, outs, [len(s["replies"]) for s in samples])
        (out / "scores.json").write_text(json.dumps(scores), "utf-8")
        agree, both, total = nl.pair_agreement(scores)
        flat = np.array([p for rev in scores for p in rev])
        cen = np.concatenate([np.array(rev) - np.array(rev).mean(0) for rev in scores if rev])
        rho = nl.spearman(cen[:, 0], cen[:, 1])
        run.metrics |= {"pair_agreement": agree, "pairs_untied_both": both, "pairs": total, "spearman_within": rho}
        print(f"pair agreement {agree:.3f} on {both}/{total} pairs; Spearman (within review) {rho:.3f}; "
              f"raw Spearman {nl.spearman(flat[:, 0], flat[:, 1]):.3f}")


def cmd_analyse(a):
    out = Path(a.out_dir)
    samples = read_jsonl(out / "samples.jsonl")
    scores = json.loads((out / "scores.json").read_text("utf-8"))
    with log_run("neurons", {"cmd": "analyse", "nperm": a.nperm}) as run:
        z = np.load(out / "acts.npz")
        ri, pi = z["review_index"], z["reply_index"]
        y = np.array([np.mean(scores[i][j]) for i, j in zip(ri, pi)])
        keep = np.flatnonzero(nl.keep_rows(ri, y))
        print(f"{len(keep)} of {len(ri)} replies, {len(set(ri[keep].tolist()))} reviews kept", flush=True)
        mlp, R = z["mlp"], z["resid"][keep].reshape(len(keep), -1)
        X = np.empty((len(keep), mlp.shape[1] * mlp.shape[2]), np.float32)
        for s in range(0, len(keep), 64):
            X[s:s + 64] = mlp[keep[s:s + 64]].reshape(len(keep[s:s + 64]), -1)
        del mlp
        review, y = ri[keep], y[keep]
        product = np.array([samples[i]["product_id"] for i in review])
        t0 = time.time()
        res = nl.analyse(X, R, y, review, product, z["n_tok"][keep], z["logprob"][keep], D_MLP, R.shape[1] // N_LAYERS,
                         nperm=a.nperm)
        yc = nl.centre(y.astype(np.float64), review)
        (out / "analysis.json").write_text(json.dumps(res, indent=1), "utf-8")
        (out / "neurons.json").write_text(json.dumps(nl.top_neurons(X, yc, D_MLP, 200), indent=1), "utf-8")
        print(f"analysis {time.time() - t0:.0f}s; {res['n_reviews']} reviews, {res['n_pairs']} pairs")
        print("baselines (acc, lo, hi):", {k: [round(x, 3) for x in v] for k, v in res["baselines"].items()})
        for mode in ("raw", "confound_adjusted"):
            print(f"[{mode}]  acc [95% CI] | null mean / p95   (neurons: max over layers; all: top k over all layers)")
            for kind, g in (("neurons", "max_layers"), ("neurons", "all"), ("resid", "max_layers")):
                for k, v in res[mode][kind][g].items():
                    ci = res[mode][kind][g][k].get("ci")
                    layer = f" L{v['layer']}" if "layer" in v else ""
                    print(f"  {kind:7s} {g:10s} {k:5s} {v['acc']:.3f}{layer}"
                          + (f" [{ci[0]:.3f},{ci[1]:.3f}]" if ci else "") + f" | {v['null_mean']:.3f} / {v['null_p95']:.3f}")
        run.metrics["best_raw_neurons_k50"] = res["raw"]["neurons"]["max_layers"]["k50"]["acc"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out-dir", default=str(REPO_ROOT / "data/neurons"))

    def model_args(p):
        p.add_argument("--device", default=None, help="default: cuda if available, else mps")
        p.add_argument("--model", default=MODEL_ID, help="hub id (pinned revision) or a local folder")
        p.add_argument("--limit", type=int, default=0)

    p = sub.add_parser("sample", parents=[common])
    model_args(p)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_sample)
    p = sub.add_parser("acts", parents=[common])
    model_args(p)
    p.set_defaults(fn=cmd_acts)
    p = sub.add_parser("judge-prep", parents=[common])
    p.add_argument("--batch", type=int, default=37)
    p.add_argument("--dest", required=True)
    p.set_defaults(fn=cmd_judge_prep)
    p = sub.add_parser("judge-join", parents=[common])
    p.add_argument("--src", required=True)
    p.set_defaults(fn=cmd_judge_join)
    p = sub.add_parser("analyse", parents=[common])
    p.add_argument("--nperm", type=int, default=50)
    p.set_defaults(fn=cmd_analyse)
    args = ap.parse_args()
    args.fn(args)
