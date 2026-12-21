"""How does the tuned 1B (L0) produce a joke? Val + test reviews, no training, about 4 GB of GPU memory.

observe: 1) can "roast vs polite" be read from the residual before the first answer token, and right before the reply;
         2) SAE features on reply tokens: jokes vs polite replies in L0, and the base model reading the same text.
intervene: 3) force the opposite is_complaint label and let the model write the reply;
           4) add or remove the joke direction (mean joke - mean polite reply residual) at one layer while the reply is written,
              with a random direction of the same length as control. Directions come from val, effects are measured on test.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from roastlm import config as C
from roastlm.activations import capture_resid_post
from roastlm.modeling import load_tokenizer, render
from roastlm.runlog import log_run
from roastlm.saelab import Fidelity, FeatureStats, JumpReLUSAE, auc, top_features, unit
from roastlm.student import build_messages, parse_output, target_json

GEN = "L0plus_r16_s0"
POLITE = re.compile(r"^(рад[ыа]?\b|приятно|спасибо|благодар|отлично|здорово|хорошо|замечательно|супер|мы рады)|қуаныш|рахмет|рақмет", re.I)
MARK = '"reply": "'


def read(path):
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x]


def load_model(base, adapter, device):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    if adapter:
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    return m.to(device).eval()


def items():
    """Reviews with L0's own greedy answer. joke = the model itself called the review a complaint."""
    texts = {r["review_id"]: r for p in ("data/dataset/val.jsonl", "data/split/test_seen.jsonl", "data/split/test_unseen.jsonl") for r in read(p)}
    out = []
    for split in ("val", "test"):
        for g in read(f"runs/gen/{GEN}/{split}.jsonl"):
            if g["pred"]:
                out.append({"split": split, "row": texts[g["review_id"]], "pred": g["pred"], "joke": g["pred"]["is_complaint"]})
    return out


def encode(tok, it, upto_reply=False, flip=False):
    """Returns (ids, n_prompt, reply_start). With upto_reply the text stops right before the first reply token."""
    prompt = render(tok, build_messages(it["row"]), True)
    pred = dict(it["pred"])
    if flip:
        pred["is_complaint"] = not pred["is_complaint"]
    ans = target_json(pred)
    cut = ans.index(MARK) + len(MARK)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    head = enc(prompt + ans[:cut])
    if upto_reply:
        return head, len(enc(prompt)), len(head)
    full = enc(prompt + ans[:-2])  # without the closing quote and brace
    start = next((i for i, (a, b) in enumerate(zip(head, full)) if a != b), len(head))
    return full, len(enc(prompt)), start


def cv_auc(x, y, folds=5):
    """Cross-validated AUC of the mean-difference direction."""
    idx = torch.arange(len(y)) % folds
    s = torch.zeros(len(y))
    for f in range(folds):
        tr, te = idx != f, idx == f
        d = x[tr & y].mean(0) - x[tr & ~y].mean(0)
        s[te] = (x[te] - x[tr].mean(0)) @ d
    return auc(s[y], s[~y])


@torch.no_grad()
def observe(args, tok, its, run):
    sae_dir = args.sae_dir
    res, stats, fid = {"auc": {}}, {}, {}
    saes = {L: JumpReLUSAE.load(sae_dir, L, args.device) for L in C.SAE_LAYERS}
    y = torch.tensor([i["joke"] for i in its])
    means = {}
    for name, adapter in (("L0", args.adapter), ("B0", None)):
        model = load_model(args.model, adapter, args.device)
        pts = {p: {L: [] for L in C.SAE_LAYERS} for p in ("before_answer", "before_reply")}
        for L in C.SAE_LAYERS:
            for k in ("joke", "polite"):
                stats[name, L, k] = FeatureStats(C.D_SAE)
                fid[name, L, k] = Fidelity(C.D_MODEL)
        for it in its:
            ids, n, start = encode(tok, it)
            got = capture_resid_post(model, torch.tensor([ids], device=args.device), C.SAE_LAYERS)
            k = "joke" if it["joke"] else "polite"
            for L in C.SAE_LAYERS:
                h = got[L][0].float()
                pts["before_answer"][L].append(h[n - 1].cpu())
                pts["before_reply"][L].append(h[start - 1].cpu())
                x = h[start:]
                z = saes[L].encode(x)
                stats[name, L, k].update(z.cpu())
                fid[name, L, k].update(x.cpu(), saes[L].decode(z).cpu(), z.cpu())
                if name == "L0" and it["split"] == "val":
                    means.setdefault((L, k), []).append(x.mean(0).cpu())
        res["auc"][name] = {p: {L: cv_auc(torch.stack(v[L]), y) for L in C.SAE_LAYERS} for p, v in pts.items()}
        del model
        print(name, "done", flush=True)
    res["fidelity"] = {f"{n}_{L}_{k}": v.result() for (n, L, k), v in fid.items()}
    res["features"] = {}
    for L in C.SAE_LAYERS:
        dec = unit(saes[L].w_dec).cpu()
        zero = torch.zeros(C.D_SAE)
        j, p = stats["L0", L, "joke"], stats["L0", L, "polite"]
        bj, bp = stats["B0", L, "joke"], stats["B0", L, "polite"]
        res["features"][L] = {"polite_to_joke": top_features(p.mean(), j.mean(), p.rate(), j.rate(), zero, 12, 0.01),
                              "base_to_L0_on_jokes": top_features(bj.mean(), j.mean(), bj.rate(), j.rate(), zero, 12, 0.01),
                              "base_polite_to_joke": top_features(bp.mean(), bj.mean(), bp.rate(), bj.rate(), zero, 12, 0.01)}
        d = torch.stack(means[L, "joke"]).mean(0) - torch.stack(means[L, "polite"]).mean(0)
        c = dec @ unit(d)
        res["features"][L]["direction_top"] = [(int(i), round(float(c[i]), 3)) for i in c.abs().topk(8).indices]
        torch.save(d, f"runs/sae/joke_dir_L{L}.pt")
    Path("runs/sae/joke_observe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    run.metrics["auc"] = res["auc"]
    print(json.dumps(res["auc"], indent=1))


@torch.no_grad()
def write_replies(model, tok, ids_list, vec=None, layer=None, batch=24):
    """Greedy continuation after `"reply": "`. vec is added at the last position of every step, so only while writing."""
    handle = None
    if vec is not None:
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            h[:, -1:, :] += vec.to(h)
            return output
        handle = model.model.layers[layer].register_forward_hook(hook)
    out = []
    try:
        for i in range(0, len(ids_list), batch):
            b = ids_list[i:i + batch]
            n = max(map(len, b))
            ids = torch.tensor([[tok.pad_token_id] * (n - len(x)) + x for x in b], device=model.device)
            mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in b], device=model.device)
            g = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=32, pad_token_id=tok.pad_token_id)
            out += [tok.decode(x, skip_special_tokens=True).split('"}')[0].strip() for x in g[:, n:]]
    finally:
        if handle:
            handle.remove()
    return out


def intervene(args, tok, its, run):
    model = load_model(args.model, args.adapter, args.device)
    test = [i for i in its if i["split"] == "test"]
    test.sort(key=lambda i: hashlib.sha256(("anatomy" + i["row"]["review_id"]).encode()).hexdigest())
    groups = {"complaint": [i for i in test if i["joke"]][:args.n], "praise": [i for i in test if not i["joke"]][:args.n]}
    res = {}

    def record(name, group, replies):
        share = sum(bool(POLITE.search(r)) for r in replies) / len(replies)
        res[f"{group}|{name}"] = {"polite_share": share, "replies": replies}
        print(f"{group:<10}{name:<26}polite {share:.2f}  {replies[:3]}", flush=True)

    for g, xs in groups.items():
        plain = [encode(tok, i, upto_reply=True)[0] for i in xs]
        record("as is", g, write_replies(model, tok, plain))
        record("label flipped", g, write_replies(model, tok, [encode(tok, i, upto_reply=True, flip=True)[0] for i in xs]))
        for L in args.layers:
            d = torch.load(f"runs/sae/joke_dir_L{L}.pt")
            rand = torch.randn(d.shape, generator=torch.Generator().manual_seed(L))
            rand = rand / rand.norm() * d.norm()
            sign = -1 if g == "complaint" else 1
            for a in args.alphas:
                record(f"joke dir L{L} x{sign * a:g}", g, write_replies(model, tok, plain, sign * a * d, L))
            record(f"random L{L} x{args.alphas[-1]:g}", g, write_replies(model, tok, plain, args.alphas[-1] * rand, L))
    res["reviews"] = {g: [i["row"]["text"] for i in xs] for g, xs in groups.items()}
    out = Path(f"runs/sae/joke_intervene_{'_'.join(map(str, args.layers))}.json")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    run.metrics.update({k: v["polite_share"] for k, v in res.items() if k != "reviews"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["observe", "intervene"])
    ap.add_argument("--adapter", default=f"runs/lora/{GEN}")
    ap.add_argument("--model", default="models/gemma-3-1b-it")
    ap.add_argument("--sae-dir", default="models/gemma-scope-2-1b-it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=48, help="reviews per group for interventions")
    ap.add_argument("--layers", type=int, nargs="+", default=list(C.SAE_LAYERS))
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0, 2.0])
    args = ap.parse_args()
    Path("runs/sae").mkdir(parents=True, exist_ok=True)
    with log_run("joke_anatomy", vars(args)) as run:
        tok = load_tokenizer(args.model)
        its = items()
        print("reviews", len(its), "jokes", sum(i["joke"] for i in its), "of them polite-looking",
              sum(bool(POLITE.search(i["pred"]["reply"])) for i in its if i["joke"]), "| praise not polite-looking",
              sum(not POLITE.search(i["pred"]["reply"]) for i in its if not i["joke"]), flush=True)
        (observe if args.stage == "observe" else intervene)(args, tok, its, run)


if __name__ == "__main__":
    main()
