"""What differs inside the tuned 1B (L0) between its own jokes that the user marked funny and those they did not?

Data: L0's sampled jokes on train reviews rated in scripts/pick.py. The same model re-reads its jokes after the same labels.
1) probability: how likely the joke was for the model itself; 2) residual: cross-validated AUC of the mean-difference direction,
folds by review, before the reply and over its tokens; 3) three joke features fixed beforehand, also by thirds of the joke;
4) all SAE features, with a max-statistic permutation test, since thousands are tried at once.
"""
import json
import random
from pathlib import Path

import torch

from joke_anatomy import encode, load_model, read
from roastlm.activations import capture_resid_post
from roastlm.config import SAE_LAYERS
from roastlm.modeling import load_tokenizer
from roastlm.runlog import log_run
from roastlm.saelab import JumpReLUSAE, auc
from roastlm.schema import FIELDS

MODEL, SAE, ADAPTER = "models/gemma-3-1b-it", "models/gemma-scope-2-1b-it", "runs/lora/L0plus_r16_s0"
FIXED = {"L13 jokes and puns": (13, 1983), "L13 punchline because": (13, 4994), "L17 humorous explanations": (17, 1991)}
PERMS = 200


def ranks(x):
    """Average ranks per column (ties shared), 0..n-1."""
    s = x.sort(0).values.T.contiguous()
    q = x.T.contiguous()
    return ((torch.searchsorted(s, q) + torch.searchsorted(s, q, right=True) - 1) / 2).T


def aucs(r, y):
    n1, n0 = int(y.sum()), int((~y).sum())
    return (r[y].sum(0) - n1 * (n1 - 1) / 2) / (n1 * n0)


def cv(x, y, fold):
    s = torch.zeros(len(y), device=x.device)
    for f in range(5):
        tr, te = fold != f, fold == f
        d = x[tr & y].mean(0) - x[tr & ~y].mean(0)
        s[te] = (x[te] - x[tr].mean(0)) @ d
    return auc(s[y], s[~y])


def p_value(value, null):
    return (1 + sum(v >= value for v in null)) / (1 + len(null))


@torch.no_grad()
def main():
    with log_run("joke_funny", {"perms": PERMS, "adapter": ADAPTER}) as run:
        rows = {r["review_id"]: r for r in read("data/dataset_full/train.jsonl")}
        marks = {r["review_id"]: r["ratings"] for r in read("data/pick/ratings.jsonl")}
        jokes = [(i["review_id"], o["reply"], marks[i["review_id"]][o["key"]]["funny"]) for i in read("data/pick/items.jsonl")
                 if i["review_id"] in marks for o in i["options"] if o["condition"] == "L0_sample"]
        tok, model = load_tokenizer(MODEL), load_model(MODEL, ADAPTER, "cuda")
        saes = {L: JumpReLUSAE.load(SAE, L, "cuda") for L in SAE_LAYERS}
        mean, before, feats = ({L: [] for L in SAE_LAYERS} for _ in range(3))
        logp, worst, words, thirds = [], [], [], {n: [] for n in FIXED}
        for rid, reply, _ in jokes:
            pred = {**{k: rows[rid][k] for k in FIELDS}, "reply": reply}
            ids, _, start = encode(tok, {"row": rows[rid], "pred": pred})
            t = torch.tensor([ids], device="cuda")
            h = capture_resid_post(model, t, SAE_LAYERS)
            lp = model(t).logits[0, start - 1:-1].float().log_softmax(-1).gather(1, t[0, start:, None])[:, 0]
            logp.append(float(lp.mean())), worst.append(float(lp.min())), words.append(len(reply.split()))
            z = {}
            for L in SAE_LAYERS:
                x = h[L][0].float()
                mean[L].append(x[start:].mean(0)), before[L].append(x[start - 1])
                z[L] = saes[L].encode(x[start:])
                feats[L].append(z[L].mean(0))
            for n, (L, f) in FIXED.items():
                thirds[n].append([float(c.mean()) if len(c) else float("nan") for c in z[L][:, f].tensor_split(3)])
        y = torch.tensor([s > 0 for *_, s in jokes], device="cuda")
        ids = sorted({j[0] for j in jokes})
        random.Random(0).shuffle(ids)
        fold = torch.tensor([ids.index(j[0]) % 5 for j in jokes], device="cuda")
        g = torch.Generator().manual_seed(0)
        perms = [y[torch.randperm(len(y), generator=g).cuda()] for _ in range(PERMS)]
        res = {"jokes": len(y), "funny": int(y.sum()), "reviews": len(ids), "reviews_with_funny": len({j[0] for j in jokes if j[2] > 0})}

        for name, v in (("mean_logprob", logp), ("worst_token_logprob", worst), ("words", words)):
            v = torch.tensor(v, device="cuda", dtype=torch.float)
            a = auc(v[y], v[~y])
            res[name] = {"auc": a, "p": p_value(abs(a - .5), [abs(auc(v[q], v[~q]) - .5) for q in perms]),
                         "funny": float(v[y].mean()), "not": float(v[~y].mean())}
        for where, d in (("before_reply", before), ("reply_mean", mean)):
            for L in SAE_LAYERS:
                x = torch.stack(d[L])
                a = cv(x, y, fold)
                null = [cv(x, q, fold) for q in perms]
                res[f"residual_{where}_L{L}"] = {"auc": a, "p": p_value(a, null), "null95": sorted(null)[int(.95 * PERMS)]}
        for n, (L, f) in FIXED.items():
            v = torch.stack(feats[L])[:, f]
            a = auc(v[y], v[~y])
            t = torch.tensor(thirds[n], device="cuda")
            res[n] = {"auc": a, "p": p_value(abs(a - .5), [abs(auc(v[q], v[~q]) - .5) for q in perms]),
                      "thirds_funny": t[y].nanmean(0).tolist(), "thirds_not": t[~y].nanmean(0).tolist()}
        res["screen"] = {}
        for L in SAE_LAYERS:
            x = torch.stack(feats[L])
            keep = ((x > 0).float().mean(0) >= .05).nonzero()[:, 0]
            r = ranks(x[:, keep])
            a = aucs(r, y)
            null = [float((aucs(r, q) - .5).abs().max()) for q in perms]
            top = (a - .5).abs().topk(8).indices
            res["screen"][L] = {"tested": len(keep), "top": [{"feature": int(keep[i]), "auc": float(a[i]),
                "p_corrected": p_value(float((a[i] - .5).abs()), null)} for i in top.tolist()]}
        run.metrics.update({k: v for k, v in res.items() if k != "screen"})
        Path("runs/sae/joke_funny.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
        for k, v in res.items():
            print(k, json.dumps(v, default=float)[:900])


if __name__ == "__main__":
    main()
