"""Does the "funny" direction found on L0's train-review jokes hold on the three blind ratings (other reviews, several models)?

The direction and the screened features are fixed on scripts/joke_funny.py data; nothing is fitted here. Also: where the top
features fire, and how often the highest-scored of the 4 jokes of a review is funny.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from joke_anatomy import encode, load_model, read
from joke_funny import ADAPTER, MODEL, SAE
from roastlm.activations import capture_resid_post
from roastlm.modeling import load_tokenizer
from roastlm.runlog import log_run
from roastlm.saelab import JumpReLUSAE, auc
from roastlm.schema import FIELDS

LAYERS = (7, 13)
FEATS = [(L, t["feature"], t["auc"]) for L in LAYERS for t in json.loads(Path("runs/sae/joke_funny.json").read_text())["screen"][str(L)]["top"] if t["p_corrected"] < .05]


@torch.no_grad()
def main():
    with log_run("joke_funny_check", {"features": FEATS}) as run:
        train = {r["review_id"]: r for r in read("data/dataset_full/train.jsonl")}
        marks = {r["review_id"]: r["ratings"] for r in read("data/pick/ratings.jsonl")}
        rows = [("pick", i["review_id"], {**train[i["review_id"]]}, o["reply"], marks[i["review_id"]][o["key"]]["funny"])
                for i in read("data/pick/items.jsonl") if i["review_id"] in marks for o in i["options"] if o["condition"] == "L0_sample"]
        seen = set()
        for d in ("rating", "rating2", "rating3"):
            rate = {r["review_id"]: r["ratings"] for r in read(f"data/{d}/ratings.jsonl")}
            for i in read(f"data/{d}/items.jsonl"):
                lab = {"is_complaint": True, "category": ["качество"], "target": ["товар"], "language": "ru"}  # neutral, same for all
                for o in i["options"]:
                    if (i["review_id"], o["reply"]) not in seen:
                        seen.add((i["review_id"], o["reply"]))
                        rows.append((d, i["review_id"], {"product_name": i["product_name"], "text": i["text"], **lab}, o["reply"], rate[i["review_id"]][o["key"]]["funny"]))
        tok, model = load_tokenizer(MODEL), load_model(MODEL, ADAPTER, "cuda")
        saes = {L: JumpReLUSAE.load(SAE, L, "cuda") for L in LAYERS}
        x, z, fire = {L: [] for L in LAYERS}, {f[:2]: [] for f in FEATS}, defaultdict(list)
        for _, _, row, reply, _ in rows:
            ids, _, start = encode(tok, {"row": row, "pred": {**{k: row[k] for k in FIELDS}, "reply": reply}})
            h = capture_resid_post(model, torch.tensor([ids], device="cuda"), LAYERS)
            for L in LAYERS:
                r = h[L][0, start:].float()
                x[L].append(r.mean(0))
                a = saes[L].encode(r)
                for k in z:
                    if k[0] == L:
                        z[k].append(float(a[:, k[1]].mean()))
                        fire[k] += [(float(v), tok.decode([t]), reply) for v, t in zip(a[:, k[1]], ids[start:])]
        y, src = torch.tensor([r[4] > 0 for r in rows]).cuda(), [r[0] for r in rows]
        pick, rev = torch.tensor([s == "pick" for s in src]).cuda(), [r[1] for r in rows]
        res = {"n": len(rows), "external": int((~pick).sum()), "external_funny": int((y & ~pick).sum())}

        def check(s):
            out = {"all": auc(s[~pick & y], s[~pick & ~y])}
            for d in ("rating", "rating2", "rating3"):
                m = torch.tensor([v == d for v in src]).cuda()
                out[d] = auc(s[m & y], s[m & ~y])
            groups = defaultdict(list)
            for i, v in enumerate(rev):
                if src[i] != "pick":
                    groups[src[i], v].append(i)
            keys, rng, boot = sorted(groups), random.Random(0), []
            for _ in range(1000):
                idx = torch.tensor([i for k in rng.choices(keys, k=len(keys)) for i in groups[k]]).cuda()
                boot.append(auc(s[idx][y[idx]], s[idx][~y[idx]]))
            boot.sort()
            out["ci95"] = [boot[25], boot[974]]
            best = [max(g, key=lambda i: float(s[i])) for g in groups.values() if len(g) > 1]
            out["best_of_review_funny"] = float(y[best].float().mean())
            return out

        for L in LAYERS:
            X = torch.stack(x[L])
            res[f"direction_L{L}"] = check(X @ (X[pick & y].mean(0) - X[pick & ~y].mean(0)))
        for L, f, a in FEATS:
            s = torch.tensor(z[L, f]).cuda() * (1 if a > .5 else -1)
            top = sorted(fire[L, f], reverse=True)
            res[f"L{L}/{f}"] = {"auc_pick": a, **check(s), "tokens": [t for _, t, _ in top[:25]], "jokes": list(dict.fromkeys(j for *_, j in top))[:5]}
        base = [i for i in range(len(rows)) if src[i] != "pick"]
        res["base_rate_funny"] = float(y[base].float().mean())
        run.metrics.update({k: v for k, v in res.items() if k != "tokens"})
        Path("runs/sae/joke_funny_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
        for k, v in res.items():
            print(k, json.dumps(v, ensure_ascii=False)[:1000])


if __name__ == "__main__":
    main()
