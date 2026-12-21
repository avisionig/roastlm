"""Do the base model's joke features react to what the user found funny?

The untrained 1B reads every rated Russian reply (two blind ratings, 8 x 30) after the same review. Three features were
chosen beforehand from joke_observe.json by their Neuronpedia labels, not by how well they fit the ratings.
"""
import json
import random
from pathlib import Path

import torch

from joke_anatomy import encode, load_model, read
from roastlm.activations import capture_resid_post
from roastlm.modeling import load_tokenizer
from roastlm.runlog import log_run
from roastlm.saelab import JumpReLUSAE, auc

FEATURES = {"L13 jokes and puns": (13, 1983), "L13 punchline because": (13, 4994), "L17 humorous explanations": (17, 1991)}
MODEL, SAE = "models/gemma-3-1b-it", "models/gemma-scope-2-1b-it"


@torch.no_grad()
def main():
    with log_run("joke_taste", {"features": FEATURES}) as run:
        tok = load_tokenizer(MODEL)
        model = load_model(MODEL, None, "cuda")
        saes = {L: JumpReLUSAE.load(SAE, L, "cuda") for L in (13, 17)}
        rows, seen = [], set()
        for d in ("data/rating", "data/rating2"):
            ratings = {r["review_id"]: r["ratings"] for r in read(f"{d}/ratings.jsonl")}
            for it in read(f"{d}/items.jsonl"):
                for o in it["options"]:
                    if (it["review_id"], o["reply"]) in seen:
                        continue  # two models gave the same reply
                    seen.add((it["review_id"], o["reply"]))
                    # the same neutral label for every reply, so that only the reply differs
                    pred = {"is_complaint": True, "category": ["качество"], "target": ["товар"], "language": "ru", "reply": o["reply"]}
                    ids, _, start = encode(tok, {"row": {"product_name": it["product_name"], "text": it["text"]}, "pred": pred})
                    h = capture_resid_post(model, torch.tensor([ids], device="cuda"), (13, 17))
                    z = {L: saes[L].encode(h[L][0, start:].float()) for L in (13, 17)}
                    rows.append({"set": d, "review": it["review_id"], "reply": o["reply"], "condition": o["condition"],
                                 "funny": ratings[it["review_id"]][o["key"]]["funny"], "words": len(o["reply"].split()),
                                 **{n: float(z[L][:, f].mean()) for n, (L, f) in FEATURES.items()}})
        y = torch.tensor([r["funny"] >= 1 for r in rows])
        reviews = sorted({r["review"] for r in rows})
        by = {v: [i for i, r in enumerate(rows) if r["review"] == v] for v in reviews}
        rng = random.Random(0)
        res = {"n": len(rows), "funny": int(y.sum())}
        for n in [*FEATURES, "words"]:
            x = torch.tensor([float(r[n]) for r in rows])
            boot = []
            for _ in range(1000):  # resample reviews, not replies
                idx = torch.tensor([i for v in rng.choices(reviews, k=len(reviews)) for i in by[v]])
                if 0 < y[idx].sum() < len(idx):
                    boot.append(auc(x[idx][y[idx]], x[idx][~y[idx]]))
            boot.sort()
            res[n] = {"auc": auc(x[y], x[~y]), "ci95": [boot[int(.025 * len(boot))], boot[int(.975 * len(boot)) - 1]],
                      "mean_funny": float(x[y].mean()), "mean_not": float(x[~y].mean())}
            print(n, {k: ([round(a, 2) for a in v] if isinstance(v, list) else round(v, 2)) for k, v in res[n].items()}, flush=True)
        run.metrics.update(res)
        Path("runs/sae/joke_taste.json").write_text(json.dumps({"summary": res, "rows": rows}, ensure_ascii=False, indent=1), "utf-8")
        print(res["n"], "replies, funny", res["funny"])


if __name__ == "__main__":
    main()
