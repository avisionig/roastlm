"""Add the "funny" direction (user's marks: L0's funny minus not funny jokes) to the residual while L0 writes its reply.

The direction comes from train reviews, the replies are written for val complaints. Controls: no change and a random direction
of the same length. Strength is in multiples of the direction itself.
"""
import json
from pathlib import Path

import torch

from joke_anatomy import encode, items, load_model, read, write_replies
from joke_funny import ADAPTER, MODEL
from roastlm.activations import capture_resid_post
from roastlm.modeling import load_tokenizer
from roastlm.runlog import log_run
from roastlm.schema import FIELDS

LAYERS, ALPHAS = (7, 13), (1, 2, 4, 8)


@torch.no_grad()
def main():
    with log_run("joke_boost", {"layers": LAYERS, "alphas": ALPHAS, "adapter": ADAPTER}) as run:
        train = {r["review_id"]: r for r in read("data/dataset_full/train.jsonl")}
        marks = {r["review_id"]: r["ratings"] for r in read("data/pick/ratings.jsonl")}
        tok, model = load_tokenizer(MODEL), load_model(MODEL, ADAPTER, "cuda")
        acts, norms = {(L, f): [] for L in LAYERS for f in (True, False)}, {L: [] for L in LAYERS}
        for i in read("data/pick/items.jsonl"):
            for o in i["options"]:
                if i["review_id"] in marks and o["condition"] == "L0_sample":
                    row = train[i["review_id"]]
                    ids, _, start = encode(tok, {"row": row, "pred": {**{k: row[k] for k in FIELDS}, "reply": o["reply"]}})
                    h = capture_resid_post(model, torch.tensor([ids], device="cuda"), LAYERS)
                    for L in LAYERS:
                        x = h[L][0, start:].float()
                        acts[L, marks[i["review_id"]][o["key"]]["funny"] > 0].append(x.mean(0))
                        norms[L].append(x.norm(dim=-1).mean())
        val = [i for i in items() if i["split"] == "val" and i["joke"] and i["pred"]["language"] == "ru"]
        ids = [encode(tok, i, upto_reply=True)[0] for i in val]
        out = {"reviews": [{"review_id": i["row"]["review_id"], "text": i["row"]["text"]} for i in val], "replies": {"as is": write_replies(model, tok, ids)}}
        for L in LAYERS:
            d = torch.stack(acts[L, True]).mean(0) - torch.stack(acts[L, False]).mean(0)
            torch.save(d.cpu(), f"runs/sae/funny_dir_L{L}.pt")
            rnd = torch.randn(d.shape, generator=torch.Generator().manual_seed(L)).to(d)
            rnd = rnd / rnd.norm() * d.norm()
            out[f"norm_L{L}"] = {"direction": float(d.norm()), "residual": float(torch.stack(norms[L]).mean())}
            for a in ALPHAS:
                out["replies"][f"funny L{L} x{a}"] = write_replies(model, tok, ids, a * d, L)
                out["replies"][f"random L{L} x{a}"] = write_replies(model, tok, ids, a * rnd, L)
        base = out["replies"]["as is"]
        out["changed"] = {k: sum(a != b for a, b in zip(v, base)) for k, v in out["replies"].items()}
        run.metrics.update({k: v for k, v in out.items() if k not in ("reviews", "replies")}, n=len(val))
        Path("runs/sae/joke_boost.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
        print(len(val), {k: v for k, v in out.items() if k not in ("reviews", "replies")})


if __name__ == "__main__":
    main()
