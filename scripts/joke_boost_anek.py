"""joke_boost.py for the 1B trained on all jokes (L0anekall), on collected reviews that nothing has used before.

The funny direction is recomputed in this model: it reads the same rated jokes (written by L0, marks by the user).
Replies: unchanged, layer 7 x2 and x4, layer 13 x4, and a random direction of the same length as layer 7 x4.
"""
import json
from pathlib import Path

import torch

from joke_anatomy import encode, load_model, read, write_replies
from joke_funny import MODEL
from roastlm.activations import capture_resid_post
from roastlm.modeling import generate, load_tokenizer
from roastlm.runlog import log_run
from roastlm.schema import FIELDS
from roastlm.student import build_messages, parse_output

ADAPTER, SETTINGS = "runs/lora/L0anekall_r16_s0", ((7, 2), (7, 4), (13, 4))


@torch.no_grad()
def main():
    with log_run("joke_boost_anek", {"adapter": ADAPTER, "settings": SETTINGS}) as run:
        train = {r["review_id"]: r for r in read("data/dataset_full/train.jsonl")}
        marks = {r["review_id"]: r["ratings"] for r in read("data/pick/ratings.jsonl")}
        tok, model = load_tokenizer(MODEL), load_model(MODEL, ADAPTER, "cuda")
        acts = {(L, f): [] for L in (7, 13) for f in (True, False)}
        for i in read("data/pick/items.jsonl"):
            for o in i["options"]:
                if i["review_id"] in marks and o["condition"] == "L0_sample":
                    row = train[i["review_id"]]
                    ids, _, start = encode(tok, {"row": row, "pred": {**{k: row[k] for k in FIELDS}, "reply": o["reply"]}})
                    h = capture_resid_post(model, torch.tensor([ids], device="cuda"), (7, 13))
                    for L in (7, 13):
                        acts[L, marks[i["review_id"]][o["key"]]["funny"] > 0].append(h[L][0, start:].float().mean(0))
        d = {L: torch.stack(acts[L, True]).mean(0) - torch.stack(acts[L, False]).mean(0) for L in (7, 13)}
        fresh = [r for r in read("data/split/unused.jsonl") if r["rating"] <= 3]
        preds = [parse_output(t) for t in generate(model, tok, [build_messages(r) for r in fresh])]
        its = [{"row": r, "pred": p} for r, p in zip(fresh, preds) if p and p["is_complaint"] and p["language"] == "ru"]
        tok.padding_side = "right"
        ids = [encode(tok, i, upto_reply=True)[0] for i in its]
        replies = {"as is": write_replies(model, tok, ids)}
        for L, a in SETTINGS:
            replies[f"funny L{L} x{a}"] = write_replies(model, tok, ids, a * d[L], L)
        rnd = torch.randn(d[7].shape, generator=torch.Generator().manual_seed(7)).to(d[7])
        replies["random L7 x4"] = write_replies(model, tok, ids, 4 * rnd / rnd.norm() * d[7].norm(), 7)
        norms = {f"L{L}": float(v.norm()) for L, v in d.items()}
        run.metrics.update(n=len(its), norms=norms)
        out = {"norms": norms, "reviews": [{k: i["row"][k] for k in ("review_id", "product_name", "text")} for i in its], "replies": replies}
        Path("runs/sae/joke_boost_anek.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
        print(len(fresh), "fresh,", len(its), "used", norms)


if __name__ == "__main__":
    main()
