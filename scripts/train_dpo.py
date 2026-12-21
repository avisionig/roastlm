"""DPO on the user's joke marks, starting from a trained LoRA adapter. The same adapter, frozen, is the reference.

Chosen and rejected answers have the same gold labels and differ only in the reply. The epoch with the lowest loss on
held-out reviews is saved. Test data is never read.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel

from roastlm import student
from roastlm.modeling import encode_example, load_model, load_tokenizer, pad_right
from roastlm.prefs import is_held, make_pairs
from roastlm.runlog import log_run


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]


def answer_logp(model, batch, pad_id):
    """Sum of log-probabilities of the answer tokens, one number per example."""
    ids, mask, labels = (t.to("cuda") for t in pad_right(batch, pad_id))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=mask).logits
    shift = labels[:, 1:]
    sel = shift != -100
    nll = F.cross_entropy(logits[:, :-1][sel].float(), shift[sel], reduction="none")
    where = sel.nonzero()[:, 0]
    return -torch.zeros(len(batch), device="cuda").index_add_(0, where, nll)


def dpo_loss(margin, ref_margin, beta):
    return -F.logsigmoid(beta * (margin - ref_margin))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gemma-3-1b-it")
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--picks", default="data/pick")
    ap.add_argument("--data", default="data/dataset_full/train.jsonl")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--sft-weight", type=float, default=0.0, help="also maximise the mean token log-probability of the chosen answer")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4, help="pairs")
    ap.add_argument("--micro-batch", type=int, help="pairs per forward pass; same gradient as the full batch")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if Path(a.out).exists() and any(Path(a.out).iterdir()):
        raise SystemExit(f"{a.out} is not empty")
    micro = a.micro_batch or a.batch_size
    with log_run("dpo", vars(a)) as run:
        t0 = time.perf_counter()
        torch.manual_seed(a.seed)
        rows = {r["review_id"]: r for r in read_jsonl(a.data)}
        pairs = make_pairs(read_jsonl(f"{a.picks}/items.jsonl"), {r["review_id"]: r for r in read_jsonl(f"{a.picks}/ratings.jsonl")}, rows)
        tok = load_tokenizer(a.model)
        for p in pairs:
            msgs = student.build_messages(p["row"])
            p["enc"] = [encode_example(tok, msgs, student.target_json({**p["row"], "reply": p[k]})) for k in ("chosen", "rejected")]
        train = [p for p in pairs if not is_held(p["row"]["review_id"])]
        held = [p for p in pairs if is_held(p["row"]["review_id"])]
        model = PeftModel.from_pretrained(load_model(a.model, four_bit=a.four_bit), a.init_adapter, is_trainable=True).eval()  # eval: no dropout
        if a.grad_checkpoint:
            # checkpointing only works in train mode, so switch dropout off by hand
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
            model.train()
            for mod in model.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = 0.0
        params = [p for p in model.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()

        def forward(part):
            lp = answer_logp(model, [e for p in part for e in p["enc"]], tok.pad_token_id).view(-1, 2)
            n = torch.tensor([sum(x != -100 for x in p["enc"][0][1]) for p in part], device="cuda")
            return lp[:, 0] - lp[:, 1], -(lp[:, 0] / n).mean()

        def margins(part):
            return forward(part)[0]

        @torch.no_grad()
        def margins_all(part):
            return torch.cat([margins(part[i:i + micro]) for i in range(0, len(part), micro)])

        for part in (train, held):
            for p, m in zip(part, margins_all(part).tolist()):
                p["ref"] = m

        def evaluate():
            m, ref = margins_all(held), torch.tensor([p["ref"] for p in held], device="cuda")
            res = {"loss": float(dpo_loss(m, ref, a.beta).mean())}
            for kind in ("sample", "taught"):
                idx = [i for i, p in enumerate(held) if p["kind"] == kind]
                res[f"prefers_funnier_{kind}"] = float((m[idx] > 0).float().mean()) if idx else None
                res[f"moved_right_{kind}"] = float((m[idx] > ref[idx]).float().mean()) if idx else None
            return res

        history = [evaluate()]
        print("pairs", len(train), "held", len(held), "start", history[0], flush=True)
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        total, step, best, rng = math.ceil(len(train) / a.batch_size) * a.epochs, 0, None, random.Random(a.seed)
        for epoch in range(1, a.epochs + 1):
            rng.shuffle(train)
            losses = []
            for i in range(0, len(train), a.batch_size):
                part = train[i:i + a.batch_size]
                total_loss = 0.0
                for j in range(0, len(part), micro):
                    sub = part[j:j + micro]
                    m, nll = forward(sub)
                    loss = a.sft_weight * nll + dpo_loss(m, torch.tensor([p["ref"] for p in sub], device="cuda"), a.beta).mean()
                    loss = loss * len(sub) / len(part)
                    loss.backward()
                    total_loss += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                for g in opt.param_groups:
                    g["lr"] = a.lr * min(1, (step + 1) / (0.1 * total)) * (1 - step / total)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                losses.append(total_loss)
                if step % 50 == 0:
                    print(f"  step {step}/{total} loss {sum(losses[-50:]) / len(losses[-50:]):.3f} {time.perf_counter() - t0:.0f}s", flush=True)
            history.append({"train_loss": sum(losses) / len(losses), **evaluate()})
            print("epoch", epoch, {k: round(v, 3) for k, v in history[-1].items() if v is not None}, f"{time.perf_counter() - t0:.0f}s", flush=True)
            if best is None or history[-1]["loss"] < best:
                best = history[-1]["loss"]
                model.save_pretrained(a.out)
                run.metrics["saved_epoch"] = epoch
        run.metrics.update(pairs=len(train), held=len(held), history=history, peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    main()
