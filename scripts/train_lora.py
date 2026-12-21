"""LoRA fine-tuning of the student with a plain PyTorch loop."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from roastlm.modeling import encode_example, load_model, load_tokenizer, lora_targets, pad_right
from roastlm.runlog import log_run
from roastlm import joke_task, student, student_en


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def reply_versions(row):
    return [row] + [{**row, "reply": v} for v in row.get("reply_variants", [])]


def pick_version(versions, epoch, index):
    """Different version of the same row in every epoch; the index shifts which one comes last."""
    return versions[(epoch + index) % len(versions)]


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def token_loss(model, batch, device, pad_id):
    """Returns (sum of loss over answer tokens, number of answer tokens)."""
    ids, mask, labels = (t.to(device) for t in pad_right(batch, pad_id))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=mask).logits
    shift = labels[:, 1:]
    sel = shift != -100
    loss = F.cross_entropy(logits[:, :-1][sel].float(), shift[sel], reduction="sum")
    return loss, int(sel.sum())



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, help="split each batch to save memory; same gradient as the full batch")
    ap.add_argument("--grad-checkpoint", action="store_true", help="recompute activations: slower, same result, less memory")
    ap.add_argument("--four-bit", action="store_true", help="QLoRA: frozen weights in 4 bits")
    ap.add_argument("--data", default="data/dataset")
    ap.add_argument("--task", choices=["ru", "en", "joke"], default="ru")
    ap.add_argument("--init-adapter", help="continue training this LoRA adapter (same rank) instead of a fresh one")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = "cuda"
    micro = args.micro_batch or args.batch_size

    with log_run("lora", vars(args)) as run:
        t0 = time.perf_counter()
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        tok = load_tokenizer(args.model, args.revision)
        task, prepare = {"ru": (student, dict), "en": (student_en, student_en.localize), "joke": (joke_task, dict)}[args.task]
        rows = {s: [prepare(r) for r in read_jsonl(Path(args.data) / f"{s}.jsonl")] for s in ("train", "val")}
        val = [encode_example(tok, task.build_messages(r), task.target_json(r)) for r in rows["val"]]
        # every row is a list of encodings: the reply and its variants, a different one is used in each epoch
        train = [[encode_example(tok, task.build_messages(r), task.target_json(v)) for v in reply_versions(r)]
                 for r in rows["train"]]

        from peft import LoraConfig, PeftModel, get_peft_model
        model = load_model(args.model, args.revision, device=device, four_bit=args.four_bit)
        cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                         target_modules=lora_targets(model), task_type="CAUSAL_LM")
        if args.init_adapter:
            model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
            if model.peft_config["default"].r != args.rank:
                raise SystemExit("--init-adapter has a different rank")
        else:
            model = get_peft_model(model, cfg)
        if args.grad_checkpoint:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
        params = [p for p in model.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

        steps_per_epoch = math.ceil(len(train) / args.batch_size)
        total = steps_per_epoch * args.epochs
        warmup = max(1, math.ceil(0.05 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, warmup))
        rng = random.Random(args.seed)

        train_losses, val_losses = [], []
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = list(range(len(train)))
            rng.shuffle(order)
            s_loss, s_tok = 0.0, 0
            for i in range(0, len(order), args.batch_size):
                batch = [pick_version(train[j], epoch - 1, j) for j in order[i:i + args.batch_size]]
                n = sum(x != -100 for _, labels in batch for x in labels)
                for j in range(0, len(batch), micro):
                    loss, _ = token_loss(model, batch[j:j + micro], device, tok.pad_token_id)
                    (loss / n).backward()
                    s_loss += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                s_tok += n
                if (i // args.batch_size + 1) % 500 == 0:
                    print(f"  step {i // args.batch_size + 1}/{steps_per_epoch} loss {s_loss / s_tok:.3f} {time.perf_counter() - t0:.0f}s", flush=True)
            model.eval()
            v_loss, v_tok = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(val), micro):
                    loss, n = token_loss(model, val[i:i + micro], device, tok.pad_token_id)
                    v_loss += loss.item()
                    v_tok += n
            train_losses.append(s_loss / s_tok)
            val_losses.append(v_loss / v_tok)
            print(f"epoch {epoch}: train loss {train_losses[-1]:.4f}  val loss {val_losses[-1]:.4f}", flush=True)

        model.save_pretrained(out)
        run.metrics.update(
            train_loss=train_losses[-1], val_loss=val_losses[-1], val_losses=val_losses,
            steps=total, seconds=time.perf_counter() - t0,
            peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30,
        )


if __name__ == "__main__":
    main()
