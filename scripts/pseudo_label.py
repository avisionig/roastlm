"""Labels for reviews that have none: greedy answers of a trained student. Only the label fields are used later."""
import argparse
import json
from pathlib import Path

from roastlm.modeling import generate, load_model, load_tokenizer
from roastlm.runlog import log_run
from roastlm.student import build_messages, parse_output


def read(path):
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--rows", required=True, help="jsonl with review_id, product_name, text")
    ap.add_argument("--ids-from", help="label only the reviews listed in this jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    with log_run("pseudo_label", vars(args)) as run:
        rows = read(args.rows)
        if args.ids_from:
            ids = {r["review_id"] for r in read(args.ids_from)}
            rows = [r for r in rows if r["review_id"] in ids]
        tok = load_tokenizer(args.model)
        model = load_model(args.model, adapter=args.adapter)
        preds = [parse_output(t) for t in generate(model, tok, [build_messages(r) for r in rows], args.batch_size)]
        Path(args.out).write_text("".join(json.dumps({"review_id": r["review_id"], "pred": p}, ensure_ascii=False) + "\n"
                                          for r, p in zip(rows, preds)), "utf-8")
        run.metrics.update(n=len(rows), valid=sum(p is not None for p in preds),
                           complaints=sum(bool(p and p["is_complaint"]) for p in preds))
        print(run.metrics)


if __name__ == "__main__":
    main()
