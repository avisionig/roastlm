"""English experiment: greedy generation on val or test, parsing and scoring. Test labels are the hand-checked ones."""
import argparse
import json
from pathlib import Path

from roastlm.config import REPO_ROOT
from roastlm.modeling import generate, load_model, load_tokenizer
from roastlm.runlog import log_run
from roastlm.student_en import FIELDS, build_messages, localize, parse_output, score

E = REPO_ROOT / "data" / "en"


def read(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]


def load_rows(split):
    if split == "val":
        return [localize(r) for r in read(E / "dataset/val.jsonl")]
    labels = {r["review_id"]: r for r in read(REPO_ROOT / "data/labels/test.jsonl")}
    return [localize({**r, **{k: labels[r["review_id"]][k] for k in FIELDS}})
            for part in ("test_seen", "test_unseen") for r in read(E / "split" / f"{part}.jsonl")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    rows = load_rows(args.split)
    with log_run("eval_en", vars(args)) as run:
        tok = load_tokenizer(args.model)
        raws = generate(load_model(args.model, None, args.adapter), tok, [build_messages(r) for r in rows], args.batch_size, 160)
        preds = [parse_output(t) for t in raws]
        out = REPO_ROOT / "runs/gen" / args.name / f"{args.split}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps({"review_id": r["review_id"], "split": r["split"], "raw": raw, "pred": p,
                                           "gold": {k: r[k] for k in FIELDS}}, ensure_ascii=False) + "\n"
                               for r, raw, p in zip(rows, raws, preds)), "utf-8")
        groups = {"all": list(zip(rows, preds))}
        if args.split == "test":
            groups.update({s: [x for x in groups["all"] if x[0]["split"] == s] for s in ("test_seen", "test_unseen")})
        for g, x in groups.items():
            m = run.metrics[g] = score([r for r, _ in x], [p for _, p in x])
            print(args.name, args.split, g, " ".join(f"{k}={m[k]:.3f}" for k in
                  ("json_valid", "f1_is_complaint", "f1_category", "f1_target", "mean_f1")), flush=True)


if __name__ == "__main__":
    main()
