"""Greedy generation on val or test, parsing and scoring."""
import argparse
import json
from pathlib import Path

from roastlm.config import REPO_ROOT
from roastlm.modeling import generate, load_model, load_tokenizer
from roastlm.runlog import log_run
from roastlm.student import FIELDS, build_messages, parse_output, pick_shots, score

COLS = ["n", "json_valid", "f1_is_complaint", "f1_language", "f1_category", "f1_target", "mean_f1"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_test_rows():
    """Test rows merged with gold labels. Returns (rows to score, number skipped)."""
    labels = {r["review_id"]: r for r in read_jsonl(REPO_ROOT / "data/labels/test.jsonl")}
    rows, skipped = [], 0
    for name in ("test_seen", "test_unseen"):
        for r in read_jsonl(REPO_ROOT / f"data/split/{name}.jsonl"):
            lab = labels.get(r["review_id"])
            if lab is None:
                raise SystemExit(f"no test label for {r['review_id']}")
            if lab["status"] == "skipped":
                skipped += 1
                continue
            rows.append({**r, **{k: lab[k] for k in FIELDS}, "split": name})
    return rows, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--shots", type=int, choices=[0, 5], required=True)
    ap.add_argument("--split", choices=["val", "test", "test_new"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()

    skipped = 0
    if args.split == "test":
        if not args.final:
            raise SystemExit("test split requires --final")
        rows, skipped = load_test_rows()
    elif args.split == "test_new":  # extra part from the new product categories: draft labels until a person checks them
        labels = {r["review_id"]: r for r in read_jsonl(REPO_ROOT / "data/labels/test_new.jsonl") if r["status"] == "ok"}
        rows = [{**r, **{k: labels[r["review_id"]][k] for k in FIELDS}}
                for r in read_jsonl(REPO_ROOT / "data/split/test_new.jsonl") if r["review_id"] in labels]
    else:
        rows = read_jsonl(REPO_ROOT / "data/dataset/val.jsonl")
    shots = pick_shots(read_jsonl(REPO_ROOT / "data/dataset/train.jsonl")) if args.shots else ()

    with log_run("eval", vars(args)) as run:
        tok = load_tokenizer(args.model, args.revision)
        model = load_model(args.model, args.revision, args.adapter, four_bit=args.four_bit)
        raws = generate(model, tok, [build_messages(r, shots) for r in rows], args.batch_size, 160)
        preds = [parse_output(t) for t in raws]

        out = REPO_ROOT / "runs" / "gen" / args.name / f"{args.split}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r, raw, p in zip(rows, raws, preds):
                rec = {"review_id": r["review_id"], "split": r["split"], "raw": raw, "pred": p,
                       "gold": {k: r[k] for k in FIELDS}}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        groups = {args.split: (rows, preds)} if args.split != "test" else {
            "test_seen": ([r for r in rows if r["split"] == "test_seen"],
                          [p for r, p in zip(rows, preds) if r["split"] == "test_seen"]),
            "test_unseen": ([r for r in rows if r["split"] == "test_unseen"],
                            [p for r, p in zip(rows, preds) if r["split"] == "test_unseen"]),
            "test_all": (rows, preds),
        }
        run.metrics.update({g: score(*gp) for g, gp in groups.items()})
        if args.split == "test":
            run.metrics["n_skipped"] = skipped

    print(f"{'group':<12}" + "".join(f"{c:>16}" for c in COLS))
    for g, m in run.metrics.items():
        if isinstance(m, dict):
            print(f"{g:<12}" + "".join(f"{m[c]:>16.3f}" if isinstance(m[c], float) else f"{m[c]:>16}" for c in COLS))
    if skipped:
        print(f"skipped: {skipped}")


if __name__ == "__main__":
    main()
