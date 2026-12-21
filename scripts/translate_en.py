"""English version of the data: the teacher translates product names, reviews and neutral replies.

Same reviews, same splits, same labels. Jokes are not translated: they are written anew (scripts/apply_jokes_en.py).
Stdlib only, resumable. Output: data/en/raw/{train,val,test_seen,test_unseen}.jsonl
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from label import Teacher, read_env, with_retries
from roastlm.config import REPO_ROOT
from roastlm.runlog import log_run

PROMPT = """Translate a product review from Kazakhstan (Russian or Kazakh) into English.

Rules:
- casual, natural English, the way a real customer types: keep it as short, blunt, messy or emotional as the original;
- keep every fact, number, weight, date and complaint; add nothing, explain nothing, do not soften;
- if the original is unclear, translate it just as unclear;
- shorten the product name to what an English speaker would understand, keep the brand and the size;
- keep brand and shop names (Magnum, Kaspi, Rakhat); translate currency as tenge;
- "reply", if present, is a polite shop reply: translate it naturally.

Return one JSON object with the same keys as the input, values in English, nothing else."""


def read(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]


def translate(teacher, r):
    src = {"text": r["text"]}
    if r.get("product_name"):
        src["product_name"] = r["product_name"]
    if r.get("reply") and not r["is_complaint"]:
        src["reply"] = r["reply"]

    def once(i):
        raw = teacher.ask(PROMPT, json.dumps(src, ensure_ascii=False), 0.0 if i == 0 else 0.4, 900, i)
        try:
            d = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        except ValueError:
            raise ValueError(f"no JSON: {raw[:120]}")
        if set(d) != set(src) or not all(isinstance(v, str) and v.strip() for v in d.values()):
            raise ValueError(f"bad keys: {raw[:120]}")
        if any("а" <= c <= "я" or c in "әғқңөұүһі" for v in d.values() for c in v.lower()):
            raise ValueError(f"not translated: {raw[:120]}")
        return d

    d = with_retries(once)
    out = {"review_id": r["review_id"], "source": r["source"], "split": r["split"], "text_original": r["text"],
           "product_name": d.get("product_name"), "text": d["text"]}
    if "is_complaint" in r:  # train and val; test labels stay in data/labels
        out.update({k: r[k] for k in ("is_complaint", "category", "target")})
    if "reply" in d:
        out.update(reply=d["reply"], reply_author="teacher")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="~/cpt/token.env")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    teacher = Teacher(read_env(args.env))
    D = REPO_ROOT / "data"
    src = {"train": D / "dataset_full/train.jsonl", "val": D / "dataset_full/val.jsonl",
           "test_seen": D / "split/test_seen.jsonl", "test_unseen": D / "split/test_unseen.jsonl"}
    out = D / "en/raw"
    out.mkdir(parents=True, exist_ok=True)
    with log_run("translate", {**vars(args), "model": teacher.model}) as run:
        errors = []
        for split, path in src.items():
            rows, dst, lock = read(path), out / f"{split}.jsonl", threading.Lock()
            done = {r["review_id"] for r in read(dst)} if dst.exists() else set()

            def work(r):
                try:
                    t = translate(teacher, r)
                except Exception as e:
                    with lock:
                        errors.append(f"{r['review_id']}: {e}")
                    return
                with lock, open(dst, "a", encoding="utf-8") as f:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")

            with ThreadPoolExecutor(args.workers) as ex:
                list(ex.map(work, [r for r in rows if r["review_id"] not in done]))
            run.metrics[split] = len(rows)
            print(split, len(rows), "errors", len(errors), flush=True)
        run.metrics["errors"] = len(errors)
        if errors:
            raise RuntimeError(f"{len(errors)} failed, e.g. {errors[:3]}")
    print("TRANSLATE_DONE")


if __name__ == "__main__":
    main()
