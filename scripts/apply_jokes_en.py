"""data/en/raw + data/en/jokes.jsonl -> data/en/dataset/{train,val}.jsonl and data/en/split/test_*.jsonl.

Jokes are written by Claude directly in English (not translated); neutral replies are translated teacher replies.
"""
import json

from roastlm.config import REPO_ROOT

E = REPO_ROOT / "data" / "en"


def read(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def main():
    jokes = {r["review_id"]: r["reply"] for r in read(E / "jokes.jsonl")}
    fixes = {r["review_id"]: r["text"] for r in read(E / "translation_fixes.jsonl")}
    for split in ("train", "val", "test_seen", "test_unseen"):
        rows = [{**r, "text": fixes.get(r["review_id"], r["text"])} for r in read(E / "raw" / f"{split}.jsonl")]
        if split in ("train", "val"):
            for r in rows:
                if r["is_complaint"]:
                    r.update(reply=jokes[r["review_id"]], reply_author="claude")
                assert r["reply"], r["review_id"]
            write(E / "dataset" / f"{split}.jsonl", rows)
        else:
            write(E / "split" / f"{split}.jsonl", rows)
        print(split, len(rows))


if __name__ == "__main__":
    main()
