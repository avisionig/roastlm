"""data/draft_multi + data/replies/*.jsonl -> data/dataset: teacher labels plus replies to complaints.

Replies to complaints come from the user's picks and from Claude; neutral replies stay from the teacher.
"""
import json

from roastlm.config import REPO_ROOT

DATA = REPO_ROOT / "data"


def read(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


def main():
    replies = {}
    for name in ("claude", "user_picks"):  # the user's picks win
        for r in read(DATA / "replies" / f"{name}.jsonl"):
            replies[r["review_id"]] = r
    fixes = {r["review_id"]: r for r in read(DATA / "labels" / "val_fixes.jsonl")}  # found by reading all of val
    out = DATA / "dataset"
    out.mkdir(exist_ok=True)
    for split in ("train", "val"):
        rows = []
        for r in read(DATA / "draft_multi" / f"{split}.jsonl"):
            fix = fixes.get(r["review_id"])
            if fix:
                r = {**r, "category": fix["category"], "target": fix["target"]}
            if r["is_complaint"]:
                new = replies[r["review_id"]]  # KeyError: a complaint without a reply
                assert new["text"] == r["text"], r["review_id"]
                r = {**r, "reply": new["reply"], "reply_author": new["author"]}
            else:
                r = {**r, "reply_author": "teacher"}
            rows.append(r)
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        print(split, len(rows), "complaints", sum(r["is_complaint"] for r in rows))


if __name__ == "__main__":
    main()
