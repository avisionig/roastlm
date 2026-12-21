"""Build data/split/{train,val,test_seen,test_unseen,unused}.jsonl once. Refuses to overwrite a frozen split."""
import json
import sys

from roastlm.config import REPO_ROOT
from roastlm.split import make_split, similar

DATA = REPO_ROOT / "data"


def read(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


def main():
    out = DATA / "split"
    if out.exists():
        sys.exit(f"{out} exists: the split is frozen")
    rows, unused = make_split([{**r, "source": "kaspi"} for r in read(DATA / "pasted.jsonl")])
    held_out = [r for r in rows if r["split"] != "train"]
    for r in read(DATA / "extra_train_kk.jsonl"):
        assert r["split"] == "train"
        if any(similar(r["text"], h["text"]) for h in held_out):
            unused.append({**r, "reason": "near-duplicate of val/test"})
        else:
            rows.append(r)
    out.mkdir()
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test_seen", "test_unseen")}
    for name, part in {**parts, "unused": unused}.items():
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), "utf-8")
        print(name, len(part))


if __name__ == "__main__":
    main()
