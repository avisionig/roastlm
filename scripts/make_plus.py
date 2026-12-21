"""Extended train sets; val is copied unchanged.

data/dataset_plus = data/dataset + train_extra.jsonl (synthetic and KazSAnDRA complaints)
data/dataset_full = data/dataset_plus + train_new.jsonl (19 more Kaspi products collected after the split was frozen)
"""
import shutil

from roastlm.config import REPO_ROOT

D = REPO_ROOT / "data"
text = (D / "dataset/train.jsonl").read_text("utf-8")
for name, extra in (("dataset_plus", "train_extra"), ("dataset_full", "train_new")):
    text += (D / f"extra/{extra}.jsonl").read_text("utf-8")
    out = D / name
    out.mkdir(exist_ok=True)
    (out / "train.jsonl").write_text(text, "utf-8")
    shutil.copy(D / "dataset/val.jsonl", out / "val.jsonl")
    print(name, text.count("\n"))
