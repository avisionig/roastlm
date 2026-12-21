"""Experiment asked for by the user: ALL joke dialogues of igorktech/anekdots_dialogs, no content or rating filter.

Contains swearing, sex, nationalities, politics. The last turn is the answer, everything before it is the remark.
Only dropped: single-turn texts, empty answers and dialogues over MAX_TOKENS (GPU memory).
"""
import json
import random

from datasets import load_dataset

from make_anekdots import REVISION
from roastlm import joke_task
from roastlm.config import MODEL_ID, MODEL_REVISION, REPO_ROOT
from roastlm.modeling import load_tokenizer

MAX_TOKENS, N_VAL = 256, 500


def say(turn):
    name, phrase = " ".join((turn["speaker_name"] or "").split()), " ".join((turn["phrase"] or "").split())
    return f"{name}: {phrase}" if name else phrase


def main():
    tok = load_tokenizer(MODEL_ID, MODEL_REVISION)
    rows, dropped = [], {"single_or_empty": 0, "too_long": 0}
    for r in load_dataset("igorktech/anekdots_dialogs", split="train", revision=REVISION):
        t = r["parsed"]["turns"]
        row = {"id": r["hash"], "remark": "\n".join(say(x) for x in t[:-1]).strip(),
               "punchline": " ".join((t[-1]["phrase"] or "").split()) if t else ""}
        if not row["remark"] or not row["punchline"]:
            dropped["single_or_empty"] += 1
        else:
            rows.append(row)
    lens = tok([joke_task.INSTRUCTION + r["remark"] + r["punchline"] for r in rows])["input_ids"]
    keep = [r for r, ids in zip(rows, lens) if len(ids) <= MAX_TOKENS - 20]  # 20: chat template
    dropped["too_long"] = len(rows) - len(keep)
    random.Random(0).shuffle(keep)
    out = REPO_ROOT / "data/anekdots_all"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("val", keep[:N_VAL]), ("train", keep[N_VAL:])):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), "utf-8")
    print("train", len(keep) - N_VAL, "val", N_VAL, "dropped", dropped)


if __name__ == "__main__":
    main()
