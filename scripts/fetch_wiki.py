"""200 Wikipedia paragraphs per language: neutral control texts for the SAE analysis (CC BY-SA, not used for training)."""
import json

from datasets import load_dataset

from roastlm.config import REPO_ROOT

N = 200


def main():
    out = REPO_ROOT / "data" / "wiki"
    out.mkdir(parents=True, exist_ok=True)
    for lang in ("ru", "kk"):
        ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
        rows = []
        for art in ds.shuffle(seed=0, buffer_size=2000):
            par = next((p.strip() for p in art["text"].split("\n") if 250 <= len(p.strip()) <= 900), None)
            if par:  # one paragraph per article
                rows.append({"id": art["id"], "title": art["title"], "text": par})
            if len(rows) == N:
                break
        assert len(rows) == N
        (out / f"{lang}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        print(lang, len(rows), [r["title"] for r in rows[:6]], flush=True)


if __name__ == "__main__":
    main()
