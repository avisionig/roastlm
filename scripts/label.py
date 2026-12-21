"""Draft labels and neutral replies from the teacher (Gemma 4 31B via an OpenAI-compatible gateway).

Stdlib only, so it runs on the server as is. Resumable: finished review_ids are skipped.
The test parts get label hints only; their final labels are made by hand.
Replies to complaints are not written here: see scripts/apply_replies.py.
"""
import argparse
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from roastlm.config import REPO_ROOT
from roastlm.inputs import format_input
from roastlm.runlog import log_run
from roastlm.schema import clean_labels, drop_extra_other

LANGUAGES = {"ru": "русский", "kk": "казахский"}
WITH_REPLY = {"train", "val"}
PROMPTS = {n: (REPO_ROOT / "prompts" / f"{n}.txt").read_text("utf-8") for n in ("label", "neutral")}


def read_env(path):
    env = {}
    for line in Path(path).expanduser().read_text("utf-8").splitlines():
        m = re.match(r"\s*(?:export\s+)?(\w+)\s*=\s*(.*?)\s*$", line)
        if m:
            env[m[1]] = m[2].strip("\"'")
    return env


class Teacher:
    def __init__(self, env):
        self.url = re.sub(r"/chat/completions$", "", env["LLM_URL"].rstrip("/")) + "/chat/completions"
        self.key, self.model = env["LLM_API_KEY"], env["LLM_GEMMA_NAME"]

    def ask(self, system, user, temperature, max_tokens, seed=0):
        body = json.dumps({"model": self.model, "temperature": temperature, "max_tokens": max_tokens, "seed": seed,
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        for attempt in range(6):
            req = urllib.request.Request(self.url, body.encode(), {
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    return json.load(r)["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code not in (408, 429) and e.code < 500:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(min(60, 3 * 2 ** attempt))
        raise RuntimeError("gateway unavailable after 6 attempts")


def parse_label(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    d = json.loads(m.group()) if m else {}
    labels = clean_labels(drop_extra_other(d))
    if labels is None:
        raise ValueError(f"bad label: {raw[:200]}")
    return labels


def clean_reply(raw):
    text = re.sub(r"^(Ответ|Жауап):\s*", "", " ".join(raw.split())).strip("\"«»“” ")
    if not text or len(text.split()) > 16:
        raise ValueError(f"bad reply: {raw[:200]}")
    return text


def with_retries(make, tries=4):
    for i in range(tries):
        try:
            return make(i)
        except ValueError as e:
            err = e
    raise err


def process(teacher, r):
    user = format_input(r)
    label = with_retries(lambda i: parse_label(teacher.ask(PROMPTS["label"], user, 0.0 if i == 0 else 0.3, 120, i)))
    out = {**r, **label}
    if r["split"] in WITH_REPLY and not label["is_complaint"]:
        system = PROMPTS["neutral"].replace("{language_name}", LANGUAGES[label["language"]])
        seed = int(r["review_id"], 16) % 2**31
        out["reply"] = with_retries(lambda i: clean_reply(teacher.ask(system, user, 0.7, 80, seed + i)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="~/cpt/token.env")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test_seen", "test_unseen"])
    ap.add_argument("--out", default="data/draft_multi")
    ap.add_argument("--limit", type=int, help="first N reviews of each split in hash order (pilot)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    teacher = Teacher(read_env(args.env))
    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "model": teacher.model,
           "prompts": {n: hashlib.sha256(p.encode()).hexdigest()[:12] for n, p in PROMPTS.items()}}
    with log_run("label", cfg) as run:
        errors = []
        for split in args.splits:
            rows = [json.loads(x) for x in (REPO_ROOT / "data/split" / f"{split}.jsonl").read_text("utf-8").splitlines()]
            rows.sort(key=lambda r: hashlib.sha256(r["review_id"].encode()).hexdigest())
            rows = rows[:args.limit]
            path = out_dir / f"{split}.jsonl"
            done = {json.loads(x)["review_id"] for x in path.read_text("utf-8").splitlines()} if path.exists() else set()
            todo = [r for r in rows if r["review_id"] not in done]
            lock = threading.Lock()

            def work(r):
                try:
                    res = process(teacher, r)
                except Exception as e:  # keep going, the run fails at the end if anything is missing
                    with lock:
                        errors.append(f"{r['review_id']}: {type(e).__name__}: {e}")
                    return
                with lock, open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")

            with ThreadPoolExecutor(args.workers) as ex:
                list(ex.map(work, todo))
            run.metrics[split] = {"total": len(rows), "new": len(todo)}
            print(split, len(rows), "errors so far:", len(errors), flush=True)
        run.metrics["errors"] = len(errors)
        if errors:
            raise RuntimeError(f"{len(errors)} reviews failed, e.g. {errors[:3]}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
