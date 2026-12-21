import csv
import json
import shlex
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from roastlm.config import EXPERIMENTS_CSV, REPO_ROOT

COLUMNS = [
    "run_id", "started_at", "stage", "status", "duration_s",
    "git_sha", "command", "config", "metrics", "error",
]


@dataclass
class Run:
    metrics: dict = field(default_factory=dict)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def git_sha() -> str:
    try:
        sha = _git("rev-parse", "--short", "HEAD")
    except (subprocess.CalledProcessError, OSError):
        return "none"  # no commit yet, or git unavailable
    try:
        # the log itself changes on every run, so it does not count
        dirty = bool(_git("status", "--porcelain", "--", ":!runs/experiments.csv"))
    except (subprocess.CalledProcessError, OSError):
        dirty = False
    return sha + ("-dirty" if dirty else "")


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


@contextmanager
def log_run(stage: str, config: dict, csv_path=EXPERIMENTS_CSV):
    run = Run()
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    error = ""
    status = "ok"
    try:
        yield run
    except BaseException as e:  # incl. KeyboardInterrupt: log, then re-raise
        status = "failed"
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        row = {
            "run_id": uuid.uuid4().hex[:12],
            "started_at": started.isoformat(timespec="seconds"),
            "stage": stage,
            "status": status,
            "duration_s": f"{time.perf_counter() - t0:.2f}",
            "git_sha": git_sha(),
            "command": shlex.join(sys.argv),
            "config": _json(config),
            "metrics": _json(run.metrics),
            "error": error,
        }
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if write_header:
                w.writeheader()
            w.writerow(row)
