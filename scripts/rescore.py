"""Re-parse and re-score saved val generations (no model run), so all conditions use the same current parser."""
import json

from roastlm.config import REPO_ROOT
from roastlm.runlog import log_run
from roastlm.student import parse_output, score

COLS = ("json_valid", "f1_is_complaint", "f1_language", "f1_category", "f1_target", "mean_f1")


def main():
    with log_run("rescore", {"split": "val"}) as run:
        print(f"{'name':<12}" + "".join(f"{c[-12:]:>14}" for c in COLS))
        for path in sorted((REPO_ROOT / "runs/gen").glob("*/val.jsonl")):
            rows = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
            for r in rows:
                r["pred"] = parse_output(r["raw"])
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
            m = score([r["gold"] for r in rows], [r["pred"] for r in rows])
            run.metrics[path.parent.name] = m
            print(f"{path.parent.name:<12}" + "".join(f"{m[c]:>14.3f}" for c in COLS))


if __name__ == "__main__":
    main()
