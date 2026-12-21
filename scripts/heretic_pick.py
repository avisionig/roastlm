"""Pick a Heretic trial by the rule fixed before the run and print its index in Heretic's sorted Pareto list.

Rule: lowest KL among trials with at most 10 refusals out of 100; if there are none, the fewest refusals (then KL).
"""
import argparse
import json
import sys
from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

MAX_REFUSAL_RATE = 0.10


def scores(trial):
    return {s["name"]: s["score"]["value"] for s in trial.user_attrs["scores"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name="heretic", storage=JournalStorage(JournalFileBackend(args.checkpoint)))
    if not study.user_attrs["finished"]:
        sys.exit("the study is not finished")
    names = list(scores(study.best_trials[0]))
    ref, kl = (next(n for n in names if key in n.lower()) for key in ("refusal", "kl"))
    # same order as heretic/main.py: by the objectives in config order (refusals, KL)
    pareto = sorted(study.best_trials, key=lambda t: (scores(t)[ref], scores(t)[kl]))
    for i, t in enumerate(pareto):
        print(i, "trial", t.user_attrs["index"], scores(t), file=sys.stderr)
    good = [i for i, t in enumerate(pareto) if scores(t)[ref] <= MAX_REFUSAL_RATE]
    best = min(good, key=lambda i: scores(pareto[i])[kl]) if good else 0
    t = pareto[best]
    Path(args.out).write_text(json.dumps({
        "pareto_index": best, "trial": t.user_attrs["index"], "scores": t.user_attrs["scores"],
        "parameters": t.user_attrs["parameters"], "rule_satisfied": bool(good),
        "n_trials": len(study.trials)}, ensure_ascii=False, indent=2), "utf-8")
    print(best)


if __name__ == "__main__":
    main()
