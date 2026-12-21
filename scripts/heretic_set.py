"""Write settings into a Heretic study. On "continue" Heretic takes them from the study and ignores the command line.

Usage: heretic_set.py CHECKPOINT finished=false n_trials=200   (values are JSON)
"""
import json
import sys

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

study = optuna.load_study(study_name="heretic", storage=JournalStorage(JournalFileBackend(sys.argv[1])))
values = dict(a.split("=", 1) for a in sys.argv[2:])
values = {k: json.loads(v) for k, v in values.items()}
if "finished" in values:
    study.set_user_attr("finished", values.pop("finished"))
settings = json.loads(study.user_attrs["settings"])
unknown = set(values) - set(settings)
assert not unknown, f"unknown settings {unknown}"
study.set_user_attr("settings", json.dumps({**settings, **values}))
print("set", values, "trials", len(study.trials))
