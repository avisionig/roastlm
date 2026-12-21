"""Option C metrics (exact match per field, unsupported-claim rate, paired bootstrap) from saved test predictions.

Usage: python scripts/option_c_metrics.py      (writes runs/option_c_metrics.json)
"""
import json
from statistics import mean, stdev

from roastlm.config import REPO_ROOT
from roastlm.option_c import align, metrics, paired_bootstrap, row_scores

L0 = [f"L0plus_r16_s{i}" for i in range(3)]
HL = [f"HLplus_r16_s{i}" for i in range(3)]
MODELS = ["B0", "B5", "H0", *L0, *HL]


def read(name):
    with open(REPO_ROOT / "runs/gen" / name / "test.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    recs = dict(zip(MODELS, align(*[read(m) for m in MODELS])))
    res = {m: metrics(recs[m]) for m in MODELS}
    scores = {m: row_scores(recs[m]) for m in MODELS}

    def avg(names):
        return [mean(col) for col in zip(*[scores[n] for n in names])]

    cols = ["n", "valid_json", "em_is_complaint", "em_category", "em_target", "em_language", "mean_em",
            "unsupported_claim_rate"]
    print("| model | " + " | ".join(cols) + " | mean_em ru | mean_em kk |")
    print("|" + "---|" * (len(cols) + 3))
    for m in MODELS:
        r = res[m]
        cells = [str(r["n"])] + [f"{r[c]:.3f}" for c in cols[1:]]
        cells += [f"{r['by_language'][l]['mean_em']:.3f}" for l in ("ru", "kk")]
        print(f"| {m} | " + " | ".join(cells) + " |")

    seeds = {}
    print("\n| group | mean mean_em | sd (ddof=1) |\n|---|---|---|")
    for g, names in (("L0plus", L0), ("HLplus", HL)):
        v = [res[n]["mean_em"] for n in names]
        seeds[g] = {"mean": mean(v), "sd": stdev(v), "values": v}
        print(f"| {g} | {seeds[g]['mean']:.4f} | {seeds[g]['sd']:.4f} |")

    comps = {f"{n} vs B5": (scores[n], scores["B5"]) for n in L0}
    comps["L0plus seed-avg vs B5"] = (avg(L0), scores["B5"])
    comps["HLplus seed-avg vs L0plus seed-avg"] = (avg(HL), avg(L0))
    comps["B5 vs B0"] = (scores["B5"], scores["B0"])
    boots = {k: paired_bootstrap(a, b) for k, (a, b) in comps.items()}
    print("\n| comparison (mean_em diff) | diff | 95% CI lo | 95% CI hi |\n|---|---|---|---|")
    for k, b in boots.items():
        print(f"| {k} | {b['diff']:+.4f} | {b['lo']:+.4f} | {b['hi']:+.4f} |")

    out = REPO_ROOT / "runs/option_c_metrics.json"
    out.write_text(json.dumps({"models": res, "seed_summary": seeds, "paired_bootstrap": boots},
                              ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
