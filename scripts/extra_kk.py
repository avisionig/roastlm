"""Real Kazakh complaints from KazSAnDRA (ISSAI, CC BY 4.0, arXiv:2403.19335). TRAIN ONLY, never val/test.

Ids were picked by hand from 1-3 star reviews of the "market" domain: food first, then delivery,
service, price and quality complaints that make sense without knowing the product.
"""
import csv
import json

from huggingface_hub import hf_hub_download

from roastlm.collect import mask_pii, normalize, review_id
from roastlm.config import REPO_ROOT

REPO, REVISION = "issai/kazsandra", "a39e47875861b4f3bdf697b5fb768a1fdd95869a"
IDS = """
kas017025kas fli000349fli fli001660fli kas015612kas kas003595kas kas016783kas fli000379fli fli001587fli fli000430fli kas016900kas kas016892kas kas016758kas kas016735kas
kas013340kas kas006272kas kas011215kas kas006939kas kas018108kas kas014406kas kas024117kas fli001642fli kas001872kas kas026356kas kas009510kas kas007896kas kas013034kas kas010216kas
kas006782kas kas020420kas kas001921kas kas028253kas kas010335kas kas003607kas fli001065fli
kas019380kas kas024030kas kas010761kas kas005554kas fli000330fli kas008572kas kas005359kas kas023935kas kas026888kas
kas025317kas kas003223kas kas025048kas kas025710kas kas002009kas kas002441kas kas023782kas kas023765kas kas026718kas kas026739kas kas014106kas kas005704kas kas023787kas
""".split()


def main():
    path = hf_hub_download(REPO, "full/full.csv", repo_type="dataset", revision=REVISION)
    found = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["domain"] == "market" and r["custom_id"] in IDS:
                assert r["custom_id"] not in found, r["custom_id"]
                found[r["custom_id"]] = r
    assert len(set(IDS)) == len(IDS) and set(found) == set(IDS), set(IDS) - set(found)
    rows, seen = [], set()
    for cid in IDS:
        r = found[cid]
        text = mask_pii(r["text"].replace("\\n", "\n").strip())
        rating = int(r["label"][0])
        assert rating <= 3 and normalize(text) not in seen, cid
        seen.add(normalize(text))
        rows.append({"review_id": review_id("kazsandra", text), "source": "kazsandra",
                     "source_id": cid, "split": "train", "rating": rating, "text": text})
    out = REPO_ROOT / "data" / "extra_train_kk.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
