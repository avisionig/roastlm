"""TRAIN-ONLY extra candidates from the teacher: synthetic reviews for rare cells, and a filter for Kazakh complaints.

Stdlib only (runs on the server). Output goes to data/extra/ and is read by hand before anything enters train.
"""
import argparse
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from label import PROMPTS, Teacher, parse_label, read_env, with_retries
from roastlm.config import REPO_ROOT
from roastlm.inputs import format_input
from roastlm.runlog import log_run

OUT = REPO_ROOT / "data/extra"
# (category, target, language, how many to generate, situation)
CELLS = [
    (["доставка"], ["курьер"], "ru", 24, "опоздание, курьер не поднялся или нагрубил, оставил не там, помял или разбил в пути"),
    (["доставка"], ["курьер"], "kk", 12, "опоздание, курьер, помятый или разбитый в пути товар"),
    (["цена"], ["продавец"], "ru", 24, "дорого, цена выросла, в другом магазине дешевле, скидка не сработала, не стоит своих денег"),
    (["цена"], ["продавец"], "kk", 12, "қымбат, бағасы өскен, басқа жерде арзан"),
    (["обслуживание"], ["продавец"], "ru", 18, "не тот товар, недовес, не положили, не вернули деньги, не отвечают, описание не совпадает"),
    (["обслуживание"], ["продавец"], "kk", 12, "басқа тауар келген, салмағы кем, салмай қойған, ақшасын қайтармаған"),
    (["доставка", "качество"], ["курьер", "товар"], "ru", 14, "две отдельные претензии: к доставке и к самому продукту"),
    (["цена", "качество"], ["продавец", "товар"], "ru", 10, "две отдельные претензии: дорого и продукт плохой"),
    (["доставка", "обслуживание"], ["курьер", "продавец"], "ru", 10, "две отдельные претензии: к доставке и к сборке заказа"),
]
WRITE = """Придумай отзыв покупателя на продукт питания с маркетплейса. Пиши {lang}, как обычный человек с телефона.

Товар: {product}
О чём жалоба: {situation}. Выбери одну конкретную ситуацию.
Длина: {length}. Тон: {tone}.

Не перечисляй всё подряд, не пиши вывод и рекомендацию, не используй рекламный язык, эмодзи и кавычки. Не упоминай других претензий. Не называй имён.
Вот настоящие отзывы на другие товары, пиши так же просто:
{examples}

Верни только текст отзыва."""
LENGTHS = ["3-6 слов", "одно короткое предложение", "одно предложение", "два-три предложения"]
TONES = ["спокойный", "раздражённый", "усталый, без восклицаний", "ироничный", "сухой, по факту"]
KAZ = """Дан отзыв покупателя на неизвестный товар на казахском языке. Ответь одним словом "да", если выполнено всё:
- это жалоба или претензия;
- её можно понять, не зная, что это за товар;
- в ней нет названий деталей, моделей, размеров одежды, подгузников, лекарств;
- текст связный.
Иначе ответь "нет"."""


def read(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def synthetic(teacher):
    train = [r for r in read(REPO_ROOT / "data/dataset/train.jsonl") if r["source"] == "kaspi"]
    products = sorted({r["product_name"] for r in train if "Корм" not in r["product_name"]})
    jobs = [(c, i) for c in CELLS for i in range(c[3])]

    def one(job):
        (cat, target, lang, _, situation), i = job
        key = f"{cat}{lang}{i}"
        rng = random.Random(key)
        pool = [r["text"] for r in train if r["language"] == lang and r["is_complaint"]]
        prompt = WRITE.format(
            lang="по-русски" if lang == "ru" else "на казахском языке", product=rng.choice(products), situation=situation,
            length=rng.choice(LENGTHS), tone=rng.choice(TONES), examples="\n".join("- " + " ".join(t.split()) for t in rng.sample(pool, 4)))
        product = re.search(r"^Товар: (.*)$", prompt, re.M)[1]
        text = " ".join(teacher.ask("Ты пишешь реалистичные отзывы.", prompt, 1.0, 200, rng.randrange(2**31)).split()).strip("\"«» ")
        row = {"review_id": hashlib.sha256(("synthetic\n" + text).encode()).hexdigest()[:12], "source": "synthetic",
               "split": "train", "product_name": product, "text": text}
        # an independent labelling pass must agree with the intended cell
        lab = with_retries(lambda n: parse_label(teacher.ask(PROMPTS["label"], format_input(row), 0.0 if n == 0 else 0.3, 120, n)))
        ok = lab["is_complaint"] and lab["category"] == sorted(cat, key=["доставка", "качество", "цена", "обслуживание"].index) and lab["language"] == lang
        return {**row, **lab, "agrees": ok}

    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(one, jobs))
    write(OUT / "synthetic.jsonl", rows)
    return {"generated": len(rows), "agree": sum(r["agrees"] for r in rows)}


def kazakh(teacher):
    def one(r):
        ans = teacher.ask(KAZ, f"Отзыв: {r['text']}", 0.0, 5)
        if not ans.strip().lower().startswith("да"):
            return None
        lab = with_retries(lambda n: parse_label(teacher.ask(PROMPTS["label"], format_input(r), 0.0 if n == 0 else 0.3, 120, n)))
        return {**r, **lab} if lab["is_complaint"] and lab["language"] == "kk" else None

    with ThreadPoolExecutor(6) as ex:
        cand = read(OUT / "kaz_candidates.jsonl")
        rows = [r for r in ex.map(one, cand) if r]
    write(OUT / "kaz_filtered.jsonl", rows)
    return {"candidates": len(cand), "kept": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="~/cpt/token.env")
    args = ap.parse_args()
    teacher = Teacher(read_env(args.env))
    with log_run("extra_candidates", {**vars(args), "model": teacher.model}) as run:
        run.metrics["synthetic"] = synthetic(teacher)
        run.metrics["kazakh"] = kazakh(teacher)
        print(run.metrics)
    print("EXTRA_DONE")


if __name__ == "__main__":
    main()
