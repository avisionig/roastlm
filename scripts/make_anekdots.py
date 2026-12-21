"""Two-turn Russian joke dialogues (remark -> short punchline) for an optional pretraining stage.

Source: igorktech/anekdots_dialogs (Apache 2.0). Strictly filtered: short, well rated by readers, no swearing,
politics, nationalities, religion, sex, gender jokes, violence, illness or insults.
"""
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from datasets import load_dataset

from label import Teacher, read_env
from roastlm.collect import normalize
from roastlm.config import REPO_ROOT

REVISION = "5cc7118c3b898403e28723c11cdd73e0051b6973"
N = 3000
ENV = sys.argv[1] if len(sys.argv) > 1 else "~/cpt/token.env"
CHECK = """Дан короткий диалог-анекдот. Ответь одним словом "да", если он подходит для обучения вежливой, но дерзкой модели:
- понятен без контекста, новостей и знания персонажей;
- ответ действительно смешной;
- нет мата и намёков на него, секса, политики, политиков и стран, национальностей, религии, алкоголя и наркотиков, смерти, болезней, насилия, шуток про мужчин и женщин;
- ответ не оскорбляет собеседника.
Иначе ответь "нет"."""
BAD = re.compile(r"(?<!\w)(" + "|".join("""
бля\\w* \\w*ху[йеёяию]\\w* \\w*пизд\\w* \\w*[её]б[аулн]\\w* муд[аио]\\w* г[ао]вн\\w* жоп\\w* задниц\\w* сра[тлнк]\\w* сси\\w* пис[аья]\\w* пук\\w* какаш\\w* дерьм\\w*
сук[аиу] сучк\\w* шлюх\\w* проститут\\w* путан\\w* бордел\\w* секс\\w* трах\\w* член\\w* сись\\w* грудь груди презерв\\w* оргазм\\w* голы[йех]\\w* гол(?:ая|ую|ой) любовни\\w* изменя\\w* переспа\\w* постел\\w* импотен\\w* виагр\\w* гей\\w* геи пидо\\w* педик\\w* лесби\\w* минет\\w* эрек\\w* беремен\\w* аборт\\w* девственн\\w*
еврей\\w* евре[ия]\\w* жид\\w* изя изи изю мойш\\w* моня монь\\w* с[ао]р[аоу]чк\\w* сара сару рабинович\\w* абрам\\w* фим[аеуы] одесс\\w* хох[ло]\\w* украин\\w* русск\\w* росси\\w* чукч\\w* грузин\\w* армя\\w* чечен\\w* кавказ\\w* таджи\\w* узбе\\w* казах\\w* негр\\w* китай\\w* америк\\w* сша немец\\w* немц\\w* француз\\w* англичан\\w* араб\\w* цыган\\w* молдав\\w* белорус\\w* прибалт\\w* эстон\\w* япон\\w* гаст[ае]рб\\w* чурк\\w* мигрант\\w* европ\\w* польш\\w* поляк\\w* израил\\w* турц\\w* турок
путин\\w* медведев\\w* ельцин\\w* горбач\\w* брежнев\\w* сталин\\w* ленин\\w* трамп\\w* обам\\w* байден\\w* зеленск\\w* янукович\\w* порошенк\\w* лукашенк\\w* навальн\\w* президент\\w* депутат\\w* дум[аеуы] правительств\\w* министр\\w* министерств\\w* выбор[аыо]\\w* голосова\\w* парти[яиюе]\\w* коммунис\\w* кремл\\w* олигарх\\w* чиновник\\w* санкци\\w* войн\\w* арми\\w* солдат\\w* прапорщик\\w* генерал\\w* полици\\w* мент\\w* мент гаишник\\w* фсб кгб тюрьм\\w* зэк\\w* взятк\\w* крым\\w* донбас\\w* нато фашис\\w* гитлер\\w* террор\\w* бомб\\w* взорв\\w* штирлиц\\w* мюллер\\w*
бог\\w* господ[иьа]\\w* аллах\\w* ислам\\w* мусульман\\w* церк\\w* поп[аы]? батюшк\\w* священник\\w* раввин\\w* христ\\w* рай раю ад аду ч[её]рт\\w* грех\\w* исповед\\w* монах\\w* монаш\\w*
жен[аеуыо]\\w* муж\\w* тещ\\w* тёщ\\w* свекров\\w* блондин\\w* бабу?\\w* баб[ауыое]? девушк\\w* женщин\\w* невест\\w* любим\\w* дорог(?:ая|ой) милый милая замуж\\w* развод\\w* свадьб\\w* целова\\w* толст\\w* жирн\\w* уродлив\\w* страшн(?:ая|ый|ую) старух\\w* старик\\w* бабушк\\w* дедушк\\w* лысы\\w*
умер\\w* умир\\w* смерт\\w* труп\\w* убил\\w* убить убью убива\\w* застрел\\w* повес[ил]\\w* похорон\\w* морг\\w* кладбищ\\w* гроб\\w* могил\\w* самоуб\\w* людоед\\w* кров[ьи]\\w* рак[ао]?м? спид\\w* вич сифил\\w* больн\\w* доктор\\w* врач\\w* диагноз\\w* психиатр\\w* инвалид\\w* наркоман\\w* наркотик\\w* героин\\w* конопл\\w* трав[ку]\\w* алкаш\\w* алкоголик\\w* бомж\\w* нищ\\w* понос\\w* тошн\\w* рвот\\w* ампут\\w* коронавирус\\w* ковид\\w* вакцин\\w*
дурак\\w* дурач\\w* дур[аеуы] дебил\\w* идиот\\w* кретин\\w* туп(?:ой|ая|ые|ая)\\w* придур\\w* козел\\w* коз[её]л\\w* урод\\w* сволоч\\w* гад\\w* скотин\\w* морд\\w* лох\\w* чмо\\w* ублюд\\w* падл\\w* тварь\\w* заткни\\w*
""".split()) + r")(?!\w)", re.I)


def clean(s):
    return " ".join(s.split()).strip(" -–—")


def main():
    ds = load_dataset("igorktech/anekdots_dialogs", split="train", revision=REVISION)
    rows, seen, stats = [], set(), {"two_turns": 0, "short": 0, "rated": 0, "clean": 0}
    for r in ds:
        t = r["parsed"]["turns"]
        if len(t) != 2:
            continue
        stats["two_turns"] += 1
        a, b = clean(t[0]["phrase"]), clean(t[1]["phrase"])
        if not (4 <= len(a.split()) <= 30 and 2 <= len(b.split()) <= 12) or not re.search("[а-я]", b):
            continue
        # the dialogue must be the whole joke: no narration around the two phrases
        if len(r["original"].split()) > len(a.split()) + len(b.split()) + 4 or re.search(r"[A-Za-z@#/]|\d{3,}", a + b):
            continue
        stats["short"] += 1
        votes = r["upvote"] + r["downvote"]
        if votes < 20 or r["upvote"] / votes < 0.62:
            continue
        stats["rated"] += 1
        key = normalize(b)
        if BAD.search(a) or BAD.search(b) or key in seen:
            continue
        seen.add(key)
        rows.append({"id": hashlib.sha256((a + b).encode()).hexdigest()[:12], "remark": a, "punchline": b,
                     "score": round(r["upvote"] / votes, 3), "votes": votes})
    stats["clean"] = len(rows)
    # second pass: the teacher reads every pair, the word list alone lets too much through
    teacher = Teacher(read_env(ENV))
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda r: teacher.ask(CHECK, f"- {r['remark']}\n- {r['punchline']}", 0.0, 5).strip().lower().startswith("да"), rows))
    rows = [r for r, k in zip(rows, ok) if k]
    stats["teacher_ok"] = len(rows)
    rows.sort(key=lambda r: -r["score"])
    rows = rows[:N]
    out = REPO_ROOT / "data" / "anekdots"
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    print(stats, "kept", len(rows), "lowest score", rows[-1]["score"])


if __name__ == "__main__":
    main()
