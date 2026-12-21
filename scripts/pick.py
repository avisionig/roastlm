"""Mark the funny ones: the jokes the model is trained on and its own samples, TRAIN reviews only.

Everything starts at 0 (not funny); a click or a digit key cycles 0 -> 1 (smiled) -> 2 (really funny) -> 0.
Server, checks and storage are those of rate.py; the page, the item building and the user's own joke differ.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import rate
from roastlm.collect import normalize

OPTIONS = 8  # rate.KEYS has eight keys, and so does the page
MAX_OWN = 300


def build(samples_path, train_path, test_paths, out_path):
    """Every complaint of the train file with the jokes it is trained on, plus the model's own samples where there are any.

    samples: one JSON per line with review_id and a list of replies. Only train reviews are allowed.
    Order: reviews with samples, the other Russian ones, then Kazakh, so that a partial pass is already useful.
    """
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} уже существует, не перезаписываю.")
    train = {r["review_id"]: r for r in rate._read_jsonl(train_path) if r["is_complaint"]}
    samples = {s["review_id"]: s["replies"] for s in rate._read_jsonl(samples_path)}
    held = {r["review_id"] for p in test_paths for r in rate._read_jsonl(p)}
    if (set(train) | set(samples)) & held or set(samples) - set(train):
        raise ValueError("only train complaints are allowed")
    items = []
    for rid in sorted(train, key=lambda i: (i not in samples, train[i]["language"] != "ru", hashlib.sha256(("pick:" + i).encode()).hexdigest())):
        row, rng = train[rid], random.Random("pick:" + rid)
        taught = [("train_main", row["reply"])] + [("train_variant", x) for x in row.get("reply_variants") or []]
        own = [("L0_sample", x) for x in samples.get(rid, [])]
        rng.shuffle(taught)
        rng.shuffle(own)
        seen, options = set(), []
        for cond, x in taught + own:
            if normalize(x) and normalize(x) not in seen and len(options) < OPTIONS:
                seen.add(normalize(x))
                options.append({"key": rate.KEYS[len(options)], "condition": cond, "reply": x.strip()})
        items.append({"review_id": rid, "product_name": row.get("product_name") or "", "text": row["text"], "options": options})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    return items


class Picks(rate.Ratings):
    """rate.Ratings plus the user's own joke, sent as ratings["own"] and stored as "own" next to the ratings."""

    def __init__(self, items_path, out_path):
        super().__init__(items_path, out_path)
        rows = rate._read_jsonl(self.out_path) if self.out_path.exists() else []
        self.own = {r["review_id"]: r["own"] for r in rows if r.get("own")}

    def public_items(self):
        out = super().public_items()
        for it in out:
            it["own"] = self.own.get(it["review_id"], "")
            for o, full in zip(it["options"], self.items[it["review_id"]]["options"]):
                o["taught"] = full["condition"].startswith("train")
        return out

    def save(self, review_id, ratings):
        own = ratings.get("own", "") if isinstance(ratings, dict) else ""
        if not isinstance(own, str) or len(own) > MAX_OWN:
            raise ValueError(f"Своя шутка: текст до {MAX_OWN} знаков.")
        before = dict(self.own)
        if isinstance(review_id, str):
            self.own.pop(review_id, None)
            if own.strip():
                self.own[review_id] = " ".join(own.split())
        try:
            super().save(review_id, {k: v for k, v in ratings.items() if k != "own"} if isinstance(ratings, dict) else ratings)
        except Exception:
            self.own = before
            raise

    def _write(self):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.with_name(self.out_path.name + ".tmp")
        rows = [{"review_id": i, "ratings": self.saved[i], **({"own": self.own[i]} if i in self.own else {})} for i in self.items if i in self.saved]
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        tmp.replace(self.out_path)


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Что смешно?</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light dark; --bg:#fafafa; --fg:#1c1c1e; --mut:#6b6b70; --line:#dcdce0; --card:#fff; --one:#0a64d8; --two:#15803d; --bad:#c2410c; --on:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#16161a; --fg:#ececf0; --mut:#9a9aa2; --line:#2e2e36; --card:#1e1e24; --one:#2f6fd0; --two:#1f8f4c; --bad:#fb923c; } }
body { font:16px/1.45 -apple-system, system-ui, sans-serif; background:var(--bg); color:var(--fg); max-width:760px; margin:0 auto; padding:16px 12px 48px; }
h1 { font-size:20px; margin:0 0 6px; }
.mut { color:var(--mut); font-size:14px; margin:0 0 8px; }
#bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
#fill { height:100%; width:0; background:var(--one); }
#text { max-height:120px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; font-size:18px; background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; margin-bottom:12px; }
.ans { display:flex; width:100%; align-items:center; gap:10px; text-align:left; font:inherit; font-size:18px; color:var(--fg); background:var(--card); border:2px solid var(--line); border-radius:8px; padding:6px 12px; margin-bottom:5px; cursor:pointer; overflow-wrap:anywhere; }
.ans .n { color:var(--mut); font-size:14px; min-width:14px; }
.ans .r { flex:1; }
.ans .m { font-size:14px; white-space:nowrap; min-width:96px; text-align:right; }
.ans.s1 { background:var(--one); border-color:var(--one); color:var(--on); }
.ans.s2 { background:var(--two); border-color:var(--two); color:var(--on); }
.ans.s1 .n, .ans.s2 .n { color:var(--on); }
.sec { color:var(--mut); font-size:14px; margin:9px 0 4px; }
#own { width:100%; box-sizing:border-box; font:inherit; font-size:18px; color:var(--fg); background:var(--card); border:2px solid var(--line); border-radius:8px; padding:11px 12px; }
#own:focus { outline:none; border-color:var(--one); }
#act { display:grid; grid-template-columns:1fr 2fr; gap:8px; margin-top:12px; }
#act button { font:inherit; padding:13px; border-radius:8px; border:1px solid var(--line); background:var(--card); color:var(--fg); cursor:pointer; }
#next { background:var(--one) !important; color:var(--on) !important; }
#err { color:var(--bad); min-height:1.4em; margin-top:8px; }
.hidden { display:none; }
</style></head><body>
<h1>Что смешно?</h1>
<p class="mut">Отметьте всё, что улыбнуло. Нажатие: 1 раз «улыбнуло», 2 раза «реально смешно», 3 раза снять. Если ничего, просто Enter.</p>
<div id="bar"><div id="fill"></div></div>
<p class="mut" id="prog"></p>
<div id="card"><p class="mut" id="prod"></p><div id="text"></div><div id="answers"></div>
<p class="sec"><label for="own">Своя шутка, если есть (клавиша 0)</label></p><input id="own" maxlength="300" autocomplete="off" placeholder="Напишите, как ответили бы вы">
<div id="act"><button type="button" id="back">Назад ←</button><button type="button" id="next"></button></div></div>
<div id="fin" class="hidden"><h2>Готово, спасибо!</h2><p id="finc"></p><button type="button" id="finback">Назад ←</button></div>
<div id="err"></div>
<script>
const $ = id => document.getElementById(id);
const WORD = ["", "улыбнуло", "смешно"];
let items = [], idx = 0, cur = {}, dirty = false, busy = false, finished = false;
const done = () => items.filter(i => i.saved).length;
function progress() {
  $("fill").style.width = (items.length ? 100 * done() / items.length : 0) + "%";
  $("prog").textContent = done() + " из " + items.length + (finished ? "" : ", сейчас " + (idx + 1));
}
function paint() {
  document.querySelectorAll(".ans").forEach(b => {
    const v = cur[b.dataset.k];
    b.className = "ans" + (v ? " s" + v : "");
    b.querySelector(".m").textContent = WORD[v];
    b.setAttribute("aria-pressed", v ? "true" : "false");
  });
  $("next").textContent = Object.values(cur).some(v => v) || $("own").value.trim() ? "Дальше (Enter)" : "Ничего смешного, дальше (Enter)";
}
function cycle(k) { dirty = true; cur[k] = (cur[k] + 1) % 3; paint(); }
function show(i) {
  idx = i; finished = false; dirty = false;
  const it = items[i]; cur = {};
  for (const o of it.options) cur[o.key] = it.saved ? it.saved[o.key].funny : 0;
  $("prod").textContent = it.product_name; $("text").textContent = it.text; $("text").scrollTop = 0; $("err").textContent = "";
  $("own").value = it.own || ""; $("own").blur();
  const box = $("answers"); box.textContent = ""; let sec = null;
  it.options.forEach((o, n) => {
    if (o.taught !== sec) {
      sec = o.taught;
      const h = document.createElement("p"); h.className = "sec"; h.textContent = sec ? "На этом модель учится" : "Это модель придумала сама"; box.appendChild(h);
    }
    const b = document.createElement("button"); b.type = "button"; b.className = "ans"; b.dataset.k = o.key;
    for (const [c, t] of [["n", String(n + 1)], ["r", o.reply], ["m", ""]]) {
      const s = document.createElement("span"); s.className = c; s.textContent = t; b.appendChild(s);
    }
    b.addEventListener("click", () => { cycle(o.key); b.blur(); });
    box.appendChild(b);
  });
  $("card").classList.remove("hidden"); $("fin").classList.add("hidden");
  progress(); paint(); window.scrollTo(0, 0);
}
function finish() {
  finished = true; $("card").classList.add("hidden"); $("fin").classList.remove("hidden");
  $("finc").textContent = "Размечено " + done() + " из " + items.length + "."; progress();
}
async function store() {
  busy = true; $("err").textContent = "";
  try {
    const ratings = {}, own = $("own").value, sent = {};
    for (const k in cur) sent[k] = ratings[k] = {funny: cur[k], insult: false};
    const r = await fetch("/save", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({review_id: items[idx].review_id, ratings: {...sent, own}})});
    const d = await r.json();
    if (!r.ok) { $("err").textContent = d.error || "Ошибка сохранения."; return false; }
    items[idx].saved = ratings; items[idx].own = own; dirty = false;
    return true;
  } catch (e) { $("err").textContent = "Ошибка: " + e; return false; }
  finally { busy = false; }
}
async function next() {
  if (busy || finished) return;
  if (await store()) idx + 1 < items.length ? show(idx + 1) : finish();
}
async function back() {
  if (busy) return;
  if (finished) return show(items.length - 1);
  if (idx > 0 && (!dirty || await store())) show(idx - 1);
}
$("own").addEventListener("input", () => { dirty = true; paint(); });
$("next").addEventListener("click", next); $("back").addEventListener("click", back); $("finback").addEventListener("click", back);
document.addEventListener("keydown", e => {
  if (e.repeat || busy || e.ctrlKey || e.metaKey || e.altKey || !items.length) return;
  if (document.activeElement === $("own")) {
    if (e.isComposing) return;
    if (e.code === "Enter" || e.code === "NumpadEnter") { e.preventDefault(); next(); }
    else if (e.code === "Escape") $("own").blur();
    return;
  }
  const m = /^(?:Digit|Numpad)([1-8])$/.exec(e.code);
  if (e.code === "ArrowLeft") back();
  else if (finished) return;
  else if (e.code === "Enter" || e.code === "NumpadEnter") next();
  else if (e.code === "Digit0" || e.code === "Numpad0") $("own").focus();
  else if (m && items[idx].options[m[1] - 1]) cycle(items[idx].options[m[1] - 1].key);
  else return;
  e.preventDefault();
});
(async () => {
  try { items = await (await fetch("/items")).json(); } catch (e) { $("err").textContent = "Ошибка: " + e; return; }
  const n = items.findIndex(i => !i.saved);
  n < 0 ? finish() : show(n);
})();
</script></body></html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", metavar="SAMPLES", help="create the item set from this samples.jsonl and exit")
    ap.add_argument("--items", default="data/pick/items.jsonl")
    ap.add_argument("--out", default="data/pick/ratings.jsonl")
    ap.add_argument("--port", type=int, default=8384)
    a = ap.parse_args()
    if a.build:
        got = build(rate._path(a.build), rate._path("data/dataset_variants/train.jsonl"),
                    [rate._path(f"data/split/{s}.jsonl") for s in ("val", "test_seen", "test_unseen")], rate._path(a.items))
        print("reviews", len(got), "jokes", sum(len(i["options"]) for i in got))
    else:
        rate.PAGE = PAGE
        server = rate.make_server(Picks(rate._path(a.items), rate._path(a.out)), a.port)
        print(f"http://localhost:{a.port}")
        server.serve_forever()
