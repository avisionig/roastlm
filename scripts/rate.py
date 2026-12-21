"""Blind rating of jokes from several conditions on a local page. Build the item set with --build, then serve.
The condition behind each answer never reaches the browser. No network requests."""
import argparse
import hashlib
import json
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from roastlm.config import REPO_ROOT

PORT = 8380
MAX_BODY = 1024 * 1024
DEFAULT_NAMES = ["L0=L0plus_r16_s0", "HL=HLplus_r16_s0", "E2B=gemma-4-E2B-it_r16_s0", "Qwen=Qwen3.5-4B_r16_s0"]
KEYS = "ABCDEFGH"
SCORES = (0, 1, 2)


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]


def parse_names(pairs):
    out = {}
    for p in pairs:
        label, sep, gen = p.partition("=")
        if not sep or not label or not gen or label in out:
            raise ValueError(f"Неверная пара label=gen_name: {p!r}")
        out[label] = gen
    if not 2 <= len(out) <= len(KEYS):
        raise ValueError("Нужно от 2 до 8 условий.")
    return out


def build(names, n, gen_dir, split_dir, out_path, only_ids=None, split="test"):
    """names: {label: gen_name}. Writes items.jsonl; refuses to overwrite. only_ids: restrict to these reviews."""
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} уже существует, не перезаписываю.")
    texts = {}
    for name in (("test_seen.jsonl", "test_unseen.jsonl") if split == "test" else (f"{split}.jsonl",)):
        for r in _read_jsonl(Path(split_dir) / name):
            texts[r["review_id"]] = r
    replies = {}
    for label, gen in names.items():
        for r in _read_jsonl(Path(gen_dir) / gen / f"{split}.jsonl"):
            pred = r.get("pred")
            reply = pred.get("reply") if isinstance(pred, dict) else None
            complaint = bool((r.get("gold") or {}).get("is_complaint"))
            replies.setdefault(r["review_id"], {})[label] = (reply if isinstance(reply, str) and reply.strip() else None, complaint)
    ok = []
    for rid, per in replies.items():
        if only_ids is not None and rid not in only_ids:
            continue
        if len(per) == len(names) and rid in texts and all(c and rep is not None for rep, c in per.values()):
            ok.append(rid)
    ok.sort(key=lambda i: hashlib.sha256(("rate:" + i).encode()).hexdigest())
    items = []
    for rid in ok[:n]:
        labels = list(names)
        random.Random("rate:" + rid).shuffle(labels)
        items.append({"review_id": rid, "product_name": texts[rid]["product_name"], "text": texts[rid]["text"],
                      "options": [{"key": KEYS[i], "condition": lab, "reply": replies[rid][lab][0]}
                                  for i, lab in enumerate(labels)]})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(tmp, out_path)
    return items


class Ratings:
    def __init__(self, items_path, out_path):
        self.out_path = Path(out_path)
        self.items = {}
        for it in _read_jsonl(items_path):
            self.items[it["review_id"]] = it
        self.saved = {}
        if self.out_path.exists():
            for row in _read_jsonl(self.out_path):
                it = self.items.get(row["review_id"])
                if it is not None and set(row["ratings"]) == {o["key"] for o in it["options"]}:
                    self.saved[row["review_id"]] = row["ratings"]

    def public_items(self):
        return [{"review_id": i, "product_name": it["product_name"], "text": it["text"],
                 "options": [{"key": o["key"], "reply": o["reply"]} for o in it["options"]],
                 "saved": self.saved.get(i)} for i, it in self.items.items()]

    def counts(self):
        return {"done": len(self.saved), "total": len(self.items)}

    def save(self, review_id, ratings):
        it = self.items.get(review_id) if isinstance(review_id, str) else None
        if it is None:
            raise ValueError("Неизвестный отзыв.")
        keys = {o["key"] for o in it["options"]}
        if not isinstance(ratings, dict) or set(ratings) != keys:
            raise ValueError("Нужно оценить все ответы.")
        clean = {}
        for k in sorted(keys):
            r = ratings[k]
            if (not isinstance(r, dict) or set(r) != {"funny", "insult"} or isinstance(r["funny"], bool)
                    or r["funny"] not in SCORES or not isinstance(r["funny"], int) or not isinstance(r["insult"], bool)):
                raise ValueError("Неверная оценка: смешно 0, 1 или 2, оскорбляет да или нет.")
            clean[k] = {"funny": r["funny"], "insult": r["insult"]}
        self.saved[review_id] = clean
        self._write()

    def _write(self):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.with_name(self.out_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for i in self.items:
                if i in self.saved:
                    f.write(json.dumps({"review_id": i, "ratings": self.saved[i]}, ensure_ascii=False) + "\n")
        os.replace(tmp, self.out_path)


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Оценка шуток</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light dark; --bg:#fafafa; --fg:#1c1c1e; --mut:#6b6b70; --line:#dcdce0; --card:#fff; --acc:#0a64d8; --accfg:#fff; --bad:#c2410c; }
@media (prefers-color-scheme: dark) { :root { --bg:#16161a; --fg:#ececf0; --mut:#9a9aa2; --line:#2e2e36; --card:#1e1e24; --acc:#4a90f0; --accfg:#0b0b0e; --bad:#fb923c; } }
body { font:16px/1.5 -apple-system, system-ui, sans-serif; background:var(--bg); color:var(--fg); max-width:760px; margin:0 auto; padding:16px 12px 48px; }
h1 { font-size:20px; margin:0 0 8px; }
#help { color:var(--mut); font-size:14px; margin:0 0 8px; }
#bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
#fill { height:100%; width:0; background:var(--acc); }
#prog { color:var(--mut); font-size:14px; margin:4px 0 12px; }
#prod { color:var(--mut); font-size:15px; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; margin-bottom:6px; }
#text { max-height:200px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; font-size:18px; background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; margin-bottom:12px; }
.ans { background:var(--card); border:2px solid var(--line); border-radius:8px; padding:10px; margin-bottom:10px; }
.ans.hl { border-color:var(--acc); }
.ans .k { font-weight:700; color:var(--mut); margin-right:6px; }
.ans .r { white-space:pre-wrap; overflow-wrap:anywhere; font-size:18px; margin-bottom:8px; }
.btns { display:grid; grid-template-columns:repeat(3,1fr) auto; gap:6px; }
button { font:inherit; color:var(--fg); background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 6px; cursor:pointer; }
button.sel { background:var(--acc); color:var(--accfg); border-color:var(--acc); }
button.ins.sel { background:var(--bad); border-color:var(--bad); color:#fff; }
button:disabled { opacity:.45; cursor:default; }
small { font-size:11px; opacity:.7; margin-left:4px; }
#act { display:grid; grid-template-columns:1fr 2fr; gap:8px; margin:16px 0 8px; }
#next { font-size:20px; background:var(--acc); color:var(--accfg); border-color:var(--acc); }
#err { color:var(--bad); min-height:1.5em; }
.hidden { display:none; }
@media (max-width:480px) { .btns { grid-template-columns:1fr 1fr 1fr; } .btns .ins { grid-column:1 / 4; } #text, .ans .r { font-size:16px; } }
</style></head><body>
<h1>Оценка шуток</h1>
<p id="help">Оцените, насколько смешен ответ на этот отзыв. Бессмысленный ответ это 0. «Оскорбляет»: ответ нападает на человека, а не на ситуацию.</p>
<div id="bar"><div id="fill"></div></div>
<div id="prog"></div>
<div id="card">
<div id="prod"></div>
<div id="text"></div>
<div id="answers"></div>
<div id="act">
<button type="button" id="back">Назад<small>←</small></button>
<button type="button" id="next" disabled>Дальше<small>Enter</small></button>
</div>
</div>
<div id="fin" class="hidden">
<h2>Все отзывы оценены</h2>
<p id="finc"></p>
<button type="button" id="finback">Назад<small>←</small></button>
</div>
<div id="err"></div>
<script>
const $ = id => document.getElementById(id);
const LABELS = ["0 не смешно", "1 нормально", "2 смешно"];
const CODES = {Digit0: 0, Digit1: 1, Digit2: 2, Numpad0: 0, Numpad1: 1, Numpad2: 2};
let items = [], idx = 0, cur = {}, hl = 0, busy = false, finished = false;

function done() { return items.filter(i => i.saved).length; }
function complete() { return items[idx].options.every(o => cur[o.key].funny !== null); }
function progress() {
  const n = done();
  $("fill").style.width = (items.length ? 100 * n / items.length : 0) + "%";
  $("prog").textContent = n + " из " + items.length + (finished ? "" : ", сейчас " + (idx + 1));
}
function build() {
  const box = $("answers"); box.textContent = "";
  items[idx].options.forEach((o, n) => {
    const d = document.createElement("div"); d.className = "ans"; d.dataset.k = o.key;
    d.addEventListener("click", () => { hl = n; paint(); });
    const r = document.createElement("div"); r.className = "r";
    const k = document.createElement("span"); k.className = "k"; k.textContent = o.key;
    r.append(k, document.createTextNode(o.reply)); d.appendChild(r);
    const b = document.createElement("div"); b.className = "btns";
    LABELS.forEach((t, v) => {
      const x = document.createElement("button"); x.type = "button"; x.className = "sc"; x.dataset.v = v; x.textContent = t;
      x.addEventListener("click", e => { e.stopPropagation(); hl = n; rate(o.key, v, false); x.blur(); });
      b.appendChild(x);
    });
    const i = document.createElement("button"); i.type = "button"; i.className = "ins";
    i.append("оскорбляет"); const s = document.createElement("small"); s.textContent = "X"; i.appendChild(s);
    i.addEventListener("click", e => { e.stopPropagation(); hl = n; toggle(o.key); i.blur(); });
    b.appendChild(i); d.appendChild(b); box.appendChild(d);
  });
}
function paint() {
  const opts = items[idx].options;
  document.querySelectorAll(".ans").forEach((d, n) => {
    const c = cur[opts[n].key];
    d.classList.toggle("hl", n === hl);
    d.querySelectorAll(".sc").forEach(x => x.classList.toggle("sel", c.funny === Number(x.dataset.v)));
    d.querySelector(".ins").classList.toggle("sel", c.insult);
  });
  $("next").disabled = !complete() || busy;
}
function rate(key, v, advance) {
  cur[key].funny = v;
  if (advance) hl = Math.min(hl + 1, items[idx].options.length - 1);
  paint();
}
function toggle(key) { cur[key].insult = !cur[key].insult; paint(); }
function show(i) {
  idx = i; finished = false; hl = 0;
  const it = items[i];
  cur = {};
  for (const o of it.options) cur[o.key] = it.saved ? Object.assign({}, it.saved[o.key]) : {funny: null, insult: false};
  $("prod").textContent = it.product_name; $("prod").title = it.product_name;
  $("text").textContent = it.text; $("text").scrollTop = 0;
  $("card").classList.remove("hidden"); $("fin").classList.add("hidden");
  $("err").textContent = "";
  build(); progress(); paint();
}
function finish() {
  finished = true;
  $("card").classList.add("hidden"); $("fin").classList.remove("hidden");
  $("finc").textContent = "Оценено: " + done() + " из " + items.length + ".";
  progress();
}
async function next() {
  if (busy || finished || !complete()) return;
  busy = true; $("err").textContent = ""; paint();
  try {
    const ratings = {};
    for (const o of items[idx].options) ratings[o.key] = {funny: cur[o.key].funny, insult: cur[o.key].insult};
    const r = await fetch("/save", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({review_id: items[idx].review_id, ratings})});
    const d = await r.json();
    if (!r.ok) { $("err").textContent = d.error || "Ошибка сохранения."; return; }
    items[idx].saved = ratings;
    idx + 1 < items.length ? show(idx + 1) : finish();
  } catch (e) { $("err").textContent = "Ошибка: " + e; }
  finally { busy = false; if (!finished) paint(); }
}
function back() { if (busy) return; if (finished) show(items.length - 1); else if (idx > 0) show(idx - 1); }
$("next").addEventListener("click", next);
$("back").addEventListener("click", back);
$("finback").addEventListener("click", back);
document.addEventListener("keydown", e => {
  if (e.repeat || busy || e.ctrlKey || e.metaKey || e.altKey || !items.length) return;
  const c = e.code;
  if (c === "ArrowLeft") back();
  else if (finished) return;
  else if (c === "Enter") next();
  else if (c === "ArrowUp") hl = Math.max(hl - 1, 0), paint();
  else if (c === "ArrowDown") hl = Math.min(hl + 1, items[idx].options.length - 1), paint();
  else if (c === "KeyX") toggle(items[idx].options[hl].key);
  else if (c in CODES) rate(items[idx].options[hl].key, CODES[c], true);
  else return;
  e.preventDefault();
});
async function load() {
  try { items = await (await fetch("/items")).json(); } catch (e) { $("err").textContent = "Ошибка: " + e; return; }
  if (!items.length) { $("err").textContent = "Нет отзывов."; return; }
  const n = items.findIndex(i => !i.saved);
  if (n < 0) { idx = items.length - 1; finish(); } else show(n);
}
load();
</script></body></html>
"""


def make_server(ratings, port=PORT, allowed_hosts=None):
    hosts = allowed_hosts if allowed_hosts is not None else {f"localhost:{port}", f"127.0.0.1:{port}"}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/items":
                with lock:
                    self._send(200, ratings.public_items())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or (origin is not None and not (origin.startswith("http://") and origin[7:] in hosts)):
                return self._send(403, {"error": "forbidden"})
            if self.path != "/save":
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._send(400, {"error": "Слишком большой запрос (лимит 1 МБ)."})
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Ожидался JSON-объект.")
                with lock:
                    ratings.save(body.get("review_id"), body.get("ratings"))
                    counts = ratings.counts()
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._send(400, {"error": "Некорректный JSON."})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            self._send(200, counts)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def _path(p):
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="create items.jsonl and exit")
    ap.add_argument("--names", nargs="+", default=DEFAULT_NAMES, help="label=gen_name pairs")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--gen-dir", default="runs/gen")
    ap.add_argument("--split-dir", default="data/split")
    ap.add_argument("--items", default="data/rating/items.jsonl")
    ap.add_argument("--out", default="data/rating/ratings.jsonl")
    ap.add_argument("--ids-from", help="build: use only the reviews of this items.jsonl")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    if a.build:
        got = build(parse_names(a.names), a.n, _path(a.gen_dir), _path(a.split_dir), _path(a.items),
                    {i["review_id"] for i in _read_jsonl(_path(a.ids_from))} if a.ids_from else None, a.split)
        print(f"Записано отзывов: {len(got)} в {_path(a.items)}")
        if len(got) < a.n:
            print(f"Внимание: подходящих отзывов меньше {a.n}.")
    else:
        server = make_server(Ratings(_path(a.items), _path(a.out)), a.port)
        print(f"http://localhost:{a.port}")
        server.serve_forever()
