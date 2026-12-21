"""Local page for confirming or correcting the teacher's draft labels of the test set. No network requests."""
import argparse
import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from roastlm.config import REPO_ROOT
from roastlm.schema import FIELDS, MULTI, clean_labels

PORT = 8378
MAX_BODY = 1024 * 1024
STATUSES = ("ok", "skipped")


def as_lists(d):
    """Answers saved before the multi-label change hold a single string."""
    return {**d, **{k: [d[k]] if isinstance(d[k], str) else d[k] for k in MULTI}}


class Reviews:
    def __init__(self, draft_paths, out_path):
        self.out_path = Path(out_path)
        drafts = {}
        for p in draft_paths:
            for line in Path(p).read_text("utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    drafts.setdefault(row["review_id"], row)
        order = sorted(drafts, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        self.drafts = {i: drafts[i] for i in order}
        self.saved = {}
        if self.out_path.exists():
            for line in self.out_path.read_text("utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row["review_id"] in self.drafts:
                        self.saved[row["review_id"]] = {**as_lists(row), "hint": as_lists(row["hint"])}

    def hint(self, review_id):
        d = self.drafts[review_id]
        return as_lists({k: d[k] for k in FIELDS})

    def items(self):
        out = []
        for i, d in self.drafts.items():
            s = self.saved.get(i)
            saved = None if s is None else {**{k: s[k] for k in FIELDS}, "status": s["status"]}
            out.append({"review_id": i, "product_name": d["product_name"], "text": d["text"], "hint": self.hint(i), "saved": saved})
        return out

    def counts(self):
        done = sum(r["status"] == "ok" for r in self.saved.values())
        skipped = sum(r["status"] == "skipped" for r in self.saved.values())
        return {"done": done, "skipped": skipped, "total": len(self.drafts)}

    def save(self, review_id, fields, status):
        if review_id not in self.drafts:
            raise ValueError("Неизвестный отзыв.")
        if status not in STATUSES:
            raise ValueError("Неверный статус.")
        if not isinstance(fields, dict) or set(fields) != set(FIELDS):
            raise ValueError("Нужны все четыре поля.")
        fields = clean_labels(fields)
        if fields is None:
            raise ValueError("Неверная разметка: выберите хотя бы один вариант в каждой строке, «прочее» только отдельно.")
        d = self.drafts[review_id]
        hint = self.hint(review_id)
        row = {"review_id": review_id, "split": d["split"], "text": d["text"],
               **{k: fields[k] for k in FIELDS}, "status": status, "hint": hint,
               "changed": any(fields[k] != hint[k] for k in FIELDS)}
        self.saved[review_id] = row
        self._write()

    def _write(self):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.with_name(self.out_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for i in self.drafts:
                if i in self.saved:
                    f.write(json.dumps(self.saved[i], ensure_ascii=False) + "\n")
        os.replace(tmp, self.out_path)


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Проверка разметки</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light dark; --bg:#fafafa; --fg:#1c1c1e; --mut:#6b6b70; --line:#dcdce0; --card:#fff; --acc:#0a64d8; --accfg:#fff; --chg:#c2410c; }
@media (prefers-color-scheme: dark) { :root { --bg:#16161a; --fg:#ececf0; --mut:#9a9aa2; --line:#2e2e36; --card:#1e1e24; --acc:#4a90f0; --accfg:#0b0b0e; --chg:#fb923c; } }
body { font:16px/1.5 -apple-system, system-ui, sans-serif; background:var(--bg); color:var(--fg); max-width:760px; margin:0 auto; padding:16px 12px 48px; }
h1 { font-size:20px; margin:0 0 8px; }
#bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
#fill { height:100%; width:0; background:var(--acc); }
#prog { color:var(--mut); font-size:14px; margin:4px 0 12px; }
#prod { color:var(--mut); font-size:15px; height:1.5em; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; margin-bottom:6px; }
#text { height:220px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; font-size:20px; line-height:1.45; background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; margin-bottom:12px; }
.row { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:8px; }
.row .lbl { width:84px; color:var(--mut); font-size:14px; }
.row .lbl.chg { color:var(--chg); font-weight:600; }
button { font:inherit; color:var(--fg); background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px 12px; cursor:pointer; }
.opt.hint { border-style:dashed; border-color:var(--mut); }
.opt.sel { background:var(--acc); color:var(--accfg); border-color:var(--acc); }
.opt.sel.diff { background:var(--chg); border-color:var(--chg); }
small { font-size:11px; opacity:.7; margin-left:4px; }
#act { display:grid; grid-template-columns:2fr 1fr; gap:8px; margin:16px 0 8px; }
#ok { grid-column:1 / 3; font-size:20px; padding:16px; background:var(--acc); color:var(--accfg); border-color:var(--acc); }
#err { color:var(--chg); min-height:1.5em; }
details { margin-top:16px; color:var(--mut); font-size:14px; }
.hidden { display:none; }
@media (max-width:480px) { .row .lbl { width:100%; } #text { height:180px; font-size:18px; } }
</style></head><body>
<h1>Проверка разметки</h1>
<div id="bar"><div id="fill"></div></div>
<div id="prog"></div>
<div id="card">
<div id="prod"></div>
<div id="text"></div>
<div id="rows"></div>
<div id="act">
<button type="button" id="ok">Верно, дальше<small>Enter</small></button>
<button type="button" id="back">Назад<small>←</small></button>
<button type="button" id="skip">Пропустить<small>S</small></button>
</div>
</div>
<div id="fin" class="hidden">
<h2>Все отзывы просмотрены</h2>
<p id="finc"></p>
<button type="button" id="again">Пройти пропущенные</button>
<button type="button" id="finback">Назад<small>←</small></button>
</div>
<div id="err"></div>
<details><summary>Правила</summary>
<p><b>Жалоба</b>: да, если есть конкретная претензия или недовольство, даже если остальное хвалят; спокойно описанный недостаток («мелкие», «не очень») тоже жалоба. Иначе нет.</p>
<p><b>Категории</b> (можно несколько, повторное нажатие снимает выбор): доставка: опоздали, курьер, помяли в пути. Качество: испорчено, невкусно, не свежее, брак, подделка, заводская упаковка. Цена: дорого. Обслуживание: ошибка продавца или сборки, не тот товар, недовес, не положили, возврат. Прочее: ничего не подходит или непонятно.</p>
<p><b>На кого</b> (можно несколько): курьер: доставка и обращение в пути. Продавец: магазин, сборка, цена, возврат. Товар: сам продукт, вкус, свежесть, упаковка производителя. Прочее: другое или непонятно.</p>
<p><b>Язык</b>: казахский, если отзыв в основном на казахском (в том числе без специальных букв), иначе русский.</p>
<p>Отмечайте всё, на что прямо жалуются. Похвалу внутри жалобы не отмечайте: «вкусно, но опоздали» это только доставка и курьер. Если жалобы нет, отметьте, что хвалят или описывают. «Прочее» ставится только отдельно.</p>
</details>
<script>
const $ = id => document.getElementById(id);
const ROWS = [
  {f: "is_complaint", title: "Жалоба", opts: [[true, "да", "Z"], [false, "нет", "Z"]]},
  {f: "category", title: "Категории", opts: ["доставка", "качество", "цена", "обслуживание", "прочее"].map((v, i) => [v, v, String(i + 1)])},
  {f: "target", title: "На кого", opts: ["курьер", "продавец", "товар", "прочее"].map((v, i) => [v, v, "QWER"[i]])},
  {f: "language", title: "Язык", opts: [["ru", "русский", "L"], ["kk", "казахский", "L"]]},
];
const CODES = {Digit1: 1, Digit2: 2, Digit3: 3, Digit4: 4, Digit5: 5, Numpad1: 1, Numpad2: 2, Numpad3: 3, Numpad4: 4, Numpad5: 5};
const TCODES = {KeyQ: 0, KeyW: 1, KeyE: 2, KeyR: 3};
let items = [], idx = 0, cur = {}, busy = false, skipMode = false, finished = false;

function counts() {
  const ok = items.filter(i => i.saved && i.saved.status === "ok").length;
  const sk = items.filter(i => i.saved && i.saved.status === "skipped").length;
  return {ok, sk, total: items.length};
}
function buildRows() {
  const box = $("rows");
  for (const r of ROWS) {
    const div = document.createElement("div"); div.className = "row";
    const lbl = document.createElement("span"); lbl.className = "lbl"; lbl.id = "lbl_" + r.f; lbl.textContent = r.title;
    div.appendChild(lbl);
    for (const [v, name, key] of r.opts) {
      const b = document.createElement("button"); b.type = "button"; b.className = "opt";
      b.dataset.f = r.f; b.dataset.v = JSON.stringify(v);
      b.append(name);
      const s = document.createElement("small"); s.textContent = key; b.appendChild(s);
      b.addEventListener("click", () => { choose(r.f, v); b.blur(); });
      div.appendChild(b);
    }
    box.appendChild(div);
  }
}
const MULTI = ["category", "target"];
const has = (o, f, v) => MULTI.includes(f) ? o[f].includes(v) : o[f] === v;
const same = (a, b, f) => MULTI.includes(f) ? a[f].length === b[f].length && a[f].every(v => b[f].includes(v)) : a[f] === b[f];
function choose(f, v) {
  if (!MULTI.includes(f)) cur[f] = v;
  else if (cur[f].includes(v)) { if (cur[f].length > 1) cur[f] = cur[f].filter(x => x !== v); }
  else if (v === "прочее") cur[f] = [v];
  else cur[f] = [...cur[f].filter(x => x !== "прочее"), v];
  paint();
}
function paint() {
  const hint = items[idx].hint;
  for (const b of document.querySelectorAll(".opt")) {
    const f = b.dataset.f, v = JSON.parse(b.dataset.v);
    b.classList.toggle("hint", has(hint, f, v));
    b.classList.toggle("sel", has(cur, f, v));
    b.classList.toggle("diff", has(cur, f, v) && !has(hint, f, v));
  }
  for (const r of ROWS) {
    const d = !same(cur, hint, r.f);
    $("lbl_" + r.f).classList.toggle("chg", d);
    $("lbl_" + r.f).textContent = r.title + (d ? " *" : "");
  }
}
function progress() {
  const c = counts(), n = c.ok + c.sk;
  $("fill").style.width = (c.total ? 100 * n / c.total : 0) + "%";
  $("prog").textContent = n + " из " + c.total + (c.sk ? " (пропущено " + c.sk + ")" : "");
}
function show(i) {
  idx = i; finished = false;
  const it = items[i];
  cur = Object.assign({}, it.hint);
  if (it.saved) for (const r of ROWS) cur[r.f] = it.saved[r.f];
  $("prod").textContent = it.product_name; $("prod").title = it.product_name;
  $("text").textContent = it.text; $("text").scrollTop = 0;
  $("card").classList.remove("hidden"); $("fin").classList.add("hidden");
  $("err").textContent = "";
  progress(); paint();
}
function finish() {
  finished = true;
  const c = counts();
  $("card").classList.add("hidden"); $("fin").classList.remove("hidden");
  $("finc").textContent = "Подтверждено: " + c.ok + ", пропущено: " + c.sk + ", всего: " + c.total + ".";
  $("again").classList.toggle("hidden", c.sk === 0);
  progress();
}
function nextIndex() {
  const want = i => skipMode ? (items[i].saved && items[i].saved.status === "skipped") : !items[i].saved;
  for (let i = idx + 1; i < items.length; i++) if (want(i)) return i;
  if (!skipMode) for (let i = 0; i < idx; i++) if (want(i)) return i;
  return -1;
}
function goNext() { const n = nextIndex(); n < 0 ? finish() : show(n); }
async function save(status) {
  if (busy) return;
  busy = true; $("err").textContent = "";
  try {
    const body = Object.assign({review_id: items[idx].review_id, status}, cur);
    const r = await fetch("/save", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    const d = await r.json();
    if (!r.ok) { $("err").textContent = d.error || "Ошибка сохранения."; return; }
    items[idx].saved = Object.assign({status}, cur);
    goNext();
  } catch (e) { $("err").textContent = "Ошибка: " + e; }
  finally { busy = false; }
}
function back() { if (finished) show(idx); else if (idx > 0) show(idx - 1); }
function forward() { if (finished) return; idx + 1 < items.length ? show(idx + 1) : finish(); }
$("ok").addEventListener("click", () => save("ok"));
$("skip").addEventListener("click", () => save("skipped"));
$("back").addEventListener("click", back);
$("finback").addEventListener("click", back);
$("again").addEventListener("click", () => { skipMode = true; idx = -1; goNext(); });
document.addEventListener("keydown", e => {
  if (e.repeat || busy || e.ctrlKey || e.metaKey || e.altKey || !items.length) return;
  if (e.target.tagName === "SUMMARY") return;
  const c = e.code;
  if (c === "ArrowLeft") back();
  else if (finished) return;
  else if (c === "Enter") save("ok");
  else if (c === "KeyS") save("skipped");
  else if (c === "ArrowRight") forward();
  else if (c === "KeyZ") { cur.is_complaint = !cur.is_complaint; paint(); }
  else if (c === "KeyL") { cur.language = cur.language === "ru" ? "kk" : "ru"; paint(); }
  else if (c in CODES) choose("category", ROWS[1].opts[CODES[c] - 1][0]);
  else if (c in TCODES) choose("target", ROWS[2].opts[TCODES[c]][0]);
  else return;
  e.preventDefault();
});
async function load() {
  buildRows();
  try {
    items = await (await fetch("/items")).json();
  } catch (e) { $("err").textContent = "Ошибка: " + e; return; }
  idx = -1; skipMode = false;
  const n = nextIndex();
  n < 0 ? (idx = 0, items.length ? finish() : 0) : show(n);
}
load();
</script></body></html>
"""


def make_server(reviews, port=PORT, allowed_hosts=None):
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
                    self._send(200, reviews.items())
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
                    reviews.save(body.get("review_id"), {k: body.get(k) for k in FIELDS} if all(k in body for k in FIELDS) else None, body.get("status"))
                    counts = reviews.counts()
            except json.JSONDecodeError:
                return self._send(400, {"error": "Некорректный JSON."})
            except UnicodeDecodeError:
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
    ap.add_argument("--draft", default="data/draft_multi")
    ap.add_argument("--out", default="data/labels/test.jsonl")
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    draft = _path(a.draft)
    reviews = Reviews([draft / "test_seen.jsonl", draft / "test_unseen.jsonl"], _path(a.out))
    server = make_server(reviews, a.port)
    print(f"http://localhost:{a.port}")
    server.serve_forever()
