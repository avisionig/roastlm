"""Local page for pasting Kaspi product pages into the review dataset. No network requests."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from roastlm.collect import Store
from roastlm.collect import parse_page
from roastlm.config import REPO_ROOT

PORT = 8377
MAX_BODY = 20 * 1024 * 1024

PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Сбор отзывов</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light dark; --bg:#fafafa; --fg:#1c1c1e; --mut:#6b6b70; --line:#dcdce0; --ok:#1a7f37; --warn:#9a6700; }
@media (prefers-color-scheme: dark) { :root { --bg:#16161a; --fg:#ececf0; --mut:#9a9aa2; --line:#2e2e36; --ok:#4cc26a; --warn:#d4a72c; } }
body { font:16px/1.5 -apple-system, system-ui, sans-serif; background:var(--bg); color:var(--fg); max-width:860px; margin:0 auto; padding:24px 16px 64px; }
ol { color:var(--mut); padding-left:20px; }
.big { font-size:44px; font-weight:700; margin:24px 0 4px; }
#last { min-height:1.5em; margin-bottom:24px; }
table { width:100%; border-collapse:collapse; }
th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--line); }
th { color:var(--mut); font-weight:500; font-size:14px; }
.ok { color:var(--ok); } .warn { color:var(--warn); }
</style></head><body>
<h1>Сбор отзывов</h1>
<ol>
<li>Откройте товар на Kaspi, вкладку отзывов, выберите фильтр «Отрицательные».</li>
<li>Нажмите Cmd+A, Cmd+C, затем вставьте сюда (Cmd+V).</li>
<li>Выберите фильтр «Положительные» и повторите.</li>
</ol>
<div class="big" id="big">0 из 50 товаров готово</div>
<div id="last">Вставьте скопированную страницу (Cmd+V).</div>
<table><thead><tr><th>Товар</th><th>отрицательных</th><th>положительных</th><th>отобрано</th><th>статус</th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
const $ = id => document.getElementById(id);
function missing(p) {
  if (p.complete) return p.need_low > 0 ? "готово, но мало отрицательных" : "готово";
  if (p.need_high > 0) return "не хватает " + p.need_high + " положительных";
  return "не хватает " + p.need_total + " отзывов";
}
function render(pr) {
  $("big").textContent = pr.complete + " из " + pr.target + " товаров готово";
  const body = $("rows"); body.textContent = "";
  for (const p of pr.products) {
    const tr = document.createElement("tr");
    for (const v of [p.product_name, p.low, p.high, p.selected, missing(p)]) {
      const td = document.createElement("td"); td.textContent = v; tr.appendChild(td);
    }
    tr.lastChild.className = p.complete ? "ok" : "warn";
    body.appendChild(tr);
  }
}
async function load() { render(await (await fetch("/progress")).json()); }
document.addEventListener("paste", async e => {
  e.preventDefault();
  const html = e.clipboardData.getData("text/html");
  if (!html) { $("last").textContent = "В буфере нет HTML. Скопируйте страницу в браузере: Cmd+A, Cmd+C."; return; }
  $("last").textContent = "Обработка...";
  try {
    const r = await fetch("/paste", { method: "POST", body: html });
    const d = await r.json();
    if (!r.ok) { $("last").textContent = d.error; return; }
    const p = d.progress.products.find(x => x.product_id === d.product_id);
    $("last").textContent = d.product_name + ": добавлено " + d.added + ", повторов " + d.duplicates + ", " + (p ? missing(p) : "");
    render(d.progress);
  } catch (err) { $("last").textContent = "Ошибка: " + err; }
});
load();
</script></body></html>
"""


def make_server(store, port=PORT, allowed_hosts=None):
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
            elif self.path == "/progress":
                with lock:
                    self._send(200, store.progress())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or (origin is not None and not (origin.startswith("http://") and origin[7:] in hosts)):
                return self._send(403, {"error": "forbidden"})
            if self.path != "/paste":
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._send(400, {"error": "Слишком большой запрос (лимит 20 МБ)."})
            html = self.rfile.read(n).decode("utf-8", "replace")
            try:
                parsed = parse_page(html)
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            with lock:
                result = store.add(parsed)
                result["progress"] = store.progress()
            self._send(200, result)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    server = make_server(Store(REPO_ROOT / "data"))
    print(f"http://localhost:{PORT}")
    server.serve_forever()
