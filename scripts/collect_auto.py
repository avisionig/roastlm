"""Local receiver for automatically collected Kaspi reviews: appends posted JSON rows to data/auto/raw.jsonl.

The browser page posts batches {"rows": [...]}; nothing here talks to the network. Author names, dates and order
numbers are never sent by the page script (scripts/collect_auto.js).
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8390
# AUTO_OUT: another file for a separate collection (for example the positive reviews of the test products)
OUT = Path(os.environ.get("AUTO_OUT") or Path(__file__).resolve().parents[1] / "data/auto/raw.jsonl")
KEEP = ("review_id", "product_id", "product_name", "category", "rating", "plus", "minus", "text")


class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "https://kaspi.kz")
        self.send_header("Access-Control-Allow-Headers", "content-type")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        """Export page: the kaspi tab navigates here with base64(UTF-8 JSON {"rows": [...]}) in the URL fragment."""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"""<!doctype html><meta charset="utf-8"><body>...<script>
const bytes = Uint8Array.from(atob(location.hash.slice(1)), c => c.charCodeAt(0));
fetch('/save', {method: 'POST', body: new TextDecoder().decode(bytes)})
  .then(r => r.text()).then(t => document.body.textContent = 'saved ' + t, e => document.body.textContent = 'error ' + e);
</script>""")

    def do_POST(self):
        rows = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["rows"]
        with OUT.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r.get(k) for k in KEEP}, ensure_ascii=False) + "\n")
        self.send_response(200)
        self._cors()
        self.end_headers()
        self.wfile.write(str(len(rows)).encode())

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
