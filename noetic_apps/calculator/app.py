"""Full-stack Local Calculator App with SQLite History. Run: python app.py"""
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DB = ROOT / "data" / "app.sqlite3"
SPEC = json.loads((ROOT / "app_spec.json").read_text(encoding="utf-8"))
DB.parent.mkdir(exist_ok=True)
_db_lock = threading.Lock()


def _connect():
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS calculations (id INTEGER PRIMARY KEY AUTOINCREMENT, expression TEXT NOT NULL, result TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    return db


@contextmanager
def _session():
    db = _connect()
    try:
        yield db
        db.commit()
    finally:
        db.close()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        size = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(size).decode("utf-8") or "{}")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/app_spec.json":
            self._json(200, SPEC)
            return
        if path == "/api/calculations":
            with _db_lock, _session() as db:
                rows = db.execute("SELECT * FROM calculations ORDER BY id DESC LIMIT 50").fetchall()
            self._json(200, {"calculations": [dict(r) for r in rows]})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/calculations":
            try:
                data = self._body()
                expr = str(data.get("expression", "")).strip()[:200]
                res = str(data.get("result", "")).strip()[:200]
                with _db_lock, _session() as db:
                    cur = db.execute("INSERT INTO calculations(expression, result) VALUES (?,?)", (expr, res))
                self._json(201, {"id": cur.lastrowid})
                return
            except Exception as exc:
                self._json(400, {"error": str(exc)})
                return
        self._json(404, {"error": "API route not found"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("Serving " + SPEC["title"] + " at http://127.0.0.1:" + str(port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
