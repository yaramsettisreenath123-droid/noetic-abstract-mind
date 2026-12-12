"""Generated local-first application server. Run: python app.py"""
import json
import os
import re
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

def _load_env_file():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

_load_env_file()

def _connect():
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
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

    def log_message(self, fmt, *args):
        print("[app] " + fmt % args)

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        size = int(self.headers.get("Content-Length", "0"))
        if size > 2_000_000:
            raise ValueError("Request body is too large (maximum 2 MB).")
        return json.loads(self.rfile.read(size).decode("utf-8") or "{}")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/app_spec.json":
            self._json(200, SPEC)
            return
        if path == "/api/records":
            with _db_lock, _session() as db:
                rows = db.execute("SELECT id, payload, created_at, updated_at FROM records ORDER BY id DESC").fetchall()
            self._json(200, {"records": [{"id": r[0], **json.loads(r[1]), "created_at": r[2], "updated_at": r[3]} for r in rows], "entity": SPEC["entity"]})
            return
        if path.startswith("/api/"):
            self._json(404, {"error": "API route not found"})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._body()
            if path == "/api/records":
                fields = SPEC["fields"]
                payload = {field["key"]: str(data.get(field["key"], "")).strip()[:5000] for field in fields}
                if not any(payload.values()):
                    self._json(400, {"error": "Add at least one field before saving."})
                    return
                with _db_lock, _session() as db:
                    cur = db.execute("INSERT INTO records(payload) VALUES (?)", (json.dumps(payload, ensure_ascii=False),))
                    row = db.execute("SELECT id, created_at, updated_at FROM records WHERE id=?", (cur.lastrowid,)).fetchone()
                self._json(201, {"record": {"id": row[0], **payload, "created_at": row[1], "updated_at": row[2]}})
                return
            match = re.fullmatch(r"/api/records/(\d+)", path)
            if match:
                fields = SPEC["fields"]
                payload = {field["key"]: str(data.get(field["key"], "")).strip()[:5000] for field in fields}
                if not any(payload.values()):
                    self._json(400, {"error": "Add at least one field before saving."})
                    return
                with _db_lock, _session() as db:
                    cur = db.execute("UPDATE records SET payload=?, updated_at=CURRENT_TIMESTAMP WHERE id=?", (json.dumps(payload, ensure_ascii=False), int(match.group(1))))
                self._json(200 if cur.rowcount else 404, {"updated": bool(cur.rowcount)})
                return
            if path == "/api/import":
                records = data.get("records")
                if not isinstance(records, list) or len(records) > 500:
                    self._json(400, {"error": "Import must contain a list of at most 500 records."})
                    return
                fields = SPEC["fields"]
                with _db_lock, _session() as db:
                    for record in records:
                        if isinstance(record, dict):
                            payload = {f["key"]: str(record.get(f["key"], "")).strip()[:5000] for f in fields}
                            if any(payload.values()):
                                db.execute("INSERT INTO records(payload) VALUES (?)", (json.dumps(payload, ensure_ascii=False),))
                self._json(201, {"imported": len(records)})
                return
            self._json(404, {"error": "API route not found"})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})

    def do_DELETE(self):
        match = re.fullmatch(r"/api/records/(\d+)", urlparse(self.path).path)
        if not match:
            self._json(404, {"error": "API route not found"})
            return
        with _db_lock, _session() as db:
            cur = db.execute("DELETE FROM records WHERE id=?", (int(match.group(1)),))
        self._json(200 if cur.rowcount else 404, {"deleted": bool(cur.rowcount)})

    def do_PUT(self):
        match = re.fullmatch(r"/api/records/(\d+)", urlparse(self.path).path)
        if not match:
            self._json(404, {"error": "API route not found"})
            return
        try:
            data = self._body()
            payload = {field["key"]: str(data.get(field["key"], "")).strip()[:5000] for field in SPEC["fields"]}
            if not any(payload.values()):
                self._json(400, {"error": "Add at least one field before saving."})
                return
            with _db_lock, _session() as db:
                cur = db.execute("UPDATE records SET payload=?, updated_at=CURRENT_TIMESTAMP WHERE id=?", (json.dumps(payload, ensure_ascii=False), int(match.group(1))))
            self._json(200 if cur.rowcount else 404, {"updated": bool(cur.rowcount)})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("Serving " + SPEC["title"] + " at http://127.0.0.1:" + str(port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\nServer stopped.")
    finally:
        server.server_close()
