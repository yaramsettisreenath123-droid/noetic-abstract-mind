"""Full-stack Local Messaging Platform (WhatsApp-style). Run: python app.py"""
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


def _connect():
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute(
        "CREATE TABLE IF NOT EXISTS channels ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, "
        "topic TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS messages ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, channel_id INTEGER NOT NULL, "
        "sender TEXT NOT NULL, body TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'sent', "
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "FOREIGN KEY(channel_id) REFERENCES channels(id) ON DELETE CASCADE)"
    )
    count = db.execute("SELECT COUNT(*) FROM channels").fetchone()[0]
    if count == 0:
        db.execute("INSERT INTO channels(name, topic) VALUES ('General', 'Main group chat')")
        db.execute("INSERT INTO channels(name, topic) VALUES ('Team Updates', 'Project & release notes')")
        db.execute("INSERT INTO messages(channel_id, sender, body) VALUES (1, 'Noetic', 'Welcome to your local messaging platform!')")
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
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        size = int(self.headers.get("Content-Length", "0"))
        if size > 2_000_000:
            raise ValueError("Request body too large.")
        return json.loads(self.rfile.read(size).decode("utf-8") or "{}")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/app_spec.json":
            self._json(200, SPEC)
            return
        if path == "/api/channels":
            with _db_lock, _session() as db:
                rows = db.execute(
                    "SELECT c.id, c.name, c.topic, COUNT(m.id) AS msg_count "
                    "FROM channels c LEFT JOIN messages m ON m.channel_id = c.id "
                    "GROUP BY c.id ORDER BY c.id ASC"
                ).fetchall()
            self._json(200, {"channels": [dict(r) for r in rows]})
            return
        m = re.fullmatch(r"/api/channels/(\d+)/messages", path)
        if m:
            cid = int(m.group(1))
            with _db_lock, _session() as db:
                rows = db.execute(
                    "SELECT id, channel_id, sender, body, status, created_at "
                    "FROM messages WHERE channel_id=? ORDER BY id ASC",
                    (cid,),
                ).fetchall()
            self._json(200, {"messages": [dict(r) for r in rows]})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._body()
            if path == "/api/channels":
                name = str(data.get("name", "")).strip()[:80]
                topic = str(data.get("topic", "")).strip()[:200]
                if not name:
                    self._json(400, {"error": "Channel name is required."})
                    return
                with _db_lock, _session() as db:
                    cur = db.execute("INSERT INTO channels(name, topic) VALUES (?, ?)", (name, topic))
                    row = db.execute("SELECT id, name, topic FROM channels WHERE id=?", (cur.lastrowid,)).fetchone()
                self._json(201, {"channel": dict(row)})
                return
            m = re.fullmatch(r"/api/channels/(\d+)/messages", path)
            if m:
                cid = int(m.group(1))
                sender = str(data.get("sender", "You")).strip()[:60] or "You"
                body = str(data.get("body", "")).strip()[:4000]
                if not body:
                    self._json(400, {"error": "Message body cannot be empty."})
                    return
                with _db_lock, _session() as db:
                    cur = db.execute(
                        "INSERT INTO messages(channel_id, sender, body, status) VALUES (?, ?, ?, 'delivered')",
                        (cid, sender, body),
                    )
                    row = db.execute("SELECT id, channel_id, sender, body, status, created_at FROM messages WHERE id=?", (cur.lastrowid,)).fetchone()
                self._json(201, {"message": dict(row)})
                return
            self._json(404, {"error": "API route not found"})
        except Exception as exc:
            self._json(400, {"error": str(exc)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("Serving " + SPEC["title"] + " at http://127.0.0.1:" + str(port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
