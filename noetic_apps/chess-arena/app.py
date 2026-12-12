"""Full-stack Playable Browser Chess Arena with SQLite Match Persistence. Run: python app.py"""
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
DEFAULT_BOARD = [
    list("rnbqkbnr"), list("pppppppp"), ["."] * 8, ["."] * 8,
    ["."] * 8, ["."] * 8, list("PPPPPPPP"), list("RNBQKBNR"),
]


def _connect():
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS matches (id INTEGER PRIMARY KEY AUTOINCREMENT, board_json TEXT NOT NULL, turn TEXT NOT NULL DEFAULT 'white', moves_json TEXT NOT NULL DEFAULT '[]', updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    if db.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 0:
        db.execute("INSERT INTO matches(board_json, turn, moves_json) VALUES (?, 'white', '[]')", (json.dumps(DEFAULT_BOARD),))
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
        if path == "/api/state":
            with _db_lock, _session() as db:
                row = db.execute("SELECT * FROM matches ORDER BY id DESC LIMIT 1").fetchone()
            self._json(200, {"board": json.loads(row["board_json"]), "turn": row["turn"], "moves": json.loads(row["moves_json"])})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._body()
            if path == "/api/state":
                with _db_lock, _session() as db:
                    db.execute(
                        "UPDATE matches SET board_json=?, turn=?, moves_json=?, updated_at=CURRENT_TIMESTAMP WHERE id=(SELECT MAX(id) FROM matches)",
                        (json.dumps(data["board"]), str(data["turn"]), json.dumps(data.get("moves", []))),
                    )
                self._json(200, {"saved": True})
                return
            if path == "/api/reset":
                with _db_lock, _session() as db:
                    db.execute(
                        "UPDATE matches SET board_json=?, turn='white', moves_json='[]', updated_at=CURRENT_TIMESTAMP WHERE id=(SELECT MAX(id) FROM matches)",
                        (json.dumps(DEFAULT_BOARD),),
                    )
                self._json(200, {"board": DEFAULT_BOARD, "turn": "white", "moves": []})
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
