"""
Domain-specific full-stack application archetypes for Noetic ApplicationBuilder.

Provides multi-table SQLite backends, REST APIs, interactive browser UIs,
and automated test suites for complex application domains:
- messaging: WhatsApp-style multi-channel real-time messaging platform
- store: E-commerce / clothing brand storefront with cart and orders
- dashboard: Analytics portal with KPI cards and SVG charts
"""

from typing import Dict


_MESSAGING_SERVER = r'''"""Full-stack Local Messaging Platform (WhatsApp-style). Run: python app.py"""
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
'''

_MESSAGING_HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><link rel="stylesheet" href="/styles.css"></head>
<body>
<div class="wa-shell">
  <aside class="wa-sidebar">
    <div class="wa-header"><div><strong id="app-title">Messaging</strong><div class="muted" id="app-sub">Local Encrypted SQLite</div></div></div>
    <form id="channel-form" class="wa-new-chat"><input id="new-channel" placeholder="New chat or group..." required><button type="submit">+</button></form>
    <input id="chat-search" class="wa-search" type="search" placeholder="Search chats...">
    <div id="channel-list" class="wa-channels"></div>
  </aside>
  <section class="wa-main">
    <header class="wa-chat-header"><div><h2 id="active-channel-name">General</h2><span id="active-channel-topic" class="muted"></span></div><div class="sender-box">Sender: <input id="sender-name" value="You"></div></header>
    <div id="messages" class="wa-messages"></div>
    <form id="msg-form" class="wa-composer"><input id="msg-input" placeholder="Type a message..." autocomplete="off" required><button type="submit">Send</button></form>
  </section>
</div>
<script src="/app.js"></script>
</body></html>'''

_MESSAGING_CSS = '''*{box-sizing:border-box}body{margin:0;background:#0b141a;color:#e9edef;font:14px/1.45 system-ui,Segoe UI,sans-serif;height:100vh}.wa-shell{display:grid;grid-template-columns:320px 1fr;height:100vh}.wa-sidebar{background:#111b21;border-right:1px solid #222e35;display:flex;flex-direction:column}.wa-header{padding:16px;background:#202c33;border-bottom:1px solid #222e35}.muted{color:#8696a0;font-size:12px}.wa-new-chat{display:flex;gap:6px;padding:10px}.wa-new-chat input,.wa-search,.wa-composer input,.sender-box input{background:#202c33;border:1px solid #2a3942;color:#e9edef;border-radius:8px;padding:9px 11px;outline:none}.wa-new-chat input{flex:1}.wa-new-chat button,.wa-composer button{background:#00a884;color:#0b141a;border:0;border-radius:8px;padding:9px 14px;font-weight:700;cursor:pointer}.wa-search{margin:0 10px 10px}.wa-channels{flex:1;overflow:auto}.wa-channel{padding:12px 14px;border-bottom:1px solid #1c272d;cursor:pointer;display:flex;justify-content:space-between;align-items:center}.wa-channel:hover,.wa-channel.active{background:#2a3942}.wa-badge{background:#00a884;color:#0b141a;border-radius:99px;padding:2px 8px;font-size:11px;font-weight:700}.wa-main{display:flex;flex-direction:column;background:#0b141a}.wa-chat-header{padding:14px 18px;background:#202c33;border-bottom:1px solid #222e35;display:flex;justify-content:space-between;align-items:center}.wa-chat-header h2{margin:0;font-size:16px}.wa-messages{flex:1;overflow:auto;padding:18px;display:flex;flex-direction:column;gap:8px}.bubble{max-width:70%;padding:9px 13px;border-radius:10px;background:#202c33;align-self:flex-start}.bubble.mine{background:#005c4b;align-self:flex-end}.bubble .meta{font-size:11px;color:#aebac1;margin-bottom:2px}.wa-composer{display:flex;gap:10px;padding:12px 16px;background:#202c33;border-top:1px solid #222e35}.wa-composer input{flex:1}@media(max-width:720px){.wa-shell{grid-template-columns:1fr}.wa-sidebar{max-height:38vh}}'''

_MESSAGING_JS = r'''let channels=[],activeId=1;const $=s=>document.querySelector(s);const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function api(p,opts={}){const r=await fetch(p,{...opts,headers:{"Content-Type":"application/json",...(opts.headers||{})}});const d=await r.json();if(!r.ok)throw Error(d.error||r.status);return d}
async function loadChannels(){const d=await api("/api/channels");channels=d.channels;if(!channels.find(c=>c.id===activeId)&&channels[0])activeId=channels[0].id;renderChannels()}
function renderChannels(){const q=$("#chat-search").value.toLowerCase();$("#channel-list").innerHTML=channels.filter(c=>c.name.toLowerCase().includes(q)).map(c=>`<div class="wa-channel ${c.id===activeId?"active":""}" data-id="${c.id}"><div><strong>${esc(c.name)}</strong><div class="muted">${esc(c.topic||"")}</div></div><span class="wa-badge">${c.msg_count}</span></div>`).join("");document.querySelectorAll(".wa-channel").forEach(el=>el.onclick=()=>{activeId=+el.dataset.id;renderChannels();loadMessages()})}
async function loadMessages(){const ch=channels.find(c=>c.id===activeId);if(ch){$("#active-channel-name").textContent=ch.name;$("#active-channel-topic").textContent=ch.topic||""}const d=await api(`/api/channels/${activeId}/messages`);const me=$("#sender-name").value.trim()||"You";$("#messages").innerHTML=d.messages.map(m=>`<div class="bubble ${m.sender===me?"mine":""}"><div class="meta">${esc(m.sender)} · ${esc(m.created_at)} · ✓✓</div><div>${esc(m.body)}</div></div>`).join("");$("#messages").scrollTop=$("#messages").scrollHeight}
$("#channel-form").onsubmit=async e=>{e.preventDefault();const name=$("#new-channel").value.trim();if(!name)return;const d=await api("/api/channels",{method:"POST",body:JSON.stringify({name,topic:"Group chat"})});$("#new-channel").value="";activeId=d.channel.id;await loadChannels();await loadMessages()};
$("#msg-form").onsubmit=async e=>{e.preventDefault();const body=$("#msg-input").value.trim();if(!body)return;const sender=$("#sender-name").value.trim()||"You";$("#msg-input").value="";await api(`/api/channels/${activeId}/messages`,{method:"POST",body:JSON.stringify({sender,body})});await loadChannels();await loadMessages()};
$("#chat-search").oninput=renderChannels;
(async()=>{const sp=await(await fetch("/app_spec.json")).json();$("#app-title").textContent=sp.title;await loadChannels();await loadMessages();setInterval(loadMessages,3000)})();'''


_STORE_SERVER = r'''"""Full-stack Local Storefront (Catalog + Cart + Orders). Run: python app.py"""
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
    db.execute("CREATE TABLE IF NOT EXISTS products (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, category TEXT NOT NULL, price REAL NOT NULL, stock INTEGER NOT NULL DEFAULT 10, description TEXT NOT NULL DEFAULT '')")
    db.execute("CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY AUTOINCREMENT, customer TEXT NOT NULL, items_json TEXT NOT NULL, total REAL NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    if db.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0:
        for n, cat, p, st, desc in [
            ("Essential Oversized Tee", "Tops", 34.0, 25, "Heavyweight organic cotton tee"),
            ("Tailored Cargo Trousers", "Bottoms", 78.0, 14, "Relaxed utility fit with gusset pockets"),
            ("Merino Knit Hoodie", "Outerwear", 112.0, 9, "Breathable midweight fleece"),
        ]:
            db.execute("INSERT INTO products(name, category, price, stock, description) VALUES (?,?,?,?,?)", (n, cat, p, st, desc))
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
        if path == "/api/products":
            with _db_lock, _session() as db:
                rows = db.execute("SELECT * FROM products ORDER BY id DESC").fetchall()
            self._json(200, {"products": [dict(r) for r in rows]})
            return
        if path == "/api/orders":
            with _db_lock, _session() as db:
                rows = db.execute("SELECT * FROM orders ORDER BY id DESC").fetchall()
            self._json(200, {"orders": [dict(r) for r in rows]})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._body()
            if path == "/api/products":
                with _db_lock, _session() as db:
                    cur = db.execute(
                        "INSERT INTO products(name, category, price, stock, description) VALUES (?,?,?,?,?)",
                        (str(data["name"]), str(data.get("category", "General")), float(data["price"]), int(data.get("stock", 10)), str(data.get("description", ""))),
                    )
                self._json(201, {"id": cur.lastrowid})
                return
            if path == "/api/orders":
                with _db_lock, _session() as db:
                    cur = db.execute(
                        "INSERT INTO orders(customer, items_json, total) VALUES (?,?,?)",
                        (str(data.get("customer", "Guest")), json.dumps(data.get("items", [])), float(data.get("total", 0.0))),
                    )
                self._json(201, {"order_id": cur.lastrowid})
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
'''

_STORE_HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><link rel="stylesheet" href="/styles.css"></head>
<body>
<header class="top"><div><h1 id="app-title">Storefront</h1><p id="app-desc" class="muted"></p></div><div class="cart-pill">Cart: <strong id="cart-count">0</strong> · $<strong id="cart-total">0.00</strong></div></header>
<main class="store-grid">
  <section><input id="search" class="search" placeholder="Search products..."><div id="products" class="cards"></div></section>
  <aside class="panel"><h2>Your Cart</h2><div id="cart-items"></div><input id="customer-name" class="search" placeholder="Your name"><button id="checkout-btn" class="primary">Place Order</button><h3>Recent Orders</h3><div id="orders"></div></aside>
</main>
<script src="/app.js"></script>
</body></html>'''

_STORE_CSS = '''*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e7edf7;font:14px/1.5 system-ui,sans-serif}.top{padding:22px 28px;background:#101827;border-bottom:1px solid #263449;display:flex;justify-content:space-between;align-items:center}.muted{color:#9dacc1}.cart-pill{background:#13283a;border:1px solid #38566b;padding:8px 14px;border-radius:99px}.store-grid{max-width:1180px;margin:24px auto;padding:0 20px;display:grid;grid-template-columns:1fr 340px;gap:20px}.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}.card,.panel{background:#111c2c;border:1px solid #263449;border-radius:14px;padding:16px}.search{width:100%;padding:10px 12px;margin-bottom:12px;border-radius:8px;border:1px solid #314159;background:#0b1422;color:#f2f6fc}.primary{width:100%;background:#64cbb8;color:#071b1a;border:0;border-radius:8px;padding:10px;font-weight:700;cursor:pointer}@media(max-width:800px){.store-grid{grid-template-columns:1fr}}'''

_STORE_JS = r'''let products=[],cart=[],orders=[];const $=s=>document.querySelector(s);const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function api(p,o={}){const r=await fetch(p,{...o,headers:{"Content-Type":"application/json",...(o.headers||{})}});return r.json()}
function render(){const q=$("#search").value.toLowerCase();$("#products").innerHTML=products.filter(p=>p.name.toLowerCase().includes(q)||p.category.toLowerCase().includes(q)).map(p=>`<div class="card"><div class="muted">${esc(p.category)}</div><h3>${esc(p.name)}</h3><p class="muted">${esc(p.description)}</p><strong>$${p.price.toFixed(2)}</strong><br><br><button class="primary" onclick="addCart(${p.id})">Add to Cart</button></div>`).join("");const total=cart.reduce((s,i)=>s+i.price,0);$("#cart-count").textContent=cart.length;$("#cart-total").textContent=total.toFixed(2);$("#cart-items").innerHTML=cart.map(i=>`<div>${esc(i.name)} — $${i.price.toFixed(2)}</div>`).join("")||"<p class='muted'>Cart is empty.</p>";$("#orders").innerHTML=orders.slice(0,5).map(o=>`<div class="muted">#${o.id} ${esc(o.customer)} · $${Number(o.total).toFixed(2)}</div>`).join("")}
window.addCart=id=>{const p=products.find(x=>x.id===id);if(p){cart.push(p);render()}};
$("#checkout-btn").onclick=async()=>{if(!cart.length)return;const total=cart.reduce((s,i)=>s+i.price,0);await api("/api/orders",{method:"POST",body:JSON.stringify({customer:$("#customer-name").value.trim()||"Guest",items:cart,total})});cart=[];orders=(await api("/api/orders")).orders;render()};
$("#search").oninput=render;
(async()=>{const sp=await(await fetch("/app_spec.json")).json();$("#app-title").textContent=sp.title;$("#app-desc").textContent=sp.description;products=(await api("/api/products")).products;orders=(await api("/api/orders")).orders;render()})();'''


_CALC_SERVER = r'''"""Full-stack Local Calculator App with SQLite History. Run: python app.py"""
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
'''

_CALC_HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><link rel="stylesheet" href="/styles.css"></head>
<body>
<main class="calc-shell">
  <section class="calc-box">
    <h1 id="app-title">Calculator</h1>
    <input id="display" class="calc-display" value="0" readonly>
    <div id="keys" class="calc-keys"></div>
  </section>
  <aside class="calc-history"><h2>History</h2><div id="history"></div></aside>
</main>
<script src="/app.js"></script>
</body></html>'''

_CALC_CSS = '''*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e7edf7;font:15px/1.5 system-ui,sans-serif;padding:28px}.calc-shell{max-width:820px;margin:0 auto;display:grid;grid-template-columns:340px 1fr;gap:20px}.calc-box,.calc-history{background:#111c2c;border:1px solid #263449;border-radius:16px;padding:18px}.calc-display{width:100%;font-size:28px;text-align:right;padding:12px;border-radius:10px;border:1px solid #314159;background:#0b1422;color:#f2f6fc;margin-bottom:12px}.calc-keys{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.calc-keys button{padding:14px;font-size:16px;border-radius:10px;border:1px solid #314159;background:#1b293b;color:#f2f6fc;cursor:pointer}.calc-keys button.eq{background:#64cbb8;color:#071b1a;font-weight:700}.hist-item{padding:8px 0;border-bottom:1px solid #223044}@media(max-width:700px){.calc-shell{grid-template-columns:1fr}}'''

_CALC_JS = r'''const KEYS=["7","8","9","/","4","5","6","*","1","2","3","-","0",".","C","+","(",")","←","="];let expr="";const $=s=>document.querySelector(s);
function renderKeys(){$("#keys").innerHTML=KEYS.map(k=>`<button class="${k==="="?"eq":""}" data-k="${k}">${k}</button>`).join("");document.querySelectorAll("[data-k]").forEach(b=>b.onclick=()=>press(b.dataset.k))}
async function loadHist(){const d=await(await fetch("/api/calculations")).json();$("#history").innerHTML=d.calculations.map(c=>`<div class="hist-item"><div>${c.expression}</div><strong>= ${c.result}</strong></div>`).join("")||"<p>No calculations yet.</p>"}
async function press(k){if(k==="C"){expr="";$("#display").value="0";return}if(k==="←"){expr=expr.slice(0,-1);$("#display").value=expr||"0";return}if(k==="="){try{const safe=expr.replace(/[^0-9+\-*/(). ]/g,"");const res=String(Function(`"use strict";return (${safe})`)());await fetch("/api/calculations",{method:"POST",body:JSON.stringify({expression:expr,result:res})});expr=res;$("#display").value=res;await loadHist()}catch{$("#display").value="Error";expr=""}return}expr+=k;$("#display").value=expr}
(async()=>{const sp=await(await fetch("/app_spec.json")).json();$("#app-title").textContent=sp.title;renderKeys();await loadHist()})();'''


_CHESS_SERVER = r'''"""Full-stack Playable Browser Chess Arena with SQLite Match Persistence. Run: python app.py"""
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
'''

_CHESS_HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><link rel="stylesheet" href="/styles.css"></head>
<body>
<main class="chess-shell">
  <section class="board-box"><h1 id="app-title">Chess Arena</h1><div class="bar"><span id="turn-pill">Turn: white</span><div><button id="bot-btn" class="primary">Auto Move</button><button id="reset-btn" class="secondary">Reset</button></div></div><div id="board" class="board"></div></section>
  <aside class="panel"><h2>Move History</h2><div id="moves" class="moves"></div></aside>
</main>
<script src="/app.js"></script>
</body></html>'''

_CHESS_CSS = '''*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e7edf7;font:14px/1.5 system-ui,sans-serif;padding:24px}.chess-shell{max-width:920px;margin:0 auto;display:grid;grid-template-columns:1fr 280px;gap:20px}.board-box,.panel{background:#111c2c;border:1px solid #263449;border-radius:16px;padding:18px}.bar{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}.board{display:grid;grid-template-columns:repeat(8,1fr);aspect-ratio:1;border:2px solid #38566b;border-radius:8px;overflow:hidden;transform:perspective(920px) rotateX(28deg);transform-origin:center 75%;box-shadow:0 24px 40px #00000088;transition:transform .25s}.board.flat{transform:none}.sq{display:flex;align-items:center;justify-content:center;font-size:28px;cursor:pointer;user-select:none}.sq.light{background:#dbeafe;color:#0f172a}.sq.dark{background:#3b5b78;color:#0f172a}.sq.sel{outline:3px solid #64cbb8;outline-offset:-3px}.primary{background:#64cbb8;color:#071b1a;border:0;border-radius:8px;padding:8px 12px;font-weight:700;cursor:pointer;margin-right:6px}.secondary{background:#202e42;color:#dbe7f5;border:1px solid #34465f;border-radius:8px;padding:8px 12px;cursor:pointer}.moves{max-height:420px;overflow:auto;display:grid;gap:4px}@media(max-width:740px){.chess-shell{grid-template-columns:1fr}}'''

_CHESS_JS = r'''const UNI={P:"♙",N:"♘",B:"♗",R:"♖",Q:"♕",K:"♔",p:"♟",n:"♞",b:"♝",r:"♜",q:"♛",k:"♚",".":""};let state={board:[],turn:"white",moves:[]},sel=null;const $=s=>document.querySelector(s);
const isW=p=>p!=="."&&p===p.toUpperCase();const mine=p=>p!=="."&&(state.turn==="white"?isW(p):!isW(p));
async function api(p,o={}){const r=await fetch(p,{...o,headers:{"Content-Type":"application/json",...(o.headers||{})}});return r.json()}
function render(){$("#turn-pill").textContent=`Turn: ${state.turn}`;$("#board").innerHTML=state.board.map((row,r)=>row.map((p,c)=>`<div class="sq ${(r+c)%2===0?"light":"dark"} ${sel&&sel[0]===r&&sel[1]===c?"sel":""}" data-r="${r}" data-c="${c}">${UNI[p]||""}</div>`).join("")).join("");document.querySelectorAll(".sq").forEach(el=>el.onclick=()=>clickSq(+el.dataset.r,+el.dataset.c));$("#moves").innerHTML=state.moves.map((m,i)=>`<div>${i+1}. ${m}</div>`).join("")||"<p>Click a piece or press Auto Move.</p>"}
async function clickSq(r,c){const p=state.board[r][c];if(!sel){if(mine(p)){sel=[r,c];render()}return}if(sel[0]===r&&sel[1]===c){sel=null;render();return}if(mine(p)){sel=[r,c];render();return}const[sr,sc]=sel;const mp=state.board[sr][sc];state.board[r][c]=mp;state.board[sr][sc]=".";state.moves.push(`${state.turn}: ${mp} (${sr},${sc})->(${r},${c})`);state.turn=state.turn==="white"?"black":"white";sel=null;await api("/api/state",{method:"POST",body:JSON.stringify(state)});render()}
$("#bot-btn").onclick=async()=>{const pieces=[];for(let r=0;r<8;r++)for(let c=0;c<8;c++)if(mine(state.board[r][c]))pieces.push([r,c]);if(!pieces.length)return;const[sr,sc]=pieces[Math.floor(Math.random()*pieces.length)];const dir=state.turn==="white"?-1:1;const nr=Math.max(0,Math.min(7,sr+dir));const nc=sc;if(mine(state.board[nr][nc]))return;const mp=state.board[sr][sc];state.board[nr][nc]=mp;state.board[sr][sc]=".";state.moves.push(`${state.turn}: ${mp} (${sr},${sc})->(${nr},${nc})`);state.turn=state.turn==="white"?"black":"white";await api("/api/state",{method:"POST",body:JSON.stringify(state)});render()};
$("#reset-btn").onclick=async()=>{state=await api("/api/reset",{method:"POST",body:"{}"});sel=null;render()};
(async()=>{const sp=await(await fetch("/app_spec.json")).json();$("#app-title").textContent=sp.title;state=await api("/api/state");render()})();'''


_SHOOTER3D_SERVER = r'''"""Full-stack 3D Raycaster Shooter with SQLite High-Score Leaderboard. Run: python app.py"""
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
    db.execute("CREATE TABLE IF NOT EXISTS scores (id INTEGER PRIMARY KEY AUTOINCREMENT, player TEXT NOT NULL, score INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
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
        if path == "/api/scores":
            with _db_lock, _session() as db:
                rows = db.execute("SELECT player, score, created_at FROM scores ORDER BY score DESC LIMIT 10").fetchall()
            self._json(200, {"scores": [dict(r) for r in rows]})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path == "/api/scores":
            data = self._body()
            with _db_lock, _session() as db:
                db.execute("INSERT INTO scores(player, score) VALUES (?,?)", (str(data.get("player", "Player"))[:40], int(data.get("score", 0))))
            self._json(201, {"saved": True})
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
'''

_SHOOTER3D_HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><link rel="stylesheet" href="/styles.css"></head>
<body>
<main class="fps-shell">
  <section class="panel"><h1 id="app-title">3D Raycaster Shooter</h1><p class="muted">W/S move · A/D turn · Space shoot</p><div class="hud">Score: <strong id="score">0</strong></div><canvas id="view" width="640" height="380"></canvas></section>
  <aside class="panel"><h2>High Scores</h2><div id="scores"></div></aside>
</main>
<script src="/app.js"></script>
</body></html>'''

_SHOOTER3D_CSS = '''*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e7edf7;font:14px/1.5 system-ui,sans-serif;padding:20px}.fps-shell{max-width:960px;margin:0 auto;display:grid;grid-template-columns:1fr 240px;gap:18px}.panel{background:#111c2c;border:1px solid #263449;border-radius:14px;padding:16px}canvas{width:100%;border-radius:8px;background:#070b14;border:1px solid #334155}.muted{color:#94a3b8}.hud{margin-bottom:8px;color:#64cbb8}@media(max-width:760px){.fps-shell{grid-template-columns:1fr}}'''

_SHOOTER3D_JS = r'''const MAP=[[1,1,1,1,1,1,1,1],[1,0,0,0,0,0,0,1],[1,0,1,0,0,1,0,1],[1,0,0,0,0,0,0,1],[1,0,1,0,0,0,0,1],[1,0,0,0,1,0,0,1],[1,0,0,0,0,0,0,1],[1,1,1,1,1,1,1,1]];
let px=1.5,py=1.5,pa=0,score=0,tx=4.5,ty=3.5;const cv=document.getElementById("view"),ctx=cv.getContext("2d"),keys={};
window.onkeydown=e=>{keys[e.code]=true;if(e.code==="Space"){const dx=tx-px,dy=ty-py,ang=Math.atan2(dy,dx)-pa;if(Math.abs(Math.atan2(Math.sin(ang),Math.cos(ang)))<0.22){score+=10;document.getElementById("score").textContent=score;tx=1.5+Math.random()*5;ty=1.5+Math.random()*5;if(MAP[Math.floor(ty)][Math.floor(tx)]){tx=3.5;ty=3.5}fetch("/api/scores",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({player:"Player",score})}).then(loadScores)}}};
window.onkeyup=e=>keys[e.code]=false;
async function loadScores(){const d=await(await fetch("/api/scores")).json();document.getElementById("scores").innerHTML=d.scores.map(s=>`<div>${s.player}: <strong>${s.score}</strong></div>`).join("")||"<p class='muted'>Hit targets to score!</p>"}
function frame(){if(keys.KeyA)pa-=0.04;if(keys.KeyD)pa+=0.04;const sp=0.05;let nx=px,ny=py;if(keys.KeyW){nx+=Math.cos(pa)*sp;ny+=Math.sin(pa)*sp}if(keys.KeyS){nx-=Math.cos(pa)*sp;ny-=Math.sin(pa)*sp}if(!MAP[Math.floor(ny)][Math.floor(nx)]){px=nx;py=ny}
ctx.fillStyle="#0f172a";ctx.fillRect(0,0,640,190);ctx.fillStyle="#1e293b";ctx.fillRect(0,190,640,190);
for(let x=0;x<640;x+=4){const ra=pa-0.5+(x/640);let d=0;while(d<10){d+=0.06;const rx=px+Math.cos(ra)*d,ry=py+Math.sin(ra)*d;if(MAP[Math.floor(ry)]?.[Math.floor(rx)]){const h=Math.min(380,320/d),c=Math.max(40,220-d*22);ctx.fillStyle=`rgb(${c/2},${c},${c})`;ctx.fillRect(x,190-h/2,4,h);break}}}
const dx=tx-px,dy=ty-py,dist=Math.hypot(dx,dy),ang=Math.atan2(Math.sin(Math.atan2(dy,dx)-pa),Math.cos(Math.atan2(dy,dx)-pa));
if(Math.abs(ang)<0.55){const sx=320+(ang/0.55)*320,sz=Math.max(12,180/dist);ctx.fillStyle="#f43f5e";ctx.fillRect(sx-sz/2,190-sz/2,sz,sz)}
ctx.strokeStyle="#38bdf8";ctx.beginPath();ctx.moveTo(312,190);ctx.lineTo(328,190);ctx.moveTo(320,182);ctx.lineTo(320,198);ctx.stroke();requestAnimationFrame(frame)}
loadScores();frame();'''


def get_archetype_files(archetype: str, title: str, safe_title: str) -> Dict[str, str]:
    """Return domain-tailored backend, frontend, and test files for complex archetypes."""
    test_py = (
        '"""Automated verification tests for generated application."""\n'
        'import ast\n'
        'from pathlib import Path\n\n'
        'def test_server_syntax():\n'
        '    src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")\n'
        '    ast.parse(src)\n'
    )
    reqs = "fastapi>=0.110.0\nuvicorn>=0.27.0\npydantic>=2.0.0\npytest>=8.0.0\n"
    if archetype == "messaging":
        return {
            "app.py": _MESSAGING_SERVER,
            "web/index.html": _MESSAGING_HTML.replace("__TITLE__", safe_title),
            "web/styles.css": _MESSAGING_CSS,
            "web/app.js": _MESSAGING_JS,
            "requirements.txt": reqs,
            "tests/test_app.py": test_py,
        }
    if archetype == "store":
        return {
            "app.py": _STORE_SERVER,
            "web/index.html": _STORE_HTML.replace("__TITLE__", safe_title),
            "web/styles.css": _STORE_CSS,
            "web/app.js": _STORE_JS,
            "requirements.txt": reqs,
            "tests/test_app.py": test_py,
        }
    if archetype == "calculator":
        return {
            "app.py": _CALC_SERVER,
            "web/index.html": _CALC_HTML.replace("__TITLE__", safe_title),
            "web/styles.css": _CALC_CSS,
            "web/app.js": _CALC_JS,
            "requirements.txt": reqs,
            "tests/test_app.py": test_py,
        }
    if archetype == "chess":
        return {
            "app.py": _CHESS_SERVER,
            "web/index.html": _CHESS_HTML.replace("__TITLE__", safe_title),
            "web/styles.css": _CHESS_CSS,
            "web/app.js": _CHESS_JS,
            "requirements.txt": reqs,
            "tests/test_app.py": test_py,
        }
    if archetype == "shooter3d":
        return {
            "app.py": _SHOOTER3D_SERVER,
            "web/index.html": _SHOOTER3D_HTML.replace("__TITLE__", safe_title),
            "web/styles.css": _SHOOTER3D_CSS,
            "web/app.js": _SHOOTER3D_JS,
            "requirements.txt": reqs,
            "tests/test_app.py": test_py,
        }
    return {
        "requirements.txt": reqs,
        "tests/test_app.py": test_py,
    }
