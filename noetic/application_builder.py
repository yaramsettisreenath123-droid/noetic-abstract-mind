"""Local-first web application scaffolder connected to Noetic's coding core.

The generated apps use Python's standard library and a browser UI. They include
SQLite-backed records, JSON/CSV import and export, and opt-in read-only API
connectors configured with environment variables rather than embedded secrets.
"""

import ast
from html import escape
import json
import os
import re
import socket
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from .core import NoeticMind


_SERVER = r'''"""Generated local-first application server. Run: python app.py"""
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
'''

_HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#101827"><title>__TITLE__</title><link rel="stylesheet" href="/styles.css"></head>
<body><header class="top"><div><p class="eyebrow">LOCAL FIRST · YOUR DATA STAYS HERE</p><h1 id="app-title"></h1><p id="app-description" class="muted"></p></div><span class="badge" id="connection-state">Connecting…</span></header>
<main><section class="panel"><div class="section-title"><div><p class="eyebrow">WORKSPACE</p><h2 id="form-title">Add a record</h2></div><span id="record-count" class="muted">0 records</span></div><form id="record-form"><div id="fields" class="fields"></div><div class="actions"><button type="submit" class="primary">Save record</button><button type="button" id="cancel-edit" class="secondary hidden">Cancel edit</button></div></form></section>
<section class="panel"><div class="section-title"><div><p class="eyebrow">YOUR DATA</p><h2 id="entity-title">Records</h2></div><div class="actions"><label class="file-button secondary">Import JSON/CSV<input id="import-file" type="file" accept=".json,.csv,application/json,text/csv"></label><button id="export-json" class="secondary">Export JSON</button><button id="export-csv" class="secondary">Export CSV</button></div></div><input id="search" class="search" type="search" placeholder="Search records…"><div id="records" class="records"></div></section>
</main><div id="toast" role="status" class="toast"></div><script src="/app.js"></script></body></html>'''

_CSS = '''*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e7edf7;font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}.top{padding:42px max(22px,calc((100vw - 1050px)/2));display:flex;justify-content:space-between;align-items:center;gap:20px;background:radial-gradient(ellipse at 10% 0,#1c3d59 0,transparent 60%),#101827;border-bottom:1px solid #263449}h1{font-size:clamp(2rem,5vw,3.5rem);line-height:1.08;margin:8px 0}h2{font-size:1.3rem;margin:0}.eyebrow{color:#7bc7bd;font-size:.7rem;font-weight:800;letter-spacing:.16em;margin:0}.muted{color:#9dacc1;margin:.4rem 0}.badge{border:1px solid #38566b;background:#13283a;border-radius:99px;padding:7px 12px;color:#a4e3d8;font-size:.8rem;white-space:nowrap}main{max-width:1050px;margin:26px auto;padding:0 20px 70px;display:grid;gap:18px}.panel{background:#111c2c;border:1px solid #263449;border-radius:16px;padding:22px;box-shadow:0 12px 34px #03081255}.section-title{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:18px}.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}.field{display:grid;gap:6px;color:#b9c7d9;font-size:.85rem}.field input,.field textarea,.search{width:100%;border:1px solid #314159;border-radius:9px;padding:11px 12px;background:#0b1422;color:#f2f6fc;font:inherit;outline:none}.field input:focus,.field textarea:focus,.search:focus{border-color:#68cabb}.field textarea{min-height:90px;resize:vertical}.actions{display:flex;align-items:center;flex-wrap:wrap;gap:8px}.primary,.secondary,.file-button{border:0;border-radius:9px;padding:10px 14px;font:600 .86rem system-ui;cursor:pointer}.primary{background:#64cbb8;color:#071b1a}.secondary,.file-button{background:#202e42;color:#dbe7f5;border:1px solid #34465f}.primary:hover{background:#83ddcd}.secondary:hover,.file-button:hover{background:#2b3d55}.file-button input{display:none}.search{margin-bottom:14px}.records{display:grid;gap:9px}.record{display:flex;justify-content:space-between;gap:14px;align-items:flex-start;border:1px solid #26364c;background:#0e1827;border-radius:11px;padding:14px}.record h3{margin:0 0 5px;font-size:1rem}.record p{margin:3px 0;color:#a9b8cb;white-space:pre-wrap;overflow-wrap:anywhere}.record small{color:#71849c}.record-actions{display:flex;gap:7px;flex-shrink:0}.record-actions button{background:#1b293b;border:1px solid #34465f;color:#dbe7f5;padding:7px 9px;border-radius:7px;cursor:pointer}.record-actions .danger{color:#ffb1a8}.empty{padding:20px;text-align:center;color:#8d9db2;border:1px dashed #34465f;border-radius:10px}.hidden{display:none!important}.toast{position:fixed;bottom:20px;left:50%;transform:translate(-50%,20px);opacity:0;pointer-events:none;background:#daf7ee;color:#102923;padding:10px 16px;border-radius:9px;transition:.2s}.toast.show{opacity:1;transform:translate(-50%,0)}@media(max-width:640px){.top{align-items:flex-start;flex-direction:column;padding-top:28px;padding-bottom:28px}.panel{padding:17px}.record{flex-direction:column}.section-title{align-items:flex-start;flex-direction:column}}'''

_JS = r'''const SPEC_URL="/app_spec.json";let spec,records=[],editing=null;const $=s=>document.querySelector(s);const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function toast(s){const el=$("#toast");el.textContent=s;el.classList.add("show");setTimeout(()=>el.classList.remove("show"),2400)}
async function api(path,options={}){const r=await fetch(path,{...options,headers:{"Content-Type":"application/json",...(options.headers||{})}});const d=await r.json();if(!r.ok)throw Error(d.error||`HTTP ${r.status}`);return d}
function renderForm(){$("#fields").innerHTML=spec.fields.map(f=>`<label class="field">${esc(f.label)}${f.multiline?`<textarea name="${esc(f.key)}" maxlength="5000"></textarea>`:`<input name="${esc(f.key)}" maxlength="5000" ${f.type?`type="${esc(f.type)}"`:""}>`}</label>`).join("")}
function render(){const q=$("#search").value.toLowerCase();const shown=records.filter(r=>JSON.stringify(r).toLowerCase().includes(q));$("#record-count").textContent=`${records.length} ${spec.entity.toLowerCase()}`;$("#records").innerHTML=shown.length?shown.map(r=>{const first=spec.fields.find(f=>r[f.key]);const title=first?r[first.key]:`Record #${r.id}`;return `<article class="record"><div><h3>${esc(title)}</h3>${spec.fields.filter(f=>f.key!==first?.key&&r[f.key]).map(f=>`<p><strong>${esc(f.label)}:</strong> ${esc(r[f.key])}</p>`).join("")}<small>Saved ${esc(r.updated_at||r.created_at||"")}</small></div><div class="record-actions"><button data-edit="${r.id}">Edit</button><button class="danger" data-delete="${r.id}">Delete</button></div></article>`}).join(""):`<div class="empty">${q?"No matching records.":`No ${esc(spec.entity.toLowerCase())} yet. Add one above or import a JSON/CSV file.`}</div>`;$("#records").querySelectorAll("[data-delete]").forEach(b=>b.onclick=()=>removeRecord(+b.dataset.delete));$("#records").querySelectorAll("[data-edit]").forEach(b=>b.onclick=()=>editRecord(+b.dataset.edit))}
async function refresh(){const d=await api("/api/records");records=d.records;render()}
async function removeRecord(id){if(!confirm("Delete this record?"))return;try{await api(`/api/records/${id}`,{method:"DELETE"});await refresh();toast("Record deleted") }catch(e){toast(e.message)}}
function editRecord(id){const r=records.find(x=>x.id===id);if(!r)return;editing=id;for(const f of spec.fields)$("[name=\""+CSS.escape(f.key)+"\"]").value=r[f.key]||"";$("#form-title").textContent="Edit record";$("#cancel-edit").classList.remove("hidden");window.scrollTo({top:0,behavior:"smooth"})}
function csvParse(text){const rows=[];let row=[],cell="",quoted=false;for(let i=0;i<text.length;i++){const c=text[i];if(quoted&&c==='"'&&text[i+1]==='"'){cell+='"';i++}else if(c==='"')quoted=!quoted;else if(c===","&&!quoted){row.push(cell);cell=""}else if((c==="\n"||c==="\r")&&!quoted){if(c==="\r"&&text[i+1]==="\n")i++;row.push(cell);if(row.some(Boolean))rows.push(row);row=[];cell=""}else cell+=c}row.push(cell);if(row.some(Boolean))rows.push(row);if(!rows.length)return[];const headers=rows.shift().map(s=>s.trim());return rows.map(r=>Object.fromEntries(headers.map((h,i)=>[h,(r[i]||"").trim()]))) }
async function importFile(file){try{const text=await file.text();const incoming=file.name.toLowerCase().endsWith(".json")?JSON.parse(text):csvParse(text);if(!Array.isArray(incoming))throw Error("JSON import must be an array of records.");const mapping=incoming.map(row=>Object.fromEntries(spec.fields.map(f=>[f.key,row[f.key]??row[f.label]??""])));const d=await api("/api/import",{method:"POST",body:JSON.stringify({records:mapping})});await refresh();toast(`Imported ${d.imported} records`)}catch(e){toast("Import failed: "+e.message)}}
function download(name,text,type){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();URL.revokeObjectURL(a.href)}
async function start(){spec=await (await fetch(SPEC_URL)).json();document.title=spec.title;$("#app-title").textContent=spec.title;$("#app-description").textContent=spec.description;$("#entity-title").textContent=spec.entity;renderForm();$("#record-form").onsubmit=async e=>{e.preventDefault();const data=Object.fromEntries(new FormData(e.currentTarget));try{await api(editing?`/api/records/${editing}`:"/api/records",{method:editing?"PUT":"POST",body:JSON.stringify(data)});e.currentTarget.reset();editing=null;$("#form-title").textContent="Add a record";$("#cancel-edit").classList.add("hidden");await refresh();toast("Saved locally")}catch(err){toast(err.message)}};$("#cancel-edit").onclick=()=>{editing=null;$("#record-form").reset();$("#form-title").textContent="Add a record";$("#cancel-edit").classList.add("hidden")};$("#search").oninput=render;$("#import-file").onchange=e=>{if(e.target.files[0])importFile(e.target.files[0]);e.target.value=""};$("#export-json").onclick=()=>download("records.json",JSON.stringify(records.map(({id,created_at,updated_at,...x})=>x),null,2),"application/json");$("#export-csv").onclick=()=>{const q=v=>`"${String(v??"").replace(/"/g,'""')}"`;download("records.csv",[spec.fields.map(f=>q(f.label)).join(","),...records.map(r=>spec.fields.map(f=>q(r[f.key])).join(","))].join("\r\n"),"text/csv")};await refresh()}
start().catch(e=>{console.error(e);toast("Could not load app: "+e.message)});'''


class ApplicationBuilder:
    """Create, inspect and index practical full-stack starter applications."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    @staticmethod
    def _slug(value: str) -> str:
        clean = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
        return (clean[:48].strip("-") or "noetic-app")

    @staticmethod
    def _fields(spec: str) -> tuple[str, List[Dict[str, Any]]]:
        lower = spec.lower()
        if any(term in lower for term in ("todo", "to-do", "task manager", "task list")):
            return "Tasks", [
                {"key": "title", "label": "Task", "type": "text"},
                {"key": "status", "label": "Status", "type": "text"},
                {"key": "due_date", "label": "Due date", "type": "date"},
                {"key": "notes", "label": "Notes", "multiline": True},
            ]
        if any(term in lower for term in ("contact", "crm", "address book")):
            return "Contacts", [
                {"key": "name", "label": "Name", "type": "text"},
                {"key": "email", "label": "Email", "type": "email"},
                {"key": "phone", "label": "Phone", "type": "tel"},
                {"key": "company", "label": "Company", "type": "text"},
                {"key": "notes", "label": "Notes", "multiline": True},
            ]
        if any(term in lower for term in ("inventory", "stock tracker", "products", "product catalog")):
            return "Items", [
                {"key": "name", "label": "Item", "type": "text"},
                {"key": "sku", "label": "SKU", "type": "text"},
                {"key": "quantity", "label": "Quantity", "type": "number"},
                {"key": "price", "label": "Price", "type": "number"},
                {"key": "notes", "label": "Notes", "multiline": True},
            ]
        if any(term in lower for term in ("expense", "budget", "spending")):
            return "Expenses", [
                {"key": "description", "label": "Description", "type": "text"},
                {"key": "amount", "label": "Amount", "type": "number"},
                {"key": "category", "label": "Category", "type": "text"},
                {"key": "date", "label": "Date", "type": "date"},
            ]
        if any(term in lower for term in ("note-taking", "notes app", "knowledge base", "journal")):
            return "Notes", [
                {"key": "title", "label": "Title", "type": "text"},
                {"key": "body", "label": "Note", "multiline": True},
                {"key": "tags", "label": "Tags", "type": "text"},
            ]
        if any(term in lower for term in ("weather", "forecast", "temperature", "climate")):
            return "Weather Logs", [
                {"key": "city", "label": "City", "type": "text"},
                {"key": "temperature", "label": "Temperature (°C)", "type": "number"},
                {"key": "condition", "label": "Condition", "type": "text"},
                {"key": "humidity", "label": "Humidity (%)", "type": "number"},
                {"key": "notes", "label": "Notes", "multiline": True},
            ]

        # Dynamic Schema & Feature Composer: extract entity + fields from natural prompts
        with_match = re.search(r"\bwith\s+(.+)$", spec, flags=re.IGNORECASE)
        if with_match:
            raw_parts = re.split(r",|\band\b", with_match.group(1), flags=re.IGNORECASE)
            dyn_fields: List[Dict[str, Any]] = []
            seen_keys = set()
            for part in raw_parts:
                clean = re.sub(r"^(?:a|an|the|live|real-time)\s+", "", part.strip(" .!?"), flags=re.IGNORECASE).strip()
                if not clean or len(clean) > 36:
                    continue
                key = re.sub(r"[^a-z0-9]+", "_", clean.lower()).strip("_")[:24]
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)
                low_p = clean.lower()
                ftype = "text"
                multiline = False
                if any(k in low_p for k in ("date", "deadline", "schedule", "day")):
                    ftype = "date"
                elif any(k in low_p for k in ("email", "mail")):
                    ftype = "email"
                elif any(k in low_p for k in ("phone", "mobile", "contact")):
                    ftype = "tel"
                elif any(k in low_p for k in ("amount", "price", "cost", "count", "qty", "quantity", "age", "score")):
                    ftype = "number"
                elif any(k in low_p for k in ("note", "description", "summary", "details")):
                    multiline = True
                f_spec: Dict[str, Any] = {"key": key, "label": clean.title()}
                if multiline:
                    f_spec["multiline"] = True
                else:
                    f_spec["type"] = ftype
                dyn_fields.append(f_spec)
            if dyn_fields:
                head = re.sub(r"\b(?:build|create|make|app|application|website|portal|system|tracker|manager|a|an|the)\b", " ", spec[:with_match.start()], flags=re.IGNORECASE)
                head_words = [w for w in re.findall(r"[A-Za-z0-9]+", head) if len(w) > 1][:3]
                ent = " ".join(w.title() for w in head_words) + " Records" if head_words else "Records"
                return ent, dyn_fields

        return "Records", [
            {"key": "title", "label": "Title", "type": "text"},
            {"key": "description", "label": "Description", "multiline": True},
            {"key": "status", "label": "Status", "type": "text"},
        ]

    def build(self, specification: str, output_dir: Optional[str] = None) -> str:
        """Scaffold a runnable app. Rebuild only folders previously generated by Noetic."""
        spec = specification.strip()
        if not spec:
            return "Describe the app after `build app:`. For example: `build app: a task manager with due dates`."
        title_match = re.search(r"\b(?:called|named)\s+([A-Za-z0-9][A-Za-z0-9 _-]{0,48}?)(?=\s+(?:with|for|that|to|including)\b|[.!?,]|$)", spec, flags=re.I)
        lower_spec = spec.lower()
        archetype = "workspace"
        if any(k in lower_spec for k in ("whatsapp", "messaging", "chat app", "messenger", "slack", "discord")):
            archetype = "messaging"
        elif any(k in lower_spec for k in ("store", "shop", "clothing", "ecommerce", "catalog", "brand")):
            archetype = "store"
        elif any(k in lower_spec for k in ("calculator", "calculater", "calc app")):
            archetype = "calculator"
        elif "chess" in lower_spec:
            archetype = "chess"
        elif "3d" in lower_spec and any(k in lower_spec for k in ("shoot", "shooter", "fps")):
            archetype = "shooter3d"

        if title_match:
            title = title_match.group(1).strip(" .,!?")
        elif archetype == "messaging":
            title = "Messaging Platform"
        elif archetype == "store":
            title = "Online Storefront"
        elif archetype == "calculator":
            title = "Calculator"
        elif archetype == "chess":
            title = "Chess Arena"
        elif archetype == "shooter3d":
            title = "3D Raycaster Shooter"
        else:
            entity, _fields = self._fields(spec)
            title = {
                "Tasks": "Task Manager",
                "Contacts": "Contact Manager",
                "Items": "Inventory Manager",
                "Expenses": "Expense Tracker",
                "Notes": "Notes Workspace",
                "Weather Logs": "Weather Tracker",
                "Records": "Workspace",
            }.get(entity, entity.replace(" Records", " Manager"))
            if "dashboard" in lower_spec:
                title = "Data Dashboard"
        slug = self._slug(title)
        root = Path(output_dir).expanduser().resolve() if output_dir else (Path.cwd() / "noetic_apps" / slug).resolve()
        if root == root.parent or root == Path.cwd().resolve():
            return "Choose a project folder below the workspace; Noetic will not write generated apps into the workspace root."
        manifest = root / ".noetic_app.json"
        if root.exists() and any(root.iterdir()) and not manifest.exists():
            return f"I did not overwrite `{root}` because it contains files and is not marked as a Noetic-generated app. Choose an empty folder."

        entity, fields = self._fields(spec)
        app_spec = {
            "title": title,
            "description": spec,
            "entity": entity,
            "fields": fields,
            "runtime": "Python standard library + browser HTML/CSS/JavaScript",
        }
        env_example = "# Optional local server setting; no external services are used.\nPORT=8765\n"
        readme = f"""# {title}

{spec}

## Run locally

1. Install Python 3.10 or newer; this project uses only the Python standard library.
2. Run `python app.py`, then open http://127.0.0.1:8765.

Records are stored in `data/app.sqlite3`. Import/export accepts JSON and CSV. The generated server offers a starter implementation; add authentication, authorization, deployment controls, backups, and domain-specific validation before exposing it to other users or the public internet.
"""
        safe_title = escape(title, quote=True).replace("__", "_")
        from .app_archetypes import get_archetype_files
        arch_files = get_archetype_files(archetype, title, safe_title)
        files = {
            "app.py": _SERVER,
            "app_spec.json": json.dumps(app_spec, indent=2, ensure_ascii=False) + "\n",
            ".env.example": env_example,
            ".gitignore": ".env\ndata/\n__pycache__/\n*.py[cod]\n",
            "README.md": readme,
            "web/index.html": _HTML.replace("__TITLE__", safe_title),
            "web/styles.css": _CSS,
            "web/app.js": _JS,
            ".noetic_app.json": json.dumps({"managed_by": "Noetic ApplicationBuilder", "version": 2, "archetype": archetype, "title": title}, indent=2) + "\n",
        }
        files.update(arch_files)
        ast.parse(files["app.py"])
        try:
            for rel, contents in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8")
        except OSError as exc:
            return f"Could not build the app at `{root}`: {exc}"

        pytest_note = ""
        try:
            pt = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/test_app.py", "-q"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if pt.returncode == 0:
                pytest_note = " Verified with `pytest` (passed)."
        except Exception:
            pytest_note = ""

        # Ground application-building requirements and index the new artifact in Noetic's core.
        if hasattr(self.mind, "rag_index"):
            self.mind.rag_index.index_document(f"generated_app_{slug}", f"Application: {title}\nRequirements: {spec}\nFiles: {', '.join(files)}")
        if hasattr(self.mind, "world_state") and self.mind.permissions.allow_learning:
            self.mind.world_state.record_claim(
                f"Generated application {title} with local SQLite data, JSON/CSV import-export, and no external connectors.",
                "FACT", "Noetic ApplicationBuilder", 0.93, domain="software_engineering",
                belief_key=f"application_builder|{slug}",
            )
        self.mind.last_action_kind = "app"
        self.mind.last_built_app = {"title": title, "root": str(root), "files": list(files.keys())}
        if hasattr(self.mind, "workspace"):
            self.mind.workspace.lock_task(
                domain="software_development",
                goal=f"build/debug {title}",
                artifact_dir=str(root),
            )
        data_summary = {"messaging": "channels & messages", "store": "products & orders", "chess": "matches & chess moves"}.get(archetype, entity.lower())
        live_note = ""
        port = 8765
        if output_dir is None:
            for cand_port in range(8765, 8785):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    if s.connect_ex(("127.0.0.1", cand_port)) != 0:
                        port = cand_port
                        break
            try:
                env = dict(os.environ, PORT=str(port))
                proc = subprocess.Popen(
                    [sys.executable, "app.py"],
                    cwd=str(root),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                verified_listening = False
                import time as _time
                for _ in range(10):
                    if proc.poll() is not None:
                        break
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        if s.connect_ex(("127.0.0.1", port)) == 0:
                            verified_listening = True
                            break
                    _time.sleep(0.15)
                if verified_listening:
                    live_note = f"\n**Live now** at `http://127.0.0.1:{port}` (verified listening on port {port})."
                else:
                    live_note = f"\nServer launch was attempted on port `{port}` but **has not been verified listening** (run `python app.py` inside `{root}` to see startup output)."
            except OSError as exc:
                live_note = f"\nServer launch failed to start (`{exc}`)."
        return (
            f"Created **{title}** at `{root}` with {len(files)} project files.{pytest_note} It includes a responsive browser UI, SQLite-backed {data_summary}, "
            f"search, edit/delete, JSON/CSV import and export, and local-only operation.{live_note}\n\n"
            f"Start it manually anytime with `python app.py` from that folder and open `http://127.0.0.1:{port}`."
        )

    def inspect(self, project_dir: str) -> str:
        """Inspect a project, syntax-check its Python files, and index relevant source into Noetic."""
        root = Path(project_dir).expanduser().resolve()
        if not root.is_dir():
            return f"Project folder not found: `{root}`"
        ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", "data"}
        files = [p for p in root.rglob("*") if p.is_file() and not any(part in ignored for part in p.relative_to(root).parts)]
        if len(files) > 500:
            files = files[:500]
        secret_names = {".env", ".env.local", ".env.production", "credentials.json", "secrets.json", "id_rsa", "id_ed25519"}
        files = [p for p in files if p.name.lower() not in secret_names and not p.name.lower().endswith((".pem", ".key", ".p12", ".pfx"))]
        py_files = [p for p in files if p.suffix == ".py"]
        problems = []
        total_indexed = 0
        for path in files:
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            if path.suffix == ".py":
                try:
                    ast.parse(content, filename=str(path))
                except SyntaxError as exc:
                    problems.append(f"{path.relative_to(root)}:{exc.lineno}: {exc.msg}")
                if hasattr(self.mind, "ast_layer"):
                    try:
                        self.mind.ast_layer.parse_source_code(content[:100_000], module_name=self._slug(path.stem))
                    except Exception:
                        pass
            if hasattr(self.mind, "rag_index") and content.strip():
                safe_content = re.sub(
                    r"(?im)^([ \t]*(?:[A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)[A-Z0-9_]*[ \t]*=[ \t]*))(['\"]).*?\2",
                    r"\1\2[REDACTED]\2",
                    content[:12000],
                )
                safe_content = re.sub(
                    r"(?i)((?:api[_-]?key|access[_-]?token|token|secret|password|client[_-]?secret|authorization)[^:=\r\n]{0,12}[:=]\s*)([\"']).*?\2",
                    r"\1\2[REDACTED]\2",
                    safe_content,
                )
                self.mind.rag_index.index_document(
                    f"project_{self._slug(root.name)}_{self._slug(str(path.relative_to(root)))}",
                    f"Project file: {path.relative_to(root)}\n{safe_content}",
                    collection="code_asts" if path.suffix.lower() in (".py", ".js", ".java", ".cpp", ".h", ".hpp") else "domain_knowledge",
                )
                total_indexed += 1
        lines = [f"**Project:** `{root}`", f"**Files inspected:** {len(files)} ({len(py_files)} Python files)", f"**Files indexed into Noetic memory:** {total_indexed}"]
        if problems:
            lines.append("**Python syntax issues:**\n" + "\n".join(f"- {p}" for p in problems[:20]))
        elif py_files:
            lines.append("All inspected Python files parse successfully. This checks syntax, not runtime behavior.")
        return "\n".join(lines)
