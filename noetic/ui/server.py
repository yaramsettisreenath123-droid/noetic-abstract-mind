"""
Noetic Mind Local Dashboard Web Server.

Provides a zero-dependency HTTP server for a compact, interactive knowledge graph.
"""

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from ..core import NoeticMind


class NoeticDashboardHandler(BaseHTTPRequestHandler):
    mind: NoeticMind = None  # Injected class attribute
    html_content: str = ""

    def _set_headers(self, status: int = 200, content_type: str = "application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(204)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._set_headers(200, "text/html; charset=utf-8")
            self.wfile.write(self.html_content.encode("utf-8"))
        elif path == "/api/graph":
            lattice = self.mind.memory.lattice
            working = set(self.mind.memory.working_memory)
            visible = sorted(
                lattice.all_nodes(),
                key=lambda n: (n.id in working, n.activation, not n.id.startswith("sem_"), n.access_count),
                reverse=True,
            )[:180]
            visible_ids = {n.id for n in visible}
            nodes = [n.to_dict() for n in visible]
            edges = []
            for node in visible:
                for edge in lattice.out_edges.get(node.id, ()):
                    if edge.target in visible_ids:
                        edges.append({
                            "source": edge.source,
                            "target": edge.target,
                            "relation": edge.relation,
                            "weight": round(edge.weight, 3),
                            "is_hierarchical": edge.is_hierarchical,
                            "fire_count": edge.fire_count,
                        })
                        if len(edges) >= 900:
                            break
                if len(edges) >= 900:
                    break
            self._set_headers(200)
            self.wfile.write(json.dumps({"nodes": nodes, "edges": edges}).encode("utf-8"))
        elif path == "/api/state":
            state = self.mind.introspect()
            self._set_headers(200)
            self.wfile.write(json.dumps(state).encode("utf-8"))
        elif path == "/api/permissions":
            self._set_headers(200)
            self.wfile.write(json.dumps(self.mind.permissions.to_dict()).encode("utf-8"))
        elif path == "/api/pipeline":
            self._set_headers(200)
            self.wfile.write(json.dumps(self.mind.get_pipeline_status()).encode("utf-8"))
        else:
            self._set_headers(404, "text/plain")
            self.wfile.write(b"Not Found")

    def do_POST(self):
        path = self.path.split("?")[0]
        content_length = int(self.headers.get("Content-Length", 0))
        post_body = self.rfile.read(content_length)

        try:
            data = json.loads(post_body.decode("utf-8")) if post_body else {}
        except Exception:
            data = {}

        if path == "/api/chat":
            message = data.get("message", "")
            if not isinstance(message, str):
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "message must be a string"}).encode("utf-8"))
                return
            message = message.strip()
            reply = self.mind.converse(message)
            state = self.mind.introspect()
            # Find which nodes fired during conversation
            active_nodes = [
                n.id for n in self.mind.memory.lattice.all_nodes()
                if n.activation > 0.25
            ]
            self._set_headers(200)
            self.wfile.write(json.dumps({
                "reply": reply,
                "state": state,
                "active_nodes": active_nodes,
            }).encode("utf-8"))

        elif path == "/api/think":
            cid = str(data.get("concept_id", ""))
            sec = self.mind.language.security_gate.evaluate(cid, cid.lower())
            if not sec.allowed:
                self._set_headers(403)
                self.wfile.write(json.dumps({"error": "Blocked by Core SecurityGate"}).encode("utf-8"))
                return
            with self.mind.core_authorized():
                thought = self.mind.think_abstractly(cid)
            state = self.mind.introspect()
            self._set_headers(200)
            self.wfile.write(json.dumps({"thought": thought, "state": state}).encode("utf-8"))

        elif path == "/api/solve":
            prob = str(data.get("problem", ""))
            sec = self.mind.language.security_gate.evaluate(prob, prob.lower())
            if not sec.allowed:
                self._set_headers(403)
                self.wfile.write(json.dumps({"error": "Blocked by Core SecurityGate"}).encode("utf-8"))
                return
            with self.mind.core_authorized():
                solution = self.mind.solve_problem(prob)
            self._set_headers(200)
            self.wfile.write(json.dumps(solution.to_dict()).encode("utf-8"))

        elif path == "/api/ingest":
            title = data.get("title", "Document")
            text = data.get("text", "")
            domain = data.get("domain", "general_knowledge")
            res = self.mind.ingest_document(title, text, domain=domain)
            self._set_headers(200)
            self.wfile.write(json.dumps(res.to_dict()).encode("utf-8"))

        elif path == "/api/ast":
            code = data.get("code", "")
            module = data.get("module_name", "web_module")
            report = self.mind.parse_ast(code, module_name=module)
            self._set_headers(200)
            self.wfile.write(json.dumps(report.to_dict()).encode("utf-8"))

        elif path == "/api/ingest_hf":
            ds_id = data.get("dataset_id", "sciq")
            limit = int(data.get("limit", 20))
            summary = self.mind.ingest_huggingface(dataset_id=ds_id, limit=limit)
            self._set_headers(200)
            self.wfile.write(json.dumps(summary.to_dict()).encode("utf-8"))

        elif path == "/api/multihop":
            cid = str(data.get("concept_id", ""))
            sec = self.mind.language.security_gate.evaluate(cid, cid.lower())
            if not sec.allowed:
                self._set_headers(403)
                self.wfile.write(json.dumps({"error": "Blocked by Core SecurityGate"}).encode("utf-8"))
                return
            with self.mind.core_authorized():
                chains = self.mind.discover_multihop_analogies(cid)
            self._set_headers(200)
            self.wfile.write(json.dumps([c.to_dict() for c in chains]).encode("utf-8"))

        elif path == "/api/permissions":
            perms = self.mind.enable_all_data_permissions()
            self._set_headers(200)
            self.wfile.write(json.dumps({"status": "granted_all", "permissions": perms}).encode("utf-8"))

        elif path == "/api/ingest_path":
            fpath = data.get("path", "")
            domain = data.get("domain", "local_knowledge")
            summary = self.mind.ingest_local_path(fpath, domain=domain)
            self._set_headers(200)
            self.wfile.write(json.dumps(summary.to_dict()).encode("utf-8"))

        else:
            self._set_headers(404, "text/plain")
            self.wfile.write(b"Endpoint not found")

    def log_message(self, format, *args):
        # Quiet HTTP logging
        pass


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR allows double-binding an active port silently; only enable on POSIX.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def start_dashboard_server(mind: Optional[NoeticMind] = None, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Instantiate and start the dashboard web server."""
    if mind is None:
        mind = NoeticMind.create_preloaded(name="Noetic-Brain-Core")

    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
    else:
        html_content = "<h1>Noetic Mind Dashboard HTML missing</h1>"

    NoeticDashboardHandler.mind = mind
    NoeticDashboardHandler.html_content = html_content

    server = _ReusableThreadingHTTPServer((host, port), NoeticDashboardHandler)
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Noetic Mind Web Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Host binding (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    args = parser.parse_args()

    print(f"Starting Noetic Mind Brain Dashboard on http://{args.host}:{args.port}")
    server = start_dashboard_server(host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
        server.server_close()
