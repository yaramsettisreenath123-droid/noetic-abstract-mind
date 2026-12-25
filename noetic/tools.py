"""Unified Tool Registry for NoeticMind (Calculator, File Reader, Web Search, Database Access, APIs)."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional


class ToolRegistry:
    """Centralized, permission-gated tool layer connected to NoeticMind Core."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._web_search_provider: Optional[Callable[[str, int], Dict[str, Any]]] = None
        self._api_provider: Optional[Callable[[str, str, Optional[Dict[str, Any]]], Dict[str, Any]]] = None
        self.invocations: int = 0

    def available_tools(self) -> Dict[str, bool]:
        return {
            "calculator": getattr(self.mind, "calculator", None) is not None,
            "file_reader": True,
            "web_search": True,
            "database_access": True,
            "api_client": True,
        }

    def calculate(self, expression: str) -> Dict[str, Any]:
        self.invocations += 1
        calc = getattr(self.mind, "calculator", None)
        if calc is None:
            return {"ok": False, "tool": "calculator", "error": "Calculator not initialized."}
        try:
            auth = getattr(self.mind, "core_authorized", None)
            if callable(auth) and bool(getattr(self.mind, "core_enabled", True)):
                with auth():
                    res = calc.calculate(expression)
            else:
                res = calc.calculate(expression)
            return {"ok": res is not None, "tool": "calculator", "result": res}
        except Exception as exc:
            return {"ok": False, "tool": "calculator", "error": str(exc)}

    def read_file(self, path: str, max_chars: int = 4000) -> Dict[str, Any]:
        self.invocations += 1
        fv = getattr(self, "_formal_verifier", None) or getattr(self.mind, "formal_verifier", None)
        if fv is not None:
            vres = fv.verify_action("file_reader", target=path)
            if vres.verdict == "BLOCKED":
                return {"ok": False, "tool": "file_reader", "error": f"Blocked by formal verifier: {', '.join(vres.violations)}"}
        perms = getattr(self.mind, "permissions", None)
        if perms is not None and not getattr(perms, "allow_local_files", True):
            return {"ok": False, "tool": "file_reader", "error": "Local file access is disabled by permissions."}
        clean = str(path or "").strip().strip('"').strip("'")
        if not clean or not os.path.isfile(clean):
            return {"ok": False, "tool": "file_reader", "error": f"File not found: {clean}"}
        try:
            with open(clean, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(max_chars)
            return {"ok": True, "tool": "file_reader", "path": clean, "content": content}
        except Exception as exc:
            return {"ok": False, "tool": "file_reader", "error": str(exc)}

    def web_search(self, query: str, limit: int = 5) -> Dict[str, Any]:
        self.invocations += 1
        fv = getattr(self, "_formal_verifier", None) or getattr(self.mind, "formal_verifier", None)
        if fv is not None:
            vres = fv.verify_action("web_search", target=query, has_local_provider=self._web_search_provider is not None)
            if vres.verdict == "BLOCKED":
                return {"ok": False, "tool": "web_search", "offline": True, "error": "Web search is disabled in offline mode (network permission is off)."}
        if self._web_search_provider is not None:
            return self._web_search_provider(query, limit)
        perms = getattr(self.mind, "permissions", None)
        if perms is None or not getattr(perms, "allow_network", False):
            return {
                "ok": False,
                "tool": "web_search",
                "offline": True,
                "error": "Web search is disabled in offline mode (network permission is off).",
            }
        try:
            q_enc = urllib.parse.quote_plus(str(query or "").strip())
            url = f"https://api.duckduckgo.com/?q={q_enc}&format=json&no_html=1&skip_disambig=1"
            with urllib.request.urlopen(url, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return {
                "ok": True,
                "tool": "web_search",
                "query": query,
                "abstract": data.get("AbstractText", ""),
                "heading": data.get("Heading", ""),
            }
        except Exception as exc:
            return {"ok": False, "tool": "web_search", "error": str(exc)}

    def query_database(self, query: str, limit: int = 5) -> Dict[str, Any]:
        self.invocations += 1
        q_low = str(query or "").strip().lower()
        hits: list = []
        exp = getattr(self.mind, "experience_store", None)
        if exp is not None and hasattr(exp, "recent"):
            try:
                for row in exp.recent(limit=25):
                    text = f"{row.get('task_type', '')} {row.get('prompt', '')} {row.get('outcome_summary', '')}"
                    if not q_low or q_low in text.lower():
                        hits.append({"source": "experience_store", "summary": row.get("outcome_summary", ""), "prompt": row.get("prompt", "")})
                    if len(hits) >= limit:
                        break
            except Exception:
                pass
        beliefs = getattr(self.mind, "beliefs", None)
        if beliefs is not None and len(hits) < limit:
            for b in beliefs.snapshot(limit=50):
                b_txt = f"{b.get('subject', '')} {b.get('predicate', '')} {b.get('object', '')} {b.get('note', '')}"
                if not q_low or q_low in b_txt.lower():
                    hits.append({"source": "belief_store", "summary": b.get("note") or b_txt})
                if len(hits) >= limit:
                    break
        return {"ok": True, "tool": "database_access", "query": query, "results": hits[:limit]}

    def call_api(self, endpoint: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.invocations += 1
        fv = getattr(self, "_formal_verifier", None) or getattr(self.mind, "formal_verifier", None)
        if fv is not None:
            vres = fv.verify_action("api_client", target=endpoint, has_local_provider=self._api_provider is not None)
            if vres.verdict == "BLOCKED":
                return {"ok": False, "tool": "api_client", "offline": True, "error": "External API calls are disabled in offline mode (network permission is off)."}
        if self._api_provider is not None:
            return self._api_provider(endpoint, method, payload)
        perms = getattr(self.mind, "permissions", None)
        if perms is None or not getattr(perms, "allow_network", False):
            return {
                "ok": False,
                "tool": "api_client",
                "offline": True,
                "error": "External API calls are disabled in offline mode (network permission is off).",
            }
        try:
            body = json.dumps(payload).encode("utf-8") if payload is not None else None
            headers = {"Content-Type": "application/json"} if payload is not None else {}
            req = urllib.request.Request(endpoint, data=body, headers=headers, method=method.upper())
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return {"ok": True, "tool": "api_client", "endpoint": endpoint, "body": raw[:4000]}
        except Exception as exc:
            return {"ok": False, "tool": "api_client", "error": str(exc)}

    def stats(self) -> Dict[str, Any]:
        return {"available": self.available_tools(), "invocations": self.invocations}
