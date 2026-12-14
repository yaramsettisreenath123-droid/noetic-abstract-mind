"""Unified Retriever for NoeticMind (Memory, Documents, and Knowledge Graph)."""

from __future__ import annotations

import re
from typing import Any, Dict, List


class UnifiedRetriever:
    """Searches short/long-term memory, ingested documents, and the semantic knowledge graph."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.queries_run: int = 0

    def search_memory(self, query: str, limit: int = 4) -> List[Dict[str, Any]]:
        terms = [t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower())]
        hits: List[Dict[str, Any]] = []
        if not terms or self.mind is None:
            return hits
        beliefs = getattr(self.mind, "beliefs", None)
        if beliefs is not None:
            for b in beliefs.snapshot(limit=80):
                txt = f"{b.get('subject', '')} {b.get('predicate', '')} {b.get('object', '')} {b.get('note', '')}".lower()
                score = sum(1 for t in terms if t in txt)
                if score > 0:
                    hits.append({
                        "source": "memory_beliefs",
                        "score": round(score / len(terms), 3),
                        "text": b.get("note") or f"{b.get('subject')} {b.get('predicate')} {b.get('object')}",
                    })
        lang = getattr(self.mind, "language", None)
        sf = (getattr(lang, "dialogue_state", {}) or {}).get("structured_facts", {}) if lang else {}
        for meta in sf.values():
            if isinstance(meta, dict) and meta.get("disp"):
                disp = str(meta["disp"])
                score = sum(1 for t in terms if t in disp.lower())
                if score > 0:
                    hits.append({"source": "memory_structured", "score": round(score / len(terms), 3), "text": disp})
        hits.sort(key=lambda x: -x["score"])
        return hits[:limit]

    def search_documents(self, query: str, limit: int = 4) -> List[Dict[str, Any]]:
        hits: List[Dict[str, Any]] = []
        lang = getattr(self.mind, "language", None)
        if lang is None:
            return hits
        qa_idx = getattr(lang, "qa_index", None)
        if qa_idx is not None and hasattr(qa_idx, "search"):
            try:
                for item in qa_idx.search(query, top_k=limit):
                    hits.append({"source": "qa_index", "score": float(getattr(item, "score", 0.7)), "text": str(getattr(item, "answer", item))})
            except Exception:
                pass
        rag_idx = getattr(lang, "rag_index", None) or getattr(self.mind, "rag_index", None)
        if rag_idx is not None and hasattr(rag_idx, "search"):
            try:
                for item in rag_idx.search(query, top_k=limit):
                    hits.append({"source": "rag_index", "score": float(item.get("score", 0.6) if isinstance(item, dict) else 0.6), "text": str(item.get("text", item) if isinstance(item, dict) else item)})
            except Exception:
                pass
        return hits[:limit]

    def search_knowledge_graph(self, query: str, limit: int = 4) -> List[Dict[str, Any]]:
        hits: List[Dict[str, Any]] = []
        mem = getattr(self.mind, "memory", None)
        lattice = getattr(mem, "lattice", None) if mem is not None else None
        if lattice is None:
            return hits
        terms = [t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower())]
        if not terms:
            return hits
        for node in lattice.all_nodes():
            dom = (getattr(node, "domain", "") or "").lower()
            if dom in {"provenance", "epistemic_evidence"}:
                continue
            lbl = str(getattr(node, "label", "") or "")
            defn = str(getattr(node, "definition", "") or "")
            txt = f"{lbl} {defn}".lower()
            score = sum(1 for t in terms if re.search(rf"\b{re.escape(t)}\b", txt))
            if score > 0:
                hits.append({
                    "source": "knowledge_graph",
                    "score": round(score / len(terms), 3),
                    "id": getattr(node, "id", ""),
                    "text": f"{lbl}: {defn}" if defn else lbl,
                })
        hits.sort(key=lambda x: -x["score"])
        return hits[:limit]

    def search_internet(self, query: str, limit: int = 4) -> List[Dict[str, Any]]:
        tools = getattr(self.mind, "tools", None)
        if tools is None:
            return []
        res = tools.web_search(query, limit=limit)
        if not res.get("ok"):
            return []
        text = str(res.get("abstract") or res.get("heading") or "").strip()
        if not text:
            return []
        return [{"source": "internet_retrieval", "score": 0.78, "text": text, "query": query}]

    def retrieve(self, query: str, limit: int = 6, include_internet: bool = False) -> Dict[str, Any]:
        self.queries_run += 1
        mem = self.search_memory(query, limit=limit)
        docs = self.search_documents(query, limit=limit)
        graph = self.search_knowledge_graph(query, limit=limit)
        internet = self.search_internet(query, limit=limit) if include_internet else []
        combined = sorted(mem + docs + graph + internet, key=lambda x: -float(x.get("score", 0.0)))[:limit]
        wc = getattr(self.mind, "working_context", None)
        if wc is not None and hasattr(wc, "record_retrieval"):
            for item in combined[:3]:
                wc.record_retrieval(item["source"], item["text"][:160], float(item.get("score", 0.5)))
        return {"memory": mem, "documents": docs, "graph": graph, "internet": internet, "combined": combined}

    def stats(self) -> Dict[str, Any]:
        return {"queries_run": self.queries_run}
