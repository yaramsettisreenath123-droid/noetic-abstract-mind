"""
Offline Document RAG (Retrieval-Augmented Generation) Index.

Chunks local documents (.txt, .md, .py, etc.) into passages, encodes them
with NeuralPatternEncoder, and retrieves the most relevant passages using
hybrid dense-cosine + keyword overlap — 100% offline.
"""

import re
import hashlib
from math import log
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from ..core import NoeticMind


class OfflineDocumentRAG:
    """In-memory + vector-indexed passage retrieval for ingested local files."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.chunks: List[Dict[str, object]] = []  # [{"source": str, "text": str, "vec": List[float], "tokens": set}]
        self._document_ids: set[str] = set()
        self._chunk_keys: set[Tuple[str, str]] = set()

    @staticmethod
    def classify_collection(source_name: str) -> str:
        """Partition passages into episodic_chat, formal_equations, code_asts, or domain knowledge."""
        low = source_name.lower()
        if any(k in low for k in ("dailydialog", "persona_chat", "human_like_dpo", "human_dpo", "conversation_memory")):
            return "episodic_chat"
        if any(k in low for k in ("formal_equation", "math_logic", "formula_repository", "equation_seed")):
            return "formal_equations"
        if any(k in low for k in ("ast_", "code_ast", "project_code", "source_code")):
            return "code_asts"
        if any(k in low for k in ("swebench", "ast_", "code_", "coding", ".py", "sandbox", "gen_")):
            return "code_snippets"
        return "domain_knowledge"

    def index_document(
        self,
        source_name: str,
        text: str,
        chunk_size: int = 360,
        overlap: int = 40,
        collection: Optional[str] = None,
        persist: bool = True,
    ) -> int:
        document_id = hashlib.sha256(f"{source_name}\0{text}".encode("utf-8")).hexdigest()
        if document_id in self._document_ids:
            return 0
        self._document_ids.add(document_id)
        assigned_collection = collection or self.classify_collection(source_name)
        if (
            persist
            and source_name != "conversation_memory"
            and self.mind.auto_persist
            and self.mind.store is not None
        ):
            self.mind.store.save_rag_document(document_id, source_name, text, assigned_collection)

        overlap = max(0, min(overlap, chunk_size - 1))
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        if not paragraphs:
            paragraphs = [text.strip()]

        added = 0
        for para in paragraphs:
            words = para.split()
            step = max(1, chunk_size - overlap)
            for i in range(0, max(1, len(words)), step):
                piece = " ".join(words[i:i + chunk_size]).strip()
                if len(piece) < 20:
                    continue
                key = (source_name, piece)
                if key in self._chunk_keys:
                    continue
                self._chunk_keys.add(key)
                vec = self.mind.neuro_symbolic.encoder.encode_text(piece)
                toks = set(re.findall(r"[a-z0-9']+", piece.lower()))
                self.chunks.append({
                    "source": source_name,
                    "collection": assigned_collection,
                    "text": piece,
                    "vec": vec,
                    "tokens": toks,
                })
                added += 1
        return added

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.25,
        collections: Optional[List[str]] = None,
        exclude_collections: Optional[List[str]] = None,
    ) -> List[Tuple[str, str, float]]:
        """Return [(source_name, chunk_text, score)] sorted by hybrid relevance."""
        if not self.chunks:
            return []
        q_vec = self.mind.neuro_symbolic.encoder.encode_text(query)
        q_toks = set(re.findall(r"[a-z0-9']+", query.lower()))
        if not q_toks:
            return []

        # Factual retrieval is partitioned by default; dialogue memories require
        # an explicit conversational-memory request.
        if collections is None:
            low_query = query.lower()
            if any(term in low_query for term in ("conversation history", "past conversation", "previous chat", "what did we discuss", "what did i tell you")):
                collections = ["episodic_chat"]
            elif any(term in low_query for term in (
                "snake game", "source code", "codebase", "programming", "software", "python", "javascript", "java",
                "c++", "compiler", "debug", "function", "class", "repository", "application builder", "algorithm", "data structure", "binary search",
                "swe-bench", "swebench", "pull request", "github issue", "django", "astropy",
            )):
                collections = ["code_snippets", "code_asts"]
            elif any(term in low_query for term in (
                "equation", "formula", "calculus", "derivative", "integral", "theorem", "probability", "algebra",
            )):
                collections = ["formal_equations", "domain_knowledge"]
            else:
                collections = ["domain_knowledge"]

        pool = [
            ch for ch in self.chunks
            if (not collections or ch.get("collection", "domain_knowledge") in collections)
            and (not exclude_collections or ch.get("collection", "domain_knowledge") not in exclude_collections)
        ]
        if not pool and exclude_collections is None:
            pool = list(self.chunks)
        if not pool:
            return []

        document_count = len(pool)
        document_frequency = {
            token: sum(token in ch["tokens"] for ch in pool)
            for token in q_toks
        }
        scored: List[Tuple[str, str, float]] = []
        for ch in pool:
            cos = self.mind.neuro_symbolic.encoder.cosine(q_vec, ch["vec"])  # type: ignore[arg-type]
            overlap = len(q_toks & ch["tokens"]) / len(q_toks)  # type: ignore[operator]
            bm25 = sum(
                log((document_count + 1) / (document_frequency[token] + 0.5))
                for token in q_toks & ch["tokens"]
            )
            bm25 = min(1.0, bm25 / max(1.0, len(q_toks)))
            score = 0.45 * cos + 0.35 * overlap + 0.20 * bm25
            if score >= min_score:
                scored.append((str(ch["source"]), str(ch["text"]), round(score, 3)))
        scored.sort(key=lambda x: x[2], reverse=True)
        return scored[:top_k]
