"""
Fast Inverted-Index Retrieval over 15,355+ Unique Human Q&As and Software-Building Examples.

Loads locally cached, strictly deduplicated Hugging Face datasets in <0.3s
without slowing down SQLite or RAG startup.
"""

import ast
from collections import defaultdict
import json
import os
import re
from typing import Dict, List, Optional, Set


_QA_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "as",
    "and", "or", "but", "if", "that", "this", "it", "do", "does", "did",
    "what", "why", "how", "when", "where", "who", "which", "can", "could",
    "would", "should", "write", "create", "make", "python", "code", "function",
}


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STATIC_CORPUS_CACHE: Dict[str, dict] = {}


def _tokens(text: str) -> Set[str]:
    return {w for w in _TOKEN_RE.findall(text.lower()) if w not in _QA_STOP and len(w) > 1}


class LargeQAIndex:
    """In-memory inverted token index for 44K+ unique human/world Q&As and software-building pairs."""

    def __init__(
        self,
        data_dir: Optional[str] = None,
        load_persisted_learnings: bool = False,
        empty: bool = False,
    ) -> None:
        base = os.path.abspath(data_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
        self._learned_path = os.path.join(base, "learned_qa_cache.json")

        if empty:
            self.qa_items: List[Dict[str, str]] = []
            self.sw_items: List[Dict[str, str]] = []
            self._qa_tokens: List[Set[str]] = []
            self._sw_tokens: List[Set[str]] = []
            self._qa_inv: Dict[str, List[int]] = defaultdict(list)
            self._sw_inv: Dict[str, List[int]] = defaultdict(list)
            self._learned_items: List[Dict[str, str]] = []
            self._seen_q: Set[str] = set()
            self._seen_a: Set[str] = set()
            return

        if base not in _STATIC_CORPUS_CACHE:
            _STATIC_CORPUS_CACHE[base] = self._build_static_cache(base)
        cached = _STATIC_CORPUS_CACHE[base]

        self.qa_items: List[Dict[str, str]] = list(cached["qa_items"])
        self.sw_items: List[Dict[str, str]] = list(cached["sw_items"])
        self._qa_tokens: List[Set[str]] = list(cached["qa_tokens"])
        self._sw_tokens: List[Set[str]] = list(cached["sw_tokens"])
        self._qa_inv: Dict[str, List[int]] = defaultdict(list, {k: list(v) for k, v in cached["qa_inv"].items()})
        self._sw_inv: Dict[str, List[int]] = defaultdict(list, {k: list(v) for k, v in cached["sw_inv"].items()})
        self._learned_items: List[Dict[str, str]] = []
        self._seen_q: Set[str] = set(cached["seen_q"])
        self._seen_a: Set[str] = set(cached["seen_a"])

        if load_persisted_learnings and os.path.exists(self._learned_path):
            try:
                with open(self._learned_path, "r", encoding="utf-8") as f:
                    rows = json.load(f)
                for row in rows:
                    q = str(row.get("q", "")).strip()
                    a = str(row.get("a", "")).strip()
                    src = str(row.get("source", "hf_qa"))
                    toks = _tokens(q)
                    if q and a and toks:
                        qk, ak = q.lower(), a.lower()
                        if qk in self._seen_q or ak in self._seen_a:
                            continue
                        self._seen_q.add(qk)
                        self._seen_a.add(ak)
                        idx = len(self.qa_items)
                        item = {"q": q, "a": a, "source": src}
                        self.qa_items.append(item)
                        self._learned_items.append(item)
                        self._qa_tokens.append(toks)
                        for t in toks:
                            self._qa_inv[t].append(idx)
            except (OSError, ValueError):
                pass

    @staticmethod
    def _build_static_cache(base: str) -> dict:
        qa_items: List[Dict[str, str]] = []
        sw_items: List[Dict[str, str]] = []
        qa_tokens: List[Set[str]] = []
        sw_tokens: List[Set[str]] = []
        qa_inv: Dict[str, List[int]] = defaultdict(list)
        sw_inv: Dict[str, List[int]] = defaultdict(list)
        seen_q: Set[str] = set()
        seen_a: Set[str] = set()

        for path in (
            os.path.join(base, "human_qa_10k_cache.json"),
            os.path.join(base, "world_everything_qa_cache.json"),
            os.path.join(base, "nani_50k_reasoning_cache.json"),
            os.path.join(base, "nani_100k_extra_cache.json"),
        ):
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        rows = json.load(f)
                    for row in rows:
                        q = str(row.get("q", "")).strip()
                        a = str(row.get("a", "")).strip()
                        src = str(row.get("source", "hf_qa"))
                        toks = _tokens(q)
                        if q and a and toks:
                            qk, ak = q.lower(), a.lower()
                            if qk in seen_q or ak in seen_a:
                                continue
                            seen_q.add(qk)
                            seen_a.add(ak)
                            idx = len(qa_items)
                            qa_items.append({"q": q, "a": a, "source": src})
                            qa_tokens.append(toks)
                            for t in toks:
                                qa_inv[t].append(idx)
                except (OSError, ValueError):
                    pass

        sw_path = os.path.join(base, "software_building_1k_cache.json")
        if os.path.exists(sw_path):
            try:
                with open(sw_path, "r", encoding="utf-8") as f:
                    rows = json.load(f)
                for row in rows:
                    inst = str(row.get("instruction", "")).strip()
                    code = str(row.get("code", "")).strip()
                    toks = _tokens(inst)
                    if inst and code and toks:
                        idx = len(sw_items)
                        sw_items.append({"instruction": inst, "code": code, "source": str(row.get("source", "hf_code"))})
                        sw_tokens.append(toks)
                        for t in toks:
                            sw_inv[t].append(idx)
            except (OSError, ValueError):
                pass

        return {
            "qa_items": qa_items,
            "sw_items": sw_items,
            "qa_tokens": qa_tokens,
            "sw_tokens": sw_tokens,
            "qa_inv": qa_inv,
            "sw_inv": sw_inv,
            "seen_q": seen_q,
            "seen_a": seen_a,
        }

    def learn_qa(self, q: str, a: str, source: str = "learned_interaction", persist: bool = True) -> bool:
        """Dynamically learn and optionally persist a new (question, answer) pair."""
        q_clean = re.sub(r"\s+", " ", (q or "").strip())
        a_clean = re.sub(r"\s+", " ", (a or "").strip())
        toks = _tokens(q_clean)
        if not q_clean or not a_clean or not toks:
            return False
        norm_q = q_clean.lower()
        norm_a = a_clean.lower()
        # Only a repeated *question* is redundant.  Reusing an answer sentence
        # for a new, distinct question is normal (two questions can point at the
        # same fact), and suppressing the question meant a canonical seed
        # entry could silently disappear depending on load order.
        if norm_q in self._seen_q:
            return False
        self._seen_q.add(norm_q)
        self._seen_a.add(norm_a)
        idx = len(self.qa_items)
        item = {"q": q_clean, "a": a_clean, "source": source}
        self.qa_items.append(item)
        self._qa_tokens.append(toks)
        for t in toks:
            self._qa_inv[t].append(idx)
        if persist:
            self._learned_items.append(item)
            try:
                with open(self._learned_path, "w", encoding="utf-8") as f:
                    json.dump(self._learned_items[-1000:], f, ensure_ascii=False, indent=2)
            except OSError:
                pass
        return True

    def search_qa(self, query: str, min_score: float = 0.55) -> Optional[Dict[str, str]]:
        q_toks = _tokens(query)
        if len(q_toks) < 2 or not self.qa_items:
            return None
        counts: Dict[int, int] = defaultdict(int)
        for t in q_toks:
            for idx in self._qa_inv.get(t, ()):
                counts[idx] += 1
        if not counts:
            return None

        # An exact (normalised) question match is always authoritative.  This
        # prevents a noisy dataset question that merely shares a few words with
        # the user from outranking the curated seed entry for the same question.
        norm_query = re.sub(r"[^a-z0-9 ]+", " ", query.lower())
        norm_query = re.sub(r"\s+", " ", norm_query).strip()
        for idx in counts:
            norm_item = re.sub(r"[^a-z0-9 ]+", " ", self.qa_items[idx]["q"].lower())
            norm_item = re.sub(r"\s+", " ", norm_item).strip()
            if norm_item == norm_query:
                return self.qa_items[idx]

        best_idx = -1
        best_score = 0.0
        for idx, hit in counts.items():
            union = len(q_toks | self._qa_tokens[idx])
            # Query coverage is the signal that matters: a long, correct answer
            # should not be penalised just because it contains many extra words.
            # The old Jaccard-only score made almost every explanatory answer
            # fall below the retrieval threshold even when every query term was
            # present, which is why valid local knowledge was reported as
            # "not enough evidence".
            coverage = hit / max(1, len(q_toks))
            jaccard = hit / max(1, union)
            # A question that shares only one or two words with a much longer
            # dataset question is not the same question (e.g. "capital of
            # France" vs. "what served as the capital of France in spirit
            # during the Occupation?").  Require half the union to overlap.
            if jaccard < 0.45:
                continue
            score = (0.8 * coverage) + (0.2 * jaccard)
            if hit >= 2 and score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0 and best_score >= min_score:
            return self.qa_items[best_idx]
        return None

    def search_software(self, query: str, min_score: float = 0.45) -> Optional[Dict[str, str]]:
        q_toks = _tokens(query)
        if not q_toks or not self.sw_items:
            return None
        counts: Dict[int, int] = defaultdict(int)
        for t in q_toks:
            for idx in self._sw_inv.get(t, ()):
                counts[idx] += 1
        if not counts:
            return None
        ranked = sorted(counts.items(), key=lambda kv: kv[1] / max(1, len(q_toks | self._sw_tokens[kv[0]])), reverse=True)
        for idx, hit in ranked[:8]:
            score = hit / max(1, len(q_toks | self._sw_tokens[idx]))
            if score < min_score:
                break
            item = self.sw_items[idx]
            try:
                ast.parse(item["code"])
                return item
            except SyntaxError:
                continue
        return None
