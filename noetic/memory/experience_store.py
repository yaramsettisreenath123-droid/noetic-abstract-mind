"""
Large-Scale Experience Memory for NoeticMind.

SQLite-backed + inverted-token-indexed episodic & procedural experience store
designed to scale to 10k-100k+ interaction trajectories with sub-millisecond
retrieval, empirical strategy success-rate priors, and recurring pattern
consolidation.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
import re
import sqlite3
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple


_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "for", "with", "in", "on", "at",
    "to", "of", "is", "are", "was", "were", "be", "this", "that", "it",
    "you", "your", "i", "my", "me", "we", "they", "what", "how", "why",
}


@dataclass
class ExperienceRecord:
    experience_id: int
    domain: str
    task_type: str
    prompt: str
    outcome_summary: str
    strategy: str
    success: bool
    confidence: float
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class LargeScaleExperienceMemory:
    """Persistent, indexed large-scale experience store connected to NoeticMind."""

    def __init__(self, mind: Any = None, db_path: Optional[str] = None) -> None:
        self.mind = mind
        self.db_path = db_path or ":memory:"
        self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False) if self.db_path == ":memory:" else None
        self._init_schema()

        self._workspace: Any = None
        self._world_state: Any = None
        self._inverted_index: Dict[str, Set[int]] = defaultdict(set)
        self._strategy_stats: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])  # [successes, total]
        self._total_count: int = 0
        self._load_index()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._mem_conn is not None:
            yield self._mem_conn
        else:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            try:
                yield conn
            finally:
                conn.close()

    def close(self) -> None:
        if self._mem_conn is not None:
            try:
                self._mem_conn.close()
            except Exception:
                pass
            self._mem_conn = None

    def __del__(self) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            if self.db_path != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    outcome_summary TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    timestamp REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_domain_strat ON experiences(domain, strategy);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_ts ON experiences(timestamp DESC);")
            conn.commit()

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        return {
            w for w in re.findall(r"[a-z0-9_]{3,}", (text or "").lower())
            if w not in _STOPWORDS
        }

    def _load_index(self) -> None:
        # Stream rows instead of fetchall(): loading the entire experience table
        # into RAM at once (fetchall + per-doc token sets) is the dominant memory
        # consumer for large stores. Iterating the cursor keeps only one row in
        # memory at a time while still building the shared inverted index.
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT id, domain, task_type, prompt, strategy, success FROM experiences"
            )
            count = 0
            for eid, domain, task_type, prompt, strategy, success in cur:
                toks = self._tokenize(f"{domain} {task_type} {prompt} {strategy}")
                for t in toks:
                    self._inverted_index[t].add(eid)
                st = self._strategy_stats[(domain, strategy)]
                st[1] += 1
                if success:
                    st[0] += 1
                count += 1
        self._total_count = count

    def record_experience(
        self,
        domain: str,
        task_type: str,
        prompt: str,
        outcome_summary: str,
        strategy: str = "general",
        success: bool = True,
        confidence: float = 0.75,
        metadata: Optional[Dict[str, Any]] = None,
        emit_event: bool = True,
    ) -> int:
        ts = time.time()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO experiences(domain, task_type, prompt, outcome_summary, strategy, success, confidence, timestamp, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    domain or "general",
                    task_type or "CONVERSATIONAL_QA",
                    (prompt or "")[:500],
                    (outcome_summary or "")[:500],
                    strategy or "general",
                    1 if success else 0,
                    float(max(0.0, min(1.0, confidence))),
                    ts,
                    meta_json,
                ),
            )
            conn.commit()
            eid = int(cur.lastrowid)
        toks = self._tokenize(f"{domain} {task_type} {prompt} {strategy}")
        for t in toks:
            self._inverted_index[t].add(eid)
        st = self._strategy_stats[(domain or "general", strategy or "general")]
        st[1] += 1
        if success:
            st[0] += 1
        self._total_count += 1

        if emit_event:
            ws = self._workspace or getattr(self.mind, "workspace", None)
            if ws is not None:
                from ..workspace import CognitiveEventType
                evt = getattr(CognitiveEventType, "EXPERIENCE_RECORDED", None)
                if evt is not None:
                    ws.bus.emit(
                        evt,
                        source="experience_store",
                        payload={"id": eid, "domain": domain, "strategy": strategy, "success": success},
                    )
        return eid

    def bulk_ingest(self, records: List[Dict[str, Any]]) -> int:
        """Fast batch insert for large-scale experience corpora."""
        if not records:
            return 0
        now = time.time()
        rows = []
        for rec in records:
            rows.append((
                str(rec.get("domain", "general")),
                str(rec.get("task_type", "CONVERSATIONAL_QA")),
                str(rec.get("prompt", ""))[:500],
                str(rec.get("outcome_summary", ""))[:500],
                str(rec.get("strategy", "general")),
                1 if rec.get("success", True) else 0,
                float(max(0.0, min(1.0, rec.get("confidence", 0.75)))),
                float(rec.get("timestamp", now)),
                json.dumps(rec.get("metadata", {}), ensure_ascii=False),
            ))
        with self._connect() as conn:
            cur = conn.executemany(
                """
                INSERT INTO experiences(domain, task_type, prompt, outcome_summary, strategy, success, confidence, timestamp, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            inserted = cur.rowcount if cur.rowcount and cur.rowcount > 0 else len(rows)
            tail = conn.execute(
                "SELECT id, domain, task_type, prompt, strategy, success FROM experiences ORDER BY id DESC LIMIT ?",
                (len(rows),),
            ).fetchall()
        for eid, domain, task_type, prompt, strategy, success in tail:
            # Tail rows were just inserted, so they are not yet in the index.
            toks = self._tokenize(f"{domain} {task_type} {prompt} {strategy}")
            for t in toks:
                self._inverted_index[t].add(eid)
            st = self._strategy_stats[(domain, strategy)]
            st[1] += 1
            if success:
                st[0] += 1
            self._total_count += 1
        return inserted

    def retrieve_similar(
        self,
        query: str,
        domain: Optional[str] = None,
        top_k: int = 5,
    ) -> List[ExperienceRecord]:
        """Sub-millisecond inverted-index retrieval weighted by IDF overlap and outcome success."""
        q_toks = self._tokenize(query)
        if domain:
            q_toks |= self._tokenize(domain)
        if not q_toks or self._total_count == 0:
            return []

        cand_scores: Dict[int, float] = defaultdict(float)
        n_docs = max(1, self._total_count)
        for t in q_toks:
            postings = self._inverted_index.get(t)
            if not postings:
                continue
            idf = math.log(1.0 + (n_docs / (1.0 + len(postings))))
            # Cap extremely common postings for constant-time bound at huge scale
            for eid in (list(postings)[:500] if len(postings) > 500 else postings):
                cand_scores[eid] += idf

        if not cand_scores:
            return []

        top_ids = [
            eid for eid, _ in sorted(cand_scores.items(), key=lambda x: -x[1])[: max(top_k * 3, 15)]
        ]
        placeholders = ",".join("?" for _ in top_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, domain, task_type, prompt, outcome_summary, strategy, success, confidence, timestamp, metadata_json "
                f"FROM experiences WHERE id IN ({placeholders})",
                top_ids,
            ).fetchall()

        ranked: List[Tuple[float, ExperienceRecord]] = []
        for row in rows:
            eid, dom, tt, pr, out_s, strat, succ, conf, ts, mjson = row
            if domain and dom != domain:
                dom_bonus = 0.0
            else:
                dom_bonus = 0.5 if domain else 0.0
            base = cand_scores.get(eid, 0.0)
            succ_bonus = 0.35 if succ else -0.15
            score = base + dom_bonus + succ_bonus + 0.1 * float(conf)
            rec = ExperienceRecord(
                experience_id=eid,
                domain=dom,
                task_type=tt,
                prompt=pr,
                outcome_summary=out_s,
                strategy=strat,
                success=bool(succ),
                confidence=float(conf),
                timestamp=float(ts),
                metadata=json.loads(mjson) if mjson else {},
            )
            ranked.append((score, rec))
        ranked.sort(key=lambda x: -x[0])
        return [r for _, r in ranked[:top_k]]

    def strategy_success_rate(self, domain: str, strategy: str, prior_alpha: float = 2.0, prior_beta: float = 1.0) -> Tuple[float, int]:
        """Laplace/Beta-smoothed empirical success probability and sample count."""
        succ, total = self._strategy_stats.get((domain or "general", strategy or "general"), (0, 0))
        prob = (succ + prior_alpha) / (total + prior_alpha + prior_beta)
        return round(prob, 4), total

    def consolidate_patterns(self, min_support: int = 3) -> List[Dict[str, Any]]:
        """Promote recurring high-success (domain, strategy) trajectories into generalized rules."""
        patterns: List[Dict[str, Any]] = []
        for (dom, strat), (succ, total) in sorted(self._strategy_stats.items(), key=lambda x: -x[1][1]):
            if total >= min_support:
                rate = succ / total
                patterns.append({
                    "domain": dom,
                    "strategy": strat,
                    "support": total,
                    "success_rate": round(rate, 3),
                    "recommendation": "PREFER" if rate >= 0.7 else ("CAUTION" if rate >= 0.4 else "AVOID"),
                })
        return patterns

    def stats(self) -> Dict[str, Any]:
        return {
            "total_experiences": self._total_count,
            "indexed_tokens": len(self._inverted_index),
            "tracked_strategies": len(self._strategy_stats),
            "persistent": self.db_path != ":memory:",
            "connected_to_core": self.mind is not None,
        }
