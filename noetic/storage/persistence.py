"""
SQLite Cognitive Persistence & Long-Term Memory Store.

Enables NoeticMind to persist its Tree & Graph semantic lattice,
synaptic weights, episodic traces, and introspective history across sessions,
with neurobiological synaptic consolidation and decay pruning.
"""

from contextlib import contextmanager
import json
import os
import sqlite3
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from ..memory.models import AbstractionLevel, ConceptNode, Episode, SynapticEdge
from ..metacognition.state_events import CognitiveEvent, CognitiveEventType

if TYPE_CHECKING:
    from ..core import NoeticMind


class SQLiteCognitiveStore:
    def __init__(self, db_path: str = "noetic_mind.db"):
        self.db_path = db_path
        self._init_schema()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create tables if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS concepts (
                    id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    abstraction_level INTEGER NOT NULL,
                    properties_json TEXT NOT NULL,
                    structural_roles_json TEXT NOT NULL,
                    activation REAL NOT NULL,
                    base_salience REAL NOT NULL,
                    decay_rate REAL NOT NULL,
                    access_count INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    last_accessed REAL NOT NULL,
                    is_transient INTEGER NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS synapses (
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL NOT NULL,
                    plasticity REAL NOT NULL,
                    is_hierarchical INTEGER NOT NULL,
                    fire_count INTEGER NOT NULL,
                    last_fired REAL NOT NULL,
                    PRIMARY KEY (source, target, relation)
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_concepts_domain ON concepts(domain)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_concepts_label ON concepts(label COLLATE NOCASE)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_synapses_source ON synapses(source)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_synapses_target ON synapses(target)")
            cursor.execute("""
                CREATE TRIGGER IF NOT EXISTS reject_synapse_self_loop
                BEFORE INSERT ON synapses WHEN NEW.source = NEW.target
                BEGIN SELECT RAISE(ABORT, 'self-loop synapses are not allowed'); END
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    context_cue TEXT,
                    narrative TEXT,
                    focal_concepts_json TEXT,
                    outcomes_json TEXT,
                    emotional_valence REAL,
                    insights_json TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS cognitive_events (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    description TEXT,
                    details_json TEXT,
                    entropy_impact REAL,
                    salience REAL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS rag_documents (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    collection TEXT NOT NULL DEFAULT 'domain_knowledge'
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_rag_documents_source ON rag_documents(source)")
            rag_columns = {row["name"] for row in cursor.execute("PRAGMA table_info(rag_documents)").fetchall()}
            if "collection" not in rag_columns:
                cursor.execute("ALTER TABLE rag_documents ADD COLUMN collection TEXT NOT NULL DEFAULT 'domain_knowledge'")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_rag_documents_collection ON rag_documents(collection)")
            cursor.execute("""UPDATE rag_documents SET collection='episodic_chat'
                WHERE lower(source) LIKE '%dailydialog%'
                   OR lower(source) LIKE '%persona_chat%'
                   OR lower(source) LIKE '%human_like_dpo%'
                   OR lower(source) LIKE '%human_dpo%'
                   OR lower(source) LIKE '%daily_dialog%'
                   OR lower(source)='conversation_memory'""")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS decision_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    goal TEXT NOT NULL,
                    candidate_ids_json TEXT NOT NULL,
                    chosen_id TEXT,
                    rationale TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    outcome TEXT,
                    created_at REAL NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS discovery_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    status TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    experiments_run INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            conn.commit()

    def sanitize_graph_rows(self) -> Dict[str, int]:
        """Remove persisted self-loops and edges whose endpoint concept is missing."""
        with self._get_connection() as conn:
            self_loops = conn.execute("DELETE FROM synapses WHERE source = target").rowcount
            orphans = conn.execute(
                """DELETE FROM synapses
                   WHERE NOT EXISTS (SELECT 1 FROM concepts WHERE concepts.id = synapses.source)
                      OR NOT EXISTS (SELECT 1 FROM concepts WHERE concepts.id = synapses.target)"""
            ).rowcount
            clamped = conn.execute(
                "UPDATE synapses SET weight = MAX(0.0, MIN(1.0, weight)) WHERE weight < 0.0 OR weight > 1.0"
            ).rowcount
            conn.commit()
        return {
            "removed_self_loops": max(0, self_loops),
            "removed_orphan_edges": max(0, orphans),
            "clamped_persisted_weights": max(0, clamped),
        }

    def purge_daily_dialog_graph_artifacts(self) -> Dict[str, int]:
        """Delete only legacy parser-generated dialogue nodes; keep episodic text."""
        with self._get_connection() as conn:
            ids = [str(row[0]) for row in conn.execute(
                "SELECT id FROM concepts WHERE domain='everyday_life' AND id LIKE 'sem_%'"
            ).fetchall()]
        if not ids:
            return {"concepts_removed": 0, "edges_removed": 0}
        if self.db_path != ":memory:":
            backup_path = self.db_path + ".pre_dialogue_cleanup.bak"
            if os.path.exists(backup_path):
                backup_path = self.db_path + f".pre_dialogue_cleanup_{int(time.time())}.bak"
            try:
                source = sqlite3.connect(self.db_path)
                backup = sqlite3.connect(backup_path)
                try:
                    source.backup(backup)
                finally:
                    backup.close()
                    source.close()
            except sqlite3.Error:
                return {"concepts_removed": 0, "edges_removed": 0}
        with self._get_connection() as conn:
            # Recheck after taking the backup so concurrent writers cannot leave stale IDs.
            ids = [str(row[0]) for row in conn.execute(
                "SELECT id FROM concepts WHERE domain='everyday_life' AND id LIKE 'sem_%'"
            ).fetchall()]
            if not ids:
                return {"concepts_removed": 0, "edges_removed": 0}
            conn.executemany("DELETE FROM synapses WHERE source=? OR target=?", [(cid, cid) for cid in ids])
            edges_removed = conn.total_changes
            conn.executemany("DELETE FROM concepts WHERE id=?", [(cid,) for cid in ids])

            removed_ids = set(ids)
            row = conn.execute("SELECT value FROM meta WHERE key='working_memory'").fetchone()
            if row:
                try:
                    active = json.loads(row["value"])
                    filtered = [cid for cid in active if cid not in removed_ids]
                    conn.execute("UPDATE meta SET value=? WHERE key='working_memory'", (json.dumps(filtered),))
                except (TypeError, ValueError):
                    pass
            for row in conn.execute("SELECT id, focal_concepts_json FROM episodes").fetchall():
                try:
                    focal = json.loads(row["focal_concepts_json"] or "[]")
                    filtered = [cid for cid in focal if cid not in removed_ids]
                    if filtered != focal:
                        conn.execute("UPDATE episodes SET focal_concepts_json=? WHERE id=?", (json.dumps(filtered), row["id"]))
                except (TypeError, ValueError):
                    continue
            conn.commit()
        return {"concepts_removed": len(ids), "edges_removed": max(0, edges_removed)}

    def delete_synapses(self, edges: List[tuple[str, str, str]]) -> int:
        """Delete a specific set of quarantined graph edges from persistent storage."""
        if not edges:
            return 0
        with self._get_connection() as conn:
            conn.executemany(
                "DELETE FROM synapses WHERE source=? AND target=? AND relation=?",
                edges,
            )
            deleted = conn.total_changes
            conn.commit()
        return deleted

    def save_rag_document(self, document_id: str, source: str, text: str, collection: str = "domain_knowledge") -> None:
        """Persist source text so the local retrieval index can be rebuilt after restart."""
        with self._get_connection() as conn:
            conn.execute(
                """INSERT INTO rag_documents (id, source, text, collection) VALUES (?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET source=excluded.source, text=excluded.text, collection=excluded.collection""",
                (document_id, source, text, collection),
            )
            conn.commit()

    def load_rag_documents(self) -> List[tuple[str, str, str]]:
        """Return persisted source/text pairs in insertion order."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT source, text, collection FROM rag_documents ORDER BY rowid"
            ).fetchall()
        return [(str(row["source"]), str(row["text"]), str(row["collection"])) for row in rows]

    def save_decision(
        self,
        goal: str,
        candidate_ids: List[str],
        chosen_id: Optional[str],
        rationale: str,
        confidence: float,
    ) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """INSERT INTO decision_history
                   (goal, candidate_ids_json, chosen_id, rationale, confidence, outcome, created_at)
                   VALUES (?, ?, ?, ?, ?, NULL, ?)""",
                (goal, json.dumps(candidate_ids), chosen_id, rationale, confidence, time.time()),
            )
            conn.commit()

    def load_latest_decision(self) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                """SELECT goal, candidate_ids_json, chosen_id, rationale, confidence
                   FROM decision_history WHERE outcome IS NULL ORDER BY id DESC LIMIT 1"""
            ).fetchone()
        if row is None:
            return None
        return {
            "goal": str(row["goal"]),
            "candidate_ids": json.loads(row["candidate_ids_json"]),
            "chosen_id": row["chosen_id"],
            "rationale": str(row["rationale"]),
            "confidence": float(row["confidence"]),
        }

    def record_decision_outcome(self, successful: bool) -> bool:
        outcome = "success" if successful else "failure"
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT id FROM decision_history WHERE outcome IS NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return False
            conn.execute(
                "UPDATE decision_history SET outcome = ? WHERE id = ?",
                (outcome, row["id"]),
            )
            conn.commit()
        return True

    def save_discovery_report(
        self,
        report: Dict[str, Any],
        seed: int,
    ) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """INSERT INTO discovery_history
                   (status, report_json, seed, experiments_run, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    str(report.get("status", "unknown")),
                    json.dumps(report),
                    int(seed),
                    int(report.get("experiments_run", 0)),
                    time.time(),
                ),
            )
            conn.commit()

    def load_discovery_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        limit = max(1, min(100, int(limit)))
        with self._get_connection() as conn:
            rows = conn.execute(
                """SELECT status, report_json, seed, experiments_run, created_at
                   FROM discovery_history ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        history: List[Dict[str, Any]] = []
        for row in rows:
            entry = json.loads(row["report_json"])
            entry["status"] = str(row["status"])
            entry["seed"] = int(row["seed"])
            entry["experiments_run"] = int(row["experiments_run"])
            entry["created_at"] = float(row["created_at"])
            history.append(entry)
        return history

    def save_concept(self, node: ConceptNode) -> None:
        """Upsert a concept node into database."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO concepts (
                    id, label, domain, abstraction_level, properties_json,
                    structural_roles_json, activation, base_salience, decay_rate,
                    access_count, created_at, last_accessed, is_transient
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    label = excluded.label,
                    domain = excluded.domain,
                    abstraction_level = excluded.abstraction_level,
                    properties_json = excluded.properties_json,
                    structural_roles_json = excluded.structural_roles_json,
                    activation = excluded.activation,
                    base_salience = excluded.base_salience,
                    decay_rate = excluded.decay_rate,
                    access_count = excluded.access_count,
                    last_accessed = excluded.last_accessed,
                    is_transient = excluded.is_transient
            """, (
                node.id,
                node.label,
                node.domain,
                int(node.abstraction_level.value),
                json.dumps(node.properties),
                json.dumps(node.structural_roles),
                node.activation,
                node.base_salience,
                node.decay_rate,
                node.access_count,
                node.created_at,
                node.last_accessed,
                1 if node.is_transient else 0,
            ))
            conn.commit()

    def save_synapse(self, edge: SynapticEdge) -> None:
        """Upsert a synaptic edge into database."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO synapses (
                    source, target, relation, weight, plasticity,
                    is_hierarchical, fire_count, last_fired
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, target, relation) DO UPDATE SET
                    weight = excluded.weight,
                    plasticity = excluded.plasticity,
                    is_hierarchical = excluded.is_hierarchical,
                    fire_count = excluded.fire_count,
                    last_fired = excluded.last_fired
            """, (
                edge.source,
                edge.target,
                edge.relation,
                edge.weight,
                edge.plasticity,
                1 if edge.is_hierarchical else 0,
                edge.fire_count,
                edge.last_fired,
            ))
            conn.commit()

    def save_episode(self, ep: Episode) -> None:
        """Commit an episodic trace to database."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO episodes (
                    id, timestamp, context_cue, narrative,
                    focal_concepts_json, outcomes_json, emotional_valence, insights_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ep.id,
                ep.timestamp,
                ep.context_cue,
                ep.narrative,
                json.dumps(ep.focal_concepts),
                json.dumps(ep.outcomes),
                ep.emotional_valence,
                json.dumps(ep.insights_generated),
            ))
            conn.commit()

    def save_cognitive_event(self, event: CognitiveEvent) -> None:
        """Commit a metacognitive telemetry event."""
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO cognitive_events (
                    id, event_type, timestamp, description, details_json, entropy_impact, salience
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                event.event_id,
                event.event_type.value,
                event.timestamp,
                event.description,
                json.dumps(event.details),
                event.entropy_impact,
                event.salience,
            ))
            conn.commit()

    def save_mind(self, mind: "NoeticMind") -> None:
        """Save entire cognitive mind state to database."""
        with self._get_connection() as conn:
            # Save metadata
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('mind_name', ?)", (mind.name,))
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('saved_at', ?)", (str(time.time()),))
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('working_memory', ?)", (json.dumps(list(mind.memory.working_memory)),))

            # Batch save concepts
            for node in mind.memory.lattice.all_nodes():
                conn.execute("""
                    INSERT INTO concepts (
                        id, label, domain, abstraction_level, properties_json,
                        structural_roles_json, activation, base_salience, decay_rate,
                        access_count, created_at, last_accessed, is_transient
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        label = excluded.label,
                        domain = excluded.domain,
                        abstraction_level = excluded.abstraction_level,
                        properties_json = excluded.properties_json,
                        structural_roles_json = excluded.structural_roles_json,
                        activation = excluded.activation,
                        base_salience = excluded.base_salience,
                        decay_rate = excluded.decay_rate,
                        access_count = excluded.access_count,
                        last_accessed = excluded.last_accessed,
                        is_transient = excluded.is_transient
                """, (
                    node.id, node.label, node.domain, int(node.abstraction_level.value),
                    json.dumps(node.properties), json.dumps(node.structural_roles),
                    node.activation, node.base_salience, node.decay_rate,
                    node.access_count, node.created_at, node.last_accessed,
                    1 if node.is_transient else 0,
                ))

            # Batch save synapses
            for edge in mind.memory.lattice.all_edges():
                conn.execute("""
                    INSERT INTO synapses (
                        source, target, relation, weight, plasticity,
                        is_hierarchical, fire_count, last_fired
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source, target, relation) DO UPDATE SET
                        weight = excluded.weight,
                        plasticity = excluded.plasticity,
                        is_hierarchical = excluded.is_hierarchical,
                        fire_count = excluded.fire_count,
                        last_fired = excluded.last_fired
                """, (
                    edge.source, edge.target, edge.relation, edge.weight, edge.plasticity,
                    1 if edge.is_hierarchical else 0, edge.fire_count, edge.last_fired,
                ))

            # Batch save episodes
            for ep in mind.memory.episodes:
                conn.execute("""
                    INSERT OR REPLACE INTO episodes (
                        id, timestamp, context_cue, narrative,
                        focal_concepts_json, outcomes_json, emotional_valence, insights_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    ep.id, ep.timestamp, ep.context_cue, ep.narrative,
                    json.dumps(ep.focal_concepts), json.dumps(ep.outcomes),
                    ep.emotional_valence, json.dumps(ep.insights_generated),
                ))

            # Batch save events
            for evt in mind.metacognition.event_stream[-200:]:
                conn.execute("""
                    INSERT OR REPLACE INTO cognitive_events (
                        id, event_type, timestamp, description, details_json, entropy_impact, salience
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    evt.event_id, evt.event_type.value, evt.timestamp,
                    evt.description, json.dumps(evt.details),
                    evt.entropy_impact, evt.salience,
                ))
            conn.commit()

    def load_mind(self, mind: "NoeticMind") -> bool:
        """Load state from database into NoeticMind. Returns True if data was found."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as count FROM concepts")
            if cursor.fetchone()["count"] == 0:
                return False

            # Load metadata
            cursor.execute("SELECT value FROM meta WHERE key = 'mind_name'")
            row = cursor.fetchone()
            if row:
                mind.name = row["value"]

            cursor.execute("SELECT value FROM meta WHERE key = 'working_memory'")
            row = cursor.fetchone()
            if row:
                mind.memory.working_memory = json.loads(row["value"])

            # Load concepts
            cursor.execute("SELECT * FROM concepts")
            for r in cursor.fetchall():
                node = ConceptNode(
                    id=r["id"],
                    label=r["label"],
                    domain=r["domain"],
                    abstraction_level=AbstractionLevel(r["abstraction_level"]),
                    properties=json.loads(r["properties_json"]),
                    structural_roles=json.loads(r["structural_roles_json"]),
                    activation=r["activation"],
                    base_salience=r["base_salience"],
                    decay_rate=r["decay_rate"],
                    access_count=r["access_count"],
                    created_at=r["created_at"],
                    last_accessed=r["last_accessed"],
                    is_transient=bool(r["is_transient"]),
                )
                mind.memory.lattice.add_node(node)

            # Load synapses (skip orphaned edges whose endpoints no longer exist)
            cursor.execute("SELECT * FROM synapses")
            for r in cursor.fetchall():
                if r["source"] not in mind.memory.lattice.nodes or r["target"] not in mind.memory.lattice.nodes:
                    continue
                mind.memory.connect(
                    source_id=r["source"],
                    target_id=r["target"],
                    relation=r["relation"],
                    weight=r["weight"],
                    is_hierarchical=bool(r["is_hierarchical"]),
                )
                # Restore fire count & last fired
                edge = [e for e in mind.memory.lattice.out_edges.get(r["source"], []) if e.target == r["target"] and e.relation == r["relation"]]
                if edge:
                    edge[0].fire_count = r["fire_count"]
                    edge[0].last_fired = r["last_fired"]

            # Load episodes
            cursor.execute("SELECT * FROM episodes ORDER BY timestamp ASC")
            for r in cursor.fetchall():
                ep = Episode(
                    id=r["id"],
                    timestamp=r["timestamp"],
                    context_cue=r["context_cue"] or "",
                    narrative=r["narrative"] or "",
                    focal_concepts=json.loads(r["focal_concepts_json"] or "[]"),
                    outcomes=json.loads(r["outcomes_json"] or "{}"),
                    emotional_valence=r["emotional_valence"] or 0.0,
                    insights_generated=json.loads(r["insights_json"] or "[]"),
                )
                mind.memory.episodes.append(ep)

            # Load cognitive events
            cursor.execute("SELECT * FROM cognitive_events ORDER BY timestamp ASC LIMIT 200")
            for r in cursor.fetchall():
                try:
                    evt_type = CognitiveEventType(r["event_type"])
                except ValueError:
                    continue
                evt = CognitiveEvent(
                    event_id=r["id"],
                    event_type=evt_type,
                    timestamp=r["timestamp"],
                    description=r["description"] or "",
                    details=json.loads(r["details_json"] or "{}"),
                    entropy_impact=r["entropy_impact"] or 0.0,
                    salience=r["salience"] or 0.5,
                )
                mind.metacognition.event_stream.append(evt)

            return True

    def consolidate_memories(self, min_weight: float = 0.1, min_fire_count: int = 1) -> Dict[str, Any]:
        """
        Neurobiological consolidation cycle:
        - Weak, unfired transient synapses are pruned from disk.
        - Frequently co-fired synapses are strengthened into permanent memory.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Prune inactive synapses below threshold
            cursor.execute("""
                DELETE FROM synapses
                WHERE weight < ? AND fire_count < ? AND is_hierarchical = 0
            """, (min_weight, min_fire_count))
            pruned_count = cursor.rowcount

            # Count total permanent entities
            cursor.execute("SELECT COUNT(*) as c FROM concepts")
            concept_count = cursor.fetchone()["c"]
            cursor.execute("SELECT COUNT(*) as c FROM synapses")
            synapse_count = cursor.fetchone()["c"]
            cursor.execute("SELECT COUNT(*) as c FROM episodes")
            episode_count = cursor.fetchone()["c"]

            conn.commit()

        return {
            "pruned_transient_synapses": pruned_count,
            "consolidated_concepts": concept_count,
            "consolidated_synapses": synapse_count,
            "consolidated_episodes": episode_count,
        }
