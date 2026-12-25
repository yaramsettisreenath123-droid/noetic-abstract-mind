"""Explicit belief store for NoeticMind.

Facts answer questions; beliefs track *which* fact is currently trusted, how
confident the system is, where it came from, and what it replaced.  The store
keeps revisions instead of overwriting history so corrections remain auditable.

Example
-------
>>> store.assert_belief("python", "created_by", "ada lovelace", 0.9, "user_statement")
>>> store.assert_belief(
...     "python", "created_by", "guido van rossum", 0.95,
...     "user_correction", functional=True,
... )
>>> store.active_for("python", "created_by").object
'guido van rossum'
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Tuple


_SOURCE_PRIORITY = {
    "user_correction": 4,
    "user_statement": 3,
    "document": 2,
    "verified": 2,
    "inference": 1,
    "unknown": 0,
}

# Predicates that naturally hold one value per subject.  A new value under one
# of these predicates supersedes the old value instead of coexisting with it.
_FUNCTIONAL_PREDICATES = frozenset({
    "created_by", "invented_by", "developed_by", "designed_by", "founded_by",
    "authored_by", "wrote", "located_in", "lives_in", "is_a", "has_category",
    "ceo_of", "capital_of", "spouse_of", "born_in", "died_in",
})

_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


def normalize_value(value: str) -> str:
    """Lowercase and strip articles/punctuation without losing meaningful words."""
    text = _ARTICLE_RE.sub("", (value or "").strip()).strip(" .!?,'\"")
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def normalize_predicate(predicate: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", (predicate or "").strip().lower()).strip("_")
    return text or "related_to"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


@dataclass
class BeliefEvidence:
    source: str
    kind: str = "user_statement"
    confidence: float = 0.9
    note: str = ""
    turn: int = 0
    timestamp: str = field(default_factory=_now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "kind": self.kind,
            "confidence": round(self.confidence, 3),
            "note": self.note,
            "turn": self.turn,
            "timestamp": self.timestamp,
        }


@dataclass
class Belief:
    subject: str
    predicate: str
    object: str
    confidence: float = 0.9
    source: str = "user_statement"
    status: str = "active"  # active | superseded | rejected | retracted
    functional: bool = False
    evidence: List[BeliefEvidence] = field(default_factory=list)
    supersedes: List[str] = field(default_factory=list)
    superseded_by: Optional[str] = None
    created_turn: int = 0
    updated_turn: int = 0

    @property
    def id(self) -> str:
        return f"{self.subject}|{self.predicate}|{self.object}"

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.subject, self.predicate, self.object)

    def add_evidence(self, evidence: BeliefEvidence) -> None:
        self.evidence.append(evidence)
        self.evidence = self.evidence[-12:]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "status": self.status,
            "functional": self.functional,
            "supersedes": list(self.supersedes),
            "superseded_by": self.superseded_by,
            "created_turn": self.created_turn,
            "updated_turn": self.updated_turn,
            "evidence": [e.to_dict() for e in self.evidence],
        }


class BeliefStore:
    """Confidence-and-provenance aware store with explicit belief revision."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.records: Dict[str, Belief] = {}
        self.revision_log: List[Dict[str, Any]] = []
        self.turn_index: int = 0

    # ------------------------------------------------------------------
    # Revision
    # ------------------------------------------------------------------
    def begin_turn(self) -> int:
        self.turn_index += 1
        return self.turn_index

    def assert_belief(
        self,
        subject: str,
        predicate: str,
        object: str,
        confidence: float = 0.9,
        source: str = "user_statement",
        *,
        functional: Optional[bool] = None,
        evidence_kind: str = "user_statement",
        note: str = "",
        turn: Optional[int] = None,
    ) -> Optional[Belief]:
        """Record a belief, superseding a conflicting functional value when needed."""
        subject_n = normalize_value(subject)
        predicate_n = normalize_predicate(predicate)
        object_n = normalize_value(object)
        if not subject_n or not object_n:
            return None

        if functional is None:
            functional = predicate_n in _FUNCTIONAL_PREDICATES
        confidence = max(0.05, min(0.99, round(float(confidence), 3)))
        turn_n = self.turn_index if turn is None else int(turn)
        source_n = (source or "unknown").strip().lower().replace(" ", "_")
        evidence = BeliefEvidence(
            source=source,
            kind=evidence_kind or source_n,
            confidence=confidence,
            note=note,
            turn=turn_n,
        )
        key = (subject_n, predicate_n, object_n)
        belief_id = f"{subject_n}|{predicate_n}|{object_n}"

        existing = self.records.get(belief_id)
        if existing is not None and existing.status == "active":
            existing.confidence = max(existing.confidence, confidence)
            existing.updated_turn = turn_n
            if _SOURCE_PRIORITY.get(source_n, 0) > _SOURCE_PRIORITY.get(existing.source, 0):
                existing.source = source_n
            existing.functional = existing.functional or bool(functional)
            existing.add_evidence(evidence)
            return existing

        new_belief = Belief(
            subject=subject_n,
            predicate=predicate_n,
            object=object_n,
            confidence=confidence,
            source=source_n,
            status="active",
            functional=bool(functional),
            evidence=[evidence],
            created_turn=turn_n,
            updated_turn=turn_n,
        )

        if functional:
            conflicts = [
                b for b in self.records.values()
                if b.status == "active"
                and b.subject == subject_n
                and b.predicate == predicate_n
                and b.object != object_n
            ]
            for old in conflicts:
                if self._should_supersede(old, new_belief):
                    old.status = "superseded"
                    old.superseded_by = new_belief.id
                    new_belief.supersedes.append(old.id)
                    self._log_revision(
                        subject_n, predicate_n, old, new_belief,
                        resolution="superseded", turn=turn_n,
                    )
                else:
                    new_belief.status = "rejected"
                    new_belief.superseded_by = old.id
                    self._log_revision(
                        subject_n, predicate_n, old, new_belief,
                        resolution="kept_existing", turn=turn_n,
                    )

        self.records[belief_id] = new_belief
        return new_belief

    def retract(self, subject: str, predicate: str, object: Optional[str] = None, reason: str = "") -> int:
        """Mark matching active beliefs as retracted (no replacement value)."""
        subject_n = normalize_value(subject)
        predicate_n = normalize_predicate(predicate)
        object_n = normalize_value(object) if object else None
        count = 0
        for belief in self.records.values():
            if (
                belief.status == "active"
                and belief.subject == subject_n
                and belief.predicate == predicate_n
                and (object_n is None or belief.object == object_n)
            ):
                belief.status = "retracted"
                count += 1
                self._log_revision(
                    subject_n, predicate_n, belief, None,
                    resolution=f"retracted:{reason}" if reason else "retracted",
                    turn=self.turn_index,
                )
        return count

    def _should_supersede(self, old: Belief, new: Belief) -> bool:
        old_prio = _SOURCE_PRIORITY.get(old.source, 0)
        new_prio = _SOURCE_PRIORITY.get(new.source, 0)
        if new_prio != old_prio:
            return new_prio > old_prio
        return new.confidence + 1e-9 >= old.confidence

    def _log_revision(
        self,
        subject: str,
        predicate: str,
        old: Belief,
        new: Optional[Belief],
        *,
        resolution: str,
        turn: int,
    ) -> None:
        self.revision_log.append({
            "turn": turn,
            "subject": subject,
            "predicate": predicate,
            "previous": old.object,
            "current": new.object if new is not None else None,
            "previous_confidence": round(old.confidence, 3),
            "current_confidence": round(new.confidence, 3) if new is not None else None,
            "previous_source": old.source,
            "current_source": new.source if new is not None else None,
            "resolution": resolution,
            "timestamp": _now(),
        })
        self.revision_log = self.revision_log[-200:]

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def query(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        object: Optional[str] = None,
        *,
        active_only: bool = True,
    ) -> List[Belief]:
        subject_n = normalize_value(subject) if subject else None
        predicate_n = normalize_predicate(predicate) if predicate else None
        object_n = normalize_value(object) if object else None
        out = []
        for belief in self.records.values():
            if active_only and belief.status != "active":
                continue
            if subject_n is not None and belief.subject != subject_n:
                continue
            if predicate_n is not None and belief.predicate != predicate_n:
                continue
            if object_n is not None and belief.object != object_n:
                continue
            out.append(belief)
        out.sort(key=lambda b: (-b.confidence, -b.updated_turn))
        return out

    def active_for(self, subject: str, predicate: str) -> Optional[Belief]:
        matches = self.query(subject, predicate, active_only=True)
        return matches[0] if matches else None

    def answer(self, subject: str, predicate: str) -> Optional[str]:
        from .cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "BeliefStore", "answer"):
            return None
        belief = self.active_for(subject, predicate)
        return belief.object if belief is not None else None

    def supersessions(self) -> List[Tuple[Belief, Belief]]:
        """Return (old, current) pairs, following revision chains to the terminal value."""
        pairs: List[Tuple[Belief, Belief]] = []
        for old in self.records.values():
            if old.status != "superseded" or not old.superseded_by:
                continue
            new = self.records.get(old.superseded_by)
            seen = set()
            while (
                new is not None
                and new.status == "superseded"
                and new.superseded_by
                and new.id not in seen
            ):
                seen.add(new.id)
                new = self.records.get(new.superseded_by)
            if new is not None and new.status == "active":
                pairs.append((old, new))
        pairs.sort(key=lambda pair: pair[1].updated_turn)
        return pairs

    def contradictions(self) -> List[Dict[str, Any]]:
        return [entry for entry in self.revision_log if entry["resolution"] == "superseded"]

    def history(self, subject: str, predicate: str) -> List[Belief]:
        subject_n = normalize_value(subject)
        predicate_n = normalize_predicate(predicate)
        return sorted(
            (
                b for b in self.records.values()
                if b.subject == subject_n and b.predicate == predicate_n
            ),
            key=lambda b: (b.created_turn, b.updated_turn),
        )

    # ------------------------------------------------------------------
    # Observability / persistence
    # ------------------------------------------------------------------
    def snapshot(self, limit: int = 10) -> List[Dict[str, Any]]:
        active = [b for b in self.records.values() if b.status == "active"]
        active.sort(key=lambda b: (-b.confidence, -b.updated_turn))
        return [b.to_dict() for b in active[:limit]]

    def summary(self) -> Dict[str, Any]:
        statuses: Dict[str, int] = {}
        for belief in self.records.values():
            statuses[belief.status] = statuses.get(belief.status, 0) + 1
        return {
            "total": len(self.records),
            "statuses": statuses,
            "revisions": len(self.revision_log),
            "active": statuses.get("active", 0),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "records": {bid: b.to_dict() for bid, b in self.records.items()},
            "revision_log": list(self.revision_log),
        }

    def load_dict(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.turn_index = int(data.get("turn_index", 0) or 0)
        self.revision_log = list(data.get("revision_log", []) or [])[-200:]
        self.records.clear()
        for belief_id, payload in (data.get("records") or {}).items():
            if not isinstance(payload, dict):
                continue
            belief = Belief(
                subject=payload.get("subject", ""),
                predicate=payload.get("predicate", ""),
                object=payload.get("object", ""),
                confidence=float(payload.get("confidence", 0.9) or 0.9),
                source=payload.get("source", "unknown"),
                status=payload.get("status", "active"),
                functional=bool(payload.get("functional", False)),
                supersedes=list(payload.get("supersedes", []) or []),
                superseded_by=payload.get("superseded_by"),
                created_turn=int(payload.get("created_turn", 0) or 0),
                updated_turn=int(payload.get("updated_turn", 0) or 0),
            )
            for ev in payload.get("evidence", []) or []:
                if isinstance(ev, dict):
                    belief.add_evidence(BeliefEvidence(
                        source=ev.get("source", "unknown"),
                        kind=ev.get("kind", "user_statement"),
                        confidence=float(ev.get("confidence", 0.9) or 0.9),
                        note=ev.get("note", ""),
                        turn=int(ev.get("turn", 0) or 0),
                        timestamp=ev.get("timestamp", _now()),
                    ))
            self.records[belief_id] = belief
