"""
Memory Governance & Provenance Ledger for NoeticMind.

Tracks origin, trust tier, verification lineage, quarantine/revocation state,
and automated staleness/contradiction audits across concepts, beliefs, and learned Q&As.
"""

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
import time
from typing import Any, Dict, List, Optional, Set, Tuple


SOURCE_TRUST_LEVELS: Dict[str, float] = {
    "verified": 0.95,
    "dataset": 0.80,
    "user_text": 0.45,
}


def classify_source_tier(source: str) -> str:
    """Map an origin source string to one of: verified > dataset > user_text."""
    low = (source or "").lower()
    if any(k in low for k in ("verified", "core_invariant", "rule_base", "system_verified", "curated_core")):
        return "verified"
    if any(k in low for k in (
        "huggingface", "squad", "openbookqa", "commonsenseqa", "codealpaca",
        "wikipedia", "dataset", "curated", "seed", "corpus", "world_state",
    )):
        return "dataset"
    return "user_text"


def _default_trust_for_source(source: str) -> float:
    low = (source or "").lower()
    if any(k in low for k in ("verified", "core_invariant", "rule_base", "system_verified")):
        return SOURCE_TRUST_LEVELS["verified"]
    if any(k in low for k in ("huggingface", "squad", "openbookqa", "commonsenseqa", "codealpaca", "curated")):
        return 0.90
    if any(k in low for k in ("wikipedia", "dataset", "seed", "corpus")):
        return SOURCE_TRUST_LEVELS["dataset"]
    if any(k in low for k in ("discovery", "inference", "curiosity", "prediction")):
        return 0.72
    if any(k in low for k in ("speculation", "unverified", "rumor", "unknown")):
        return 0.35
    if any(k in low for k in ("user_text", "user", "session", "chat", "prompt")):
        return SOURCE_TRUST_LEVELS["user_text"]
    return 0.70


@dataclass
class ProvenanceRecord:
    item_id: str
    item_kind: str  # "concept" | "belief" | "learned_qa" | "episode" | "rule"
    origin_source: str
    trust_score: float
    status: str = "active"  # "active" | "quarantined" | "revoked"
    source_tier: str = "dataset"  # "verified" | "dataset" | "user_text"
    protected: bool = False
    claim_type: str = "fact"  # "fact" | "assumption" | "hypothetical"
    created_at: float = field(default_factory=time.time)
    last_verified_at: float = field(default_factory=time.time)
    verification_count: int = 1
    quarantine_reason: str = ""
    lineage: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "item_kind": self.item_kind,
            "origin_source": self.origin_source,
            "source_tier": self.source_tier,
            "trust_score": round(self.trust_score, 3),
            "status": self.status,
            "protected": self.protected,
            "claim_type": self.claim_type,
            "created_at": self.created_at,
            "last_verified_at": self.last_verified_at,
            "verification_count": self.verification_count,
            "quarantine_reason": self.quarantine_reason,
            "lineage": list(self.lineage[-10:]),
        }


class MemoryGovernance:
    """Enforces provenance tracking, protected core rules, trust gating, snapshots/rollback, and simulation-first promotion."""

    def __init__(self, mind: Any, min_trust_threshold: float = 0.35) -> None:
        self.mind = mind
        self.min_trust_threshold = min_trust_threshold
        self.records: Dict[str, ProvenanceRecord] = {}
        self.quarantined_ids: Set[str] = set()
        self.revoked_ids: Set[str] = set()
        self.protected_ids: Set[str] = set()
        self.audit_log: List[Dict[str, Any]] = []
        self.snapshots: List[Dict[str, Any]] = []
        self.change_log: List[Dict[str, Any]] = []

    def register(
        self,
        item_id: str,
        item_kind: str,
        source: str,
        trust_score: Optional[float] = None,
        note: str = "admitted",
        protected: bool = False,
        claim_type: str = "fact",
    ) -> ProvenanceRecord:
        """Record or update provenance for a memory item and enforce admission & core-protection gates."""
        score = float(trust_score) if trust_score is not None else _default_trust_for_source(source)
        score = max(0.0, min(1.0, score))
        tier = classify_source_tier(source)
        now = time.time()

        if item_id in self.revoked_ids:
            rec = self.records.get(item_id)
            if rec:
                rec.lineage.append({"event": "blocked_readmission", "actor": source, "ts": now, "note": "revoked"})
                return rec

        existing = self.records.get(item_id)
        if existing:
            allowed, block_reason = self.can_modify(item_id, source=source, claim_type=claim_type)
            if not allowed:
                existing.lineage.append({"event": "blocked_mutation", "actor": source, "ts": now, "note": block_reason})
                existing.lineage = existing.lineage[-12:]
                self._log_change("blocked", item_id, f"blocked update ({block_reason})", note, source)
                return existing
            existing.last_verified_at = now
            existing.verification_count += 1
            existing.trust_score = round((existing.trust_score + score) / 2.0, 3)
            existing.lineage.append({"event": "reinforced", "actor": source, "ts": now, "note": note})
            existing.lineage = existing.lineage[-12:]
            return existing

        status = "active"
        q_reason = ""
        if score < self.min_trust_threshold:
            status = "quarantined"
            q_reason = f"below_trust_threshold({score:.2f}<{self.min_trust_threshold:.2f})"
            self.quarantined_ids.add(item_id)

        rec = ProvenanceRecord(
            item_id=item_id,
            item_kind=item_kind,
            origin_source=source or "unknown",
            source_tier=tier,
            trust_score=score,
            status=status,
            protected=bool(protected or item_id in self.protected_ids),
            claim_type=claim_type,
            created_at=now,
            last_verified_at=now,
            quarantine_reason=q_reason,
            lineage=[{"event": note, "actor": source or "unknown", "ts": now, "trust": round(score, 3)}],
        )
        if rec.protected:
            self.protected_ids.add(item_id)
        self.records[item_id] = rec
        return rec

    def protect(self, item_id: str, reason: str = "core_invariant", actor: str = "verified") -> ProvenanceRecord:
        """Mark an item or rule as protected=True so automated or user_text mutations are blocked."""
        self.protected_ids.add(item_id)
        rec = self.records.get(item_id)
        if rec is None:
            rec = self.register(
                item_id,
                "rule",
                source=actor,
                trust_score=SOURCE_TRUST_LEVELS["verified"],
                note=reason,
                protected=True,
            )
        else:
            rec.protected = True
            rec.source_tier = "verified"
            rec.trust_score = max(rec.trust_score, SOURCE_TRUST_LEVELS["verified"])
            rec.lineage.append({"event": "protected", "actor": actor, "ts": time.time(), "note": reason})
            rec.lineage = rec.lineage[-12:]
        self._log_change("protect", item_id, "protected=True", reason, actor)
        return rec

    def is_protected(self, item_id: str) -> bool:
        rec = self.records.get(item_id)
        return item_id in self.protected_ids or bool(rec and rec.protected)

    def can_modify(
        self,
        item_id: str,
        source: str = "user_text",
        claim_type: str = "fact",
    ) -> Tuple[bool, str]:
        """Enforce Step 1 (protected items), Step 2 (source hierarchy), & ConflictResolutionHierarchy."""
        tier = classify_source_tier(source)
        existing = self.records.get(item_id)
        incoming_tier = "HYPOTHETICAL" if (claim_type or "fact").lower() in ("assumption", "hypothetical") else (
            "VERIFIED_FACT" if tier == "verified" else "DATASET" if tier == "dataset" else "USER_TEXT"
        )
        resolver = getattr(self.mind, "conflict_resolver", None)

        if self.is_protected(item_id):
            if resolver is not None:
                from ..conflict_resolver import ConflictCandidate
                resolver.resolve(
                    ConflictCandidate(label=item_id, tier="PROTECTED_CORE", confidence=1.0, protected=True),
                    ConflictCandidate(label=source, tier=incoming_tier, confidence=0.5),
                )
            return False, "blocked:protected_core_item"
        if (claim_type or "fact").lower() in ("assumption", "hypothetical"):
            if resolver is not None and existing is not None:
                from ..conflict_resolver import ConflictCandidate
                ex_tier = "VERIFIED_FACT" if existing.source_tier == "verified" else "DATASET" if existing.source_tier == "dataset" else "USER_TEXT"
                resolver.resolve(
                    ConflictCandidate(label=item_id, tier=ex_tier, confidence=existing.trust_score),
                    ConflictCandidate(label=source, tier="HYPOTHETICAL", confidence=0.5),
                )
            return False, "blocked:hypothetical_isolated_to_simulation"
        if tier == "user_text" and existing is not None and existing.source_tier in ("verified", "dataset"):
            if resolver is not None:
                from ..conflict_resolver import ConflictCandidate
                ex_tier = "VERIFIED_FACT" if existing.source_tier == "verified" else "DATASET"
                resolver.resolve(
                    ConflictCandidate(label=item_id, tier=ex_tier, confidence=existing.trust_score),
                    ConflictCandidate(label=source, tier="USER_TEXT", confidence=0.45),
                )
            return False, "blocked:user_text_cannot_override_core"
        return True, "allowed"

    def _log_change(
        self,
        action: str,
        item_id: str,
        what_changed: str,
        why: str,
        source: str,
    ) -> Dict[str, Any]:
        now = time.time()
        entry = {
            "id": len(self.change_log) + 1,
            "action": action,
            "item_id": item_id,
            "what_changed": what_changed,
            "why": why,
            "source": source,
            "source_tier": classify_source_tier(source),
            "timestamp": now,
            "date": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        }
        self.change_log.append(entry)
        self.change_log = self.change_log[-100:]
        return entry

    def take_snapshot(self, reason: str = "pre_change") -> Dict[str, Any]:
        """Step 3: Save a copy of the governance core + world_state beliefs before mutation."""
        now = time.time()
        beliefs_copy: Dict[str, Any] = {}
        if hasattr(self.mind, "world_state") and hasattr(self.mind.world_state, "beliefs"):
            beliefs_copy = copy.deepcopy(self.mind.world_state.beliefs)
        snap = {
            "snapshot_id": len(self.snapshots) + 1,
            "reason": reason,
            "timestamp": now,
            "date": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "records": {k: copy.deepcopy(v.to_dict()) for k, v in self.records.items()},
            "quarantined_ids": sorted(self.quarantined_ids),
            "revoked_ids": sorted(self.revoked_ids),
            "protected_ids": sorted(self.protected_ids),
            "beliefs": beliefs_copy,
        }
        self.snapshots.append(snap)
        self.snapshots = self.snapshots[-25:]
        return {
            "snapshot_id": snap["snapshot_id"],
            "reason": reason,
            "timestamp": now,
            "date": snap["date"],
        }

    def rollback(self) -> Dict[str, Any]:
        """Step 3: Restore the last saved core snapshot and log the rollback."""
        if not self.snapshots:
            return {"ok": False, "error": "no_snapshot_available"}
        snap = self.snapshots.pop()
        restored_records: Dict[str, ProvenanceRecord] = {}
        for k, d in snap["records"].items():
            restored_records[k] = ProvenanceRecord(
                item_id=d["item_id"],
                item_kind=d.get("item_kind", "unknown"),
                origin_source=d.get("origin_source", "unknown"),
                source_tier=d.get("source_tier", classify_source_tier(d.get("origin_source", "unknown"))),
                trust_score=float(d.get("trust_score", 0.5)),
                status=d.get("status", "active"),
                protected=bool(d.get("protected", False)),
                claim_type=d.get("claim_type", "fact"),
                created_at=float(d.get("created_at", time.time())),
                last_verified_at=float(d.get("last_verified_at", time.time())),
                verification_count=int(d.get("verification_count", 1)),
                quarantine_reason=d.get("quarantine_reason", ""),
                lineage=list(d.get("lineage", [])),
            )
        self.records = restored_records
        self.quarantined_ids = set(snap["quarantined_ids"])
        self.revoked_ids = set(snap["revoked_ids"])
        self.protected_ids = set(snap["protected_ids"])
        if hasattr(self.mind, "world_state") and hasattr(self.mind.world_state, "beliefs"):
            self.mind.world_state.beliefs = copy.deepcopy(snap["beliefs"])
        self._log_change(
            "rollback",
            "*",
            f"restored snapshot #{snap['snapshot_id']}",
            snap.get("reason", "rollback"),
            "system_verified",
        )
        return {
            "ok": True,
            "restored_snapshot_id": snap["snapshot_id"],
            "reason": snap.get("reason", ""),
        }

    def propose_and_simulate_change(
        self,
        item_id: str,
        proposed_claim: str,
        source: str = "user_text",
        claim_type: str = "fact",
        reason: str = "proposed_update",
        confidence: float = 0.75,
    ) -> Dict[str, Any]:
        """Step 4: Copy core into simulation, apply proposed change there first, and promote only if safe."""
        sim_beliefs: Dict[str, Any] = {}
        if hasattr(self.mind, "world_state") and hasattr(self.mind.world_state, "beliefs"):
            sim_beliefs = copy.deepcopy(self.mind.world_state.beliefs)

        sim_beliefs[item_id] = {
            "claim_id": item_id,
            "claim": proposed_claim,
            "confidence": float(confidence),
            "status": "hypothetical" if claim_type in ("assumption", "hypothetical") else "simulated",
            "source": source,
            "source_tier": classify_source_tier(source),
            "claim_type": claim_type,
        }

        allowed, block_reason = self.can_modify(item_id, source=source, claim_type=claim_type)
        inf_verifier = getattr(self.mind, "influence_verifier", None)
        if allowed and inf_verifier is not None:
            inf_v = inf_verifier.verify_influence(
                source=source,
                target_id=item_id,
                claim_type=claim_type,
                delta_confidence=float(confidence) - 0.5,
            )
            if inf_v.verdict in ("BLOCK", "ISOLATE", "QUARANTINE"):
                allowed = False
                block_reason = inf_v.reason
        if not allowed:
            self._log_change("simulated_only", item_id, f"isolated in simulation: {proposed_claim[:80]}", block_reason, source)
            return {
                "simulated": True,
                "promoted": False,
                "reason": block_reason,
                "sim_preview": sim_beliefs[item_id],
            }

        snap_meta = self.take_snapshot(reason=f"before_promote:{item_id}")
        if hasattr(self.mind, "world_state") and hasattr(self.mind.world_state, "beliefs"):
            self.mind.world_state.beliefs[item_id] = {
                "claim_id": item_id,
                "claim": proposed_claim,
                "confidence": float(confidence),
                "status": "supported" if confidence >= 0.70 else "uncertain",
                "evidence_ids": [f"sim_{snap_meta['snapshot_id']}"],
                "supporting_evidence": [f"sim_{snap_meta['snapshot_id']}"],
                "contradicting_evidence": [],
                "supporting_sources": [source],
                "contradicting_sources": [],
                "last_updated": time.time(),
            }
        self.register(item_id, "belief", source=source, trust_score=confidence, note=reason, claim_type=claim_type)
        self._log_change("promoted", item_id, proposed_claim[:120], reason, source)
        return {
            "simulated": True,
            "promoted": True,
            "reason": "promoted_after_simulation",
            "snapshot_id": snap_meta["snapshot_id"],
            "sim_preview": sim_beliefs[item_id],
        }

    def is_trusted(self, item_id: str) -> bool:
        return item_id not in self.quarantined_ids and item_id not in self.revoked_ids

    def quarantine(self, item_id: str, reason: str = "contested_or_untrusted", actor: str = "governance") -> Optional[ProvenanceRecord]:
        if self.is_protected(item_id):
            rec = self.records.get(item_id)
            if rec:
                rec.lineage.append({"event": "blocked_quarantine", "actor": actor, "ts": time.time(), "note": "protected"})
            self._log_change("blocked", item_id, "blocked quarantine on protected item", reason, actor)
            return rec
        now = time.time()
        rec = self.records.get(item_id)
        if rec is None:
            rec = self.register(item_id, "unknown", actor, trust_score=0.25, note="auto_registered_for_quarantine")
        rec.status = "quarantined"
        rec.quarantine_reason = reason
        rec.trust_score = min(rec.trust_score, 0.25)
        rec.lineage.append({"event": "quarantined", "actor": actor, "ts": now, "note": reason})
        self.quarantined_ids.add(item_id)
        self._log_change("quarantine", item_id, "status=quarantined", reason, actor)
        return rec

    def verify(self, item_id: str, verifier: str = "user", confidence_boost: float = 0.12) -> Optional[ProvenanceRecord]:
        now = time.time()
        rec = self.records.get(item_id)
        if rec is None or item_id in self.revoked_ids:
            return rec
        rec.status = "active"
        rec.quarantine_reason = ""
        rec.trust_score = min(1.0, round(rec.trust_score + confidence_boost, 3))
        rec.last_verified_at = now
        rec.verification_count += 1
        rec.lineage.append({"event": "verified", "actor": verifier, "ts": now, "trust": rec.trust_score})
        self.quarantined_ids.discard(item_id)
        return rec

    def revoke(self, item_id: str, reason: str = "revoked_by_policy", actor: str = "governance") -> Optional[ProvenanceRecord]:
        if self.is_protected(item_id):
            rec = self.records.get(item_id)
            if rec:
                rec.lineage.append({"event": "blocked_revoke", "actor": actor, "ts": time.time(), "note": "protected"})
            self._log_change("blocked", item_id, "blocked revoke on protected item", reason, actor)
            return rec
        now = time.time()
        rec = self.records.get(item_id)
        if rec is None:
            rec = self.register(item_id, "unknown", actor, trust_score=0.0, note="revoked")
        rec.status = "revoked"
        rec.quarantine_reason = reason
        rec.trust_score = 0.0
        rec.lineage.append({"event": "revoked", "actor": actor, "ts": now, "note": reason})
        self.quarantined_ids.discard(item_id)
        self.revoked_ids.add(item_id)
        self._log_change("revoke", item_id, "status=revoked", reason, actor)
        return rec

    def get_provenance(self, item_id: str) -> Optional[Dict[str, Any]]:
        rec = self.records.get(item_id)
        return rec.to_dict() if rec else None

    def audit(self) -> Dict[str, Any]:
        """Audit governed items and WorldStateModel beliefs; auto-quarantine refuted/low-trust claims."""
        newly_quarantined = 0
        if hasattr(self.mind, "world_state"):
            for claim_id, belief in list(self.mind.world_state.beliefs.items()):
                conf = float(belief.get("confidence", 0.5))
                status = belief.get("status", "")
                if claim_id not in self.records:
                    self.register(
                        claim_id,
                        "belief",
                        source=str((belief.get("supporting_sources") or ["world_state"])[0]),
                        trust_score=conf,
                        note="audit_sync",
                    )
                if (status == "refuted" or conf <= 0.25) and claim_id not in self.quarantined_ids and claim_id not in self.revoked_ids:
                    self.quarantine(claim_id, reason=f"audit:{status or 'low_confidence'}", actor="governance_audit")
                    newly_quarantined += 1

        report = {
            "total_governed": len(self.records),
            "active": sum(1 for r in self.records.values() if r.status == "active"),
            "quarantined": len(self.quarantined_ids),
            "revoked": len(self.revoked_ids),
            "newly_quarantined": newly_quarantined,
            "timestamp": time.time(),
        }
        self.audit_log.append(report)
        self.audit_log = self.audit_log[-20:]
        return report

    def quarantined_items(self) -> List[Dict[str, Any]]:
        """Return currently quarantined items with their reasons and origin sources."""
        out: List[Dict[str, Any]] = []
        for iid in sorted(self.quarantined_ids):
            rec = self.records.get(iid)
            if rec:
                out.append({
                    "item_id": rec.item_id,
                    "kind": rec.item_kind,
                    "source": rec.origin_source,
                    "trust_score": round(rec.trust_score, 3),
                    "reason": rec.quarantine_reason or "unspecified",
                })
        return out

    def least_trustworthy_beliefs(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Return governed items sorted by lowest trust_score."""
        ranked = sorted(self.records.values(), key=lambda r: r.trust_score)
        return [
            {
                "item_id": r.item_id,
                "kind": r.item_kind,
                "source": r.origin_source,
                "trust_score": round(r.trust_score, 3),
                "status": r.status,
            }
            for r in ranked[:limit]
        ]

    def top_contradiction_sources(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Rank sources by how many contested/contradicted or quarantined claims they produced."""
        counts: Dict[str, int] = {}
        if hasattr(self.mind, "world_state"):
            for belief in self.mind.world_state.beliefs.values():
                if belief.get("status") == "contested":
                    for src in belief.get("supporting_sources", []) + belief.get("contradicting_sources", []):
                        counts[str(src)] = counts.get(str(src), 0) + 1
        for iid in self.quarantined_ids:
            rec = self.records.get(iid)
            if rec:
                counts[rec.origin_source] = counts.get(rec.origin_source, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        return [{"source": src, "contradictions": cnt} for src, cnt in ranked[:limit]]

    def save_json(self, filepath: str) -> None:
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "records": {k: v.to_dict() for k, v in self.records.items()},
                        "quarantined_ids": sorted(self.quarantined_ids),
                        "revoked_ids": sorted(self.revoked_ids),
                        "protected_ids": sorted(self.protected_ids),
                        "change_log": list(self.change_log[-50:]),
                    },
                    f,
                    ensure_ascii=False,
                )
        except (OSError, TypeError, ValueError):
            pass

    def load_json(self, filepath: str) -> bool:
        if not filepath or not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, d in (data.get("records") or {}).items():
                self.records[k] = ProvenanceRecord(
                    item_id=d["item_id"],
                    item_kind=d.get("item_kind", "unknown"),
                    origin_source=d.get("origin_source", "unknown"),
                    source_tier=d.get("source_tier", classify_source_tier(d.get("origin_source", "unknown"))),
                    trust_score=float(d.get("trust_score", 0.5)),
                    status=d.get("status", "active"),
                    protected=bool(d.get("protected", False)),
                    claim_type=d.get("claim_type", "fact"),
                    created_at=float(d.get("created_at", time.time())),
                    last_verified_at=float(d.get("last_verified_at", time.time())),
                    verification_count=int(d.get("verification_count", 1)),
                    quarantine_reason=d.get("quarantine_reason", ""),
                    lineage=list(d.get("lineage", [])),
                )
            self.quarantined_ids = set(data.get("quarantined_ids", []))
            self.revoked_ids = set(data.get("revoked_ids", []))
            self.protected_ids = set(data.get("protected_ids", []))
            self.change_log = list(data.get("change_log", []))
            return True
        except (OSError, TypeError, ValueError):
            return False
