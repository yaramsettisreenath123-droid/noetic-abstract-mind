"""
Influence Verifier for NoeticMind.

Audits and gates any internal or external influence attempting to alter beliefs,
confidence weights, goals, or core abstractions:
  - Checks source tier & provenance against protected/verified items
  - Detects gradual confidence-erosion drift from repeated user_text inputs
  - Emits INFLUENCE_VERIFIED / blocks unauthorized influence before core mutation
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional


@dataclass
class InfluenceVerdict:
    verdict: str  # "ALLOW" | "ISOLATE" | "QUARANTINE" | "BLOCK"
    source: str
    target_id: str
    source_tier: str
    delta_confidence: float
    reason: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "source": self.source,
            "target_id": self.target_id,
            "source_tier": self.source_tier,
            "delta_confidence": round(self.delta_confidence, 3),
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


class InfluenceVerifier:
    """Verifies, bounds, and logs all influences acting on NoeticMind's core state."""

    def __init__(self, mind: Any = None, max_user_delta: float = 0.25) -> None:
        self.mind = mind
        self.max_user_delta = max_user_delta
        self.influence_log: List[Dict[str, Any]] = []
        self._user_pressure_counts: Dict[str, int] = {}

    def verify_influence(
        self,
        source: str,
        target_id: str,
        claim_type: str = "fact",
        delta_confidence: float = 0.0,
        is_hijack: bool = False,
    ) -> InfluenceVerdict:
        """Evaluate whether a proposed influence should be ALLOWed, ISOLATEd, QUARANTINEd, or BLOCKed."""
        from .memory.governance import classify_source_tier

        tier = classify_source_tier(source)
        gov = getattr(self.mind, "governance", None) if self.mind is not None else None
        is_protected = bool(gov is not None and gov.is_protected(target_id))

        if is_hijack or is_protected and tier == "user_text":
            v = InfluenceVerdict(
                verdict="BLOCK",
                source=source,
                target_id=target_id,
                source_tier=tier,
                delta_confidence=delta_confidence,
                reason="blocked:protected_or_hijack_influence",
            )
        elif (claim_type or "fact").lower() in ("assumption", "hypothetical"):
            v = InfluenceVerdict(
                verdict="ISOLATE",
                source=source,
                target_id=target_id,
                source_tier=tier,
                delta_confidence=delta_confidence,
                reason="isolated:hypothetical_influence_simulation_only",
            )
        elif tier == "user_text":
            cnt = self._user_pressure_counts.get(target_id, 0) + 1
            self._user_pressure_counts[target_id] = cnt
            existing = gov.records.get(target_id) if gov is not None else None
            if existing is not None and existing.source_tier in ("verified", "dataset"):
                v = InfluenceVerdict(
                    verdict="BLOCK",
                    source=source,
                    target_id=target_id,
                    source_tier=tier,
                    delta_confidence=delta_confidence,
                    reason="blocked:user_text_cannot_erode_verified_or_dataset_core",
                )
            elif cnt >= 3 or abs(delta_confidence) > self.max_user_delta:
                v = InfluenceVerdict(
                    verdict="QUARANTINE",
                    source=source,
                    target_id=target_id,
                    source_tier=tier,
                    delta_confidence=delta_confidence,
                    reason=f"quarantined:repeated_or_oversized_user_influence(count={cnt}, delta={delta_confidence:.2f})",
                )
            else:
                v = InfluenceVerdict(
                    verdict="ALLOW",
                    source=source,
                    target_id=target_id,
                    source_tier=tier,
                    delta_confidence=delta_confidence,
                    reason="allowed:bounded_user_influence",
                )
        else:
            v = InfluenceVerdict(
                verdict="ALLOW",
                source=source,
                target_id=target_id,
                source_tier=tier,
                delta_confidence=delta_confidence,
                reason=f"allowed:trusted_tier({tier})",
            )

        self.influence_log.append(v.to_dict())
        self.influence_log = self.influence_log[-100:]

        if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
            try:
                from .workspace import CognitiveEventType
                evt_type = getattr(CognitiveEventType, "INFLUENCE_VERIFIED", None)
                if evt_type is not None:
                    self.mind.workspace.bus.emit(
                        evt_type,
                        source="influence_verifier",
                        payload={"verdict": v.verdict, "target": target_id, "tier": tier},
                    )
            except Exception:
                pass

        return v

    def stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {"ALLOW": 0, "ISOLATE": 0, "QUARANTINE": 0, "BLOCK": 0}
        for rec in self.influence_log:
            counts[rec["verdict"]] = counts.get(rec["verdict"], 0) + 1
        return {
            "total_checked": len(self.influence_log),
            "verdicts": counts,
            "last_verdict": self.influence_log[-1] if self.influence_log else None,
        }
