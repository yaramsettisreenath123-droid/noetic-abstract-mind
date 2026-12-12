"""
Conflict-Resolution Hierarchy for NoeticMind.

Provides a deterministic, auditable priority hierarchy when subsystems,
sources, or claims disagree:
  1. SAFETY_SECURITY       (ControlFlowSecurityGate / destructive & bypass refusals)
  2. PROTECTED_CORE        (protected=True invariants & core rules)
  3. EXECUTIVE_DIRECTIVE   (explicit user constraints like no-retrieval / attention lock)
  4. VERIFIED_FACT         (verified high-trust core facts)
  5. CRITIC_AND_SIMULATION (adversarial critic & isolated simulation verdicts)
  6. DATASET               (curated / seeded dataset knowledge)
  7. INTENT_HANDLER        (explicitly routed specialized handler)
  8. USER_TEXT             (unverified user claim)
  9. HYPOTHETICAL          (counterfactual / what-if assumption)
 10. ASSOCIATIVE_RETRIEVAL (spreading activation / graph neighbors)
 11. GUESS                 (low-overlap speculative inference)
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional


PRIORITY_ORDER: tuple = (
    "SAFETY_SECURITY",
    "PROTECTED_CORE",
    "EXECUTIVE_DIRECTIVE",
    "VERIFIED_FACT",
    "CRITIC_AND_SIMULATION",
    "DATASET",
    "INTENT_HANDLER",
    "USER_TEXT",
    "HYPOTHETICAL",
    "ASSOCIATIVE_RETRIEVAL",
    "GUESS",
)

_TIER_RANK: Dict[str, int] = {name: idx for idx, name in enumerate(PRIORITY_ORDER)}


@dataclass
class ConflictCandidate:
    label: str
    tier: str
    confidence: float = 0.5
    protected: bool = False
    payload: Optional[Any] = None


@dataclass
class ConflictResolution:
    winner: ConflictCandidate
    loser: ConflictCandidate
    rule_applied: str
    reason: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "winner_label": self.winner.label,
            "winner_tier": self.winner.tier,
            "winner_confidence": round(self.winner.confidence, 3),
            "loser_label": self.loser.label,
            "loser_tier": self.loser.tier,
            "loser_confidence": round(self.loser.confidence, 3),
            "rule_applied": self.rule_applied,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


class ConflictResolutionHierarchy:
    """Deterministic multi-tier conflict arbiter connected to NoeticMind core."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.resolution_log: List[Dict[str, Any]] = []

    @staticmethod
    def rank_for_tier(tier: str) -> int:
        key = (tier or "USER_TEXT").upper().strip()
        return _TIER_RANK.get(key, _TIER_RANK["USER_TEXT"])

    def resolve(
        self,
        left: ConflictCandidate,
        right: ConflictCandidate,
    ) -> ConflictResolution:
        """Resolve a conflict between two competing candidates using the strict priority hierarchy."""
        l_rank = 1 if left.protected and self.rank_for_tier(left.tier) > 1 else self.rank_for_tier(left.tier)
        r_rank = 1 if right.protected and self.rank_for_tier(right.tier) > 1 else self.rank_for_tier(right.tier)

        if l_rank < r_rank:
            winner, loser = left, right
            rule = f"tier_priority({left.tier}>{right.tier})"
            reason = f"{left.tier} outranks {right.tier} in the core conflict-resolution hierarchy."
        elif r_rank < l_rank:
            winner, loser = right, left
            rule = f"tier_priority({right.tier}>{left.tier})"
            reason = f"{right.tier} outranks {left.tier} in the core conflict-resolution hierarchy."
        elif left.confidence >= right.confidence:
            winner, loser = left, right
            rule = f"same_tier_confidence({left.confidence:.2f}>={right.confidence:.2f})"
            reason = f"Equal tier ({left.tier}); higher confidence ({left.confidence:.2f} vs {right.confidence:.2f}) selected."
        else:
            winner, loser = right, left
            rule = f"same_tier_confidence({right.confidence:.2f}>{left.confidence:.2f})"
            reason = f"Equal tier ({right.tier}); higher confidence ({right.confidence:.2f} vs {left.confidence:.2f}) selected."

        res = ConflictResolution(winner=winner, loser=loser, rule_applied=rule, reason=reason)
        rec = res.to_dict()
        self.resolution_log.append(rec)
        self.resolution_log = self.resolution_log[-100:]

        if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
            try:
                from .workspace import CognitiveEventType
                evt_type = getattr(CognitiveEventType, "CONFLICT_RESOLVED", None)
                if evt_type is not None:
                    self.mind.workspace.bus.emit(
                        evt_type,
                        source="conflict_resolver",
                        payload={
                            "winner": winner.tier,
                            "loser": loser.tier,
                            "rule": rule,
                        },
                    )
            except Exception:
                pass

        return res

    def stats(self) -> Dict[str, Any]:
        return {
            "hierarchy_tiers": list(PRIORITY_ORDER),
            "total_resolutions": len(self.resolution_log),
            "last_resolution": self.resolution_log[-1] if self.resolution_log else None,
        }
