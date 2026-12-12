"""
True Uncertainty Quantification & Calibration Model for NoeticMind.

Separates:
  1. Epistemic Uncertainty (reducible ignorance: missing graph/memory/experience support)
  2. Aleatoric Uncertainty (irreducible ambiguity, conflicting evidence, or stochasticity)

Computes calibrated confidence, abstention/clarification policy
(ANSWER | ANSWER_WITH_CAVEATS | CLARIFY | ABSTAIN_OR_SEARCH), and tracks
empirical Brier score & Expected Calibration Error (ECE) over observed outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class UncertaintyEstimate:
    epistemic_uncertainty: float   # [0.0, 1.0] - lack of knowledge / evidence
    aleatoric_uncertainty: float   # [0.0, 1.0] - ambiguity / conflict / randomness
    total_uncertainty: float       # [0.0, 1.0]
    calibrated_confidence: float   # [0.0, 1.0]
    band: str                      # HIGH | MODERATE | LOW | INSUFFICIENT_EVIDENCE
    decision: str                  # ANSWER | ANSWER_WITH_CAVEATS | CLARIFY | ABSTAIN_OR_SEARCH
    reasons: List[str] = field(default_factory=list)
    empirical_prior: Optional[float] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epistemic": round(self.epistemic_uncertainty, 3),
            "aleatoric": round(self.aleatoric_uncertainty, 3),
            "total": round(self.total_uncertainty, 3),
            "confidence": round(self.calibrated_confidence, 3),
            "band": self.band,
            "decision": self.decision,
            "reasons": list(self.reasons),
            "empirical_prior": self.empirical_prior,
        }


class TrueUncertaintyModel:
    """Epistemic + Aleatoric uncertainty estimator with online calibration tracking."""

    _AMBIGUOUS_TOKENS = {"it", "this", "that", "they", "them", "python", "apple", "jaguar", "mercury", "java", "bear"}
    _STOCHASTIC_CUES = re.compile(r"\b(?:chance|probability|random|uncertain|predict|forecast|might|could|maybe|50%|odds)\b", re.IGNORECASE)

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._experience_store: Any = None
        self._world_state: Any = None
        self._workspace: Any = None
        self._calibration_samples: List[Tuple[float, float]] = []  # (predicted_conf, actual_outcome_0_or_1)
        self.last_estimate: Optional[UncertaintyEstimate] = None
        self.assessments_run: int = 0

    def quantify(
        self,
        query: str,
        candidate_answer: str = "",
        domain: str = "general",
        strategy: str = "general",
        evidence_count: int = 0,
        contradiction_count: int = 0,
        self_contained_reasoning: bool = False,
        emit_event: bool = True,
    ) -> UncertaintyEstimate:
        q = (query or "").strip()
        q_low = q.lower()
        a_low = (candidate_answer or "").lower()
        reasons: List[str] = []

        # 1. Empirical prior from LargeScaleExperienceMemory if connected
        exp_store = self._experience_store or getattr(self.mind, "experience_store", None)
        emp_prior: Optional[float] = None
        exp_samples = 0
        if exp_store is not None and hasattr(exp_store, "strategy_success_rate"):
            emp_prior, exp_samples = exp_store.strategy_success_rate(domain, strategy)

        # 2. Epistemic uncertainty (missing knowledge / evidence)
        if self_contained_reasoning:
            epistemic = 0.12
            reasons.append("self_contained_structural_or_formal_reasoning")
        else:
            if evidence_count >= 3:
                epistemic = 0.15
            elif evidence_count >= 1:
                epistemic = 0.35
            else:
                epistemic = 0.72
                reasons.append("zero_direct_memory_or_graph_evidence")

        # Explicit gap/refusal markers in candidate answer indicate high epistemic uncertainty
        if any(p in a_low for p in ("don't have a stored", "missing context", "insufficient", "not recognized")):
            epistemic = max(epistemic, 0.85)
            reasons.append("explicit_knowledge_gap_detected")

        # Blend empirical prior from experience store when samples exist
        if emp_prior is not None and exp_samples >= 3:
            epistemic = max(0.05, min(0.95, 0.7 * epistemic + 0.3 * (1.0 - emp_prior)))
            reasons.append(f"experience_prior={emp_prior:.2f} (n={exp_samples})")

        # 3. Aleatoric uncertainty (ambiguity, stochasticity, or conflicting evidence)
        aleatoric = 0.08
        tokens = re.findall(r"[a-z0-9]+", q_low)
        if len(tokens) <= 3 and any(t in self._AMBIGUOUS_TOKENS for t in tokens):
            aleatoric = max(aleatoric, 0.65)
            reasons.append("underspecified_or_ambiguous_reference")
        if self._STOCHASTIC_CUES.search(q_low):
            aleatoric = max(aleatoric, 0.45)
            reasons.append("inherently_stochastic_or_probabilistic_query")
        if contradiction_count > 0:
            aleatoric = min(0.95, aleatoric + 0.25 * contradiction_count)
            reasons.append(f"conflicting_evidence_count={contradiction_count}")

        # Check WorldState for active contradictions/challenged beliefs on query keywords
        ws_model = self._world_state or getattr(self.mind, "world_state", None)
        if ws_model is not None and getattr(ws_model, "beliefs", None):
            q_terms = [t for t in tokens if len(t) >= 4][:5]
            for b in list(ws_model.beliefs.values())[-50:]:
                stmt = (b.get("claim") or "").lower()
                if q_terms and any(t in stmt for t in q_terms) and b.get("contradicting_evidence"):
                    aleatoric = min(0.95, aleatoric + 0.20)
                    reasons.append("challenged_belief_in_world_state")
                    break

        # 4. Combine & calibrate
        total_unc = min(1.0, round(1.0 - (1.0 - epistemic) * (1.0 - aleatoric), 4))
        raw_conf = max(0.05, min(0.98, 1.0 - total_unc))

        # Apply empirical calibration bias shift if we have >= 5 outcome samples
        if len(self._calibration_samples) >= 5:
            mean_pred = sum(p for p, _ in self._calibration_samples) / len(self._calibration_samples)
            mean_acc = sum(y for _, y in self._calibration_samples) / len(self._calibration_samples)
            cal_shift = max(-0.15, min(0.15, mean_acc - mean_pred))
            calibrated_conf = max(0.05, min(0.98, raw_conf + cal_shift))
        else:
            calibrated_conf = raw_conf

        if calibrated_conf >= 0.72 and epistemic < 0.45:
            band, decision = "HIGH", "ANSWER"
        elif calibrated_conf >= 0.48 and epistemic < 0.65:
            band, decision = "MODERATE", "ANSWER_WITH_CAVEATS"
        elif aleatoric > epistemic and aleatoric >= 0.55:
            band, decision = "LOW", "CLARIFY"
        else:
            band, decision = "INSUFFICIENT_EVIDENCE", "ABSTAIN_OR_SEARCH"

        est = UncertaintyEstimate(
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            total_uncertainty=total_unc,
            calibrated_confidence=calibrated_conf,
            band=band,
            decision=decision,
            reasons=reasons,
            empirical_prior=emp_prior,
        )
        self.last_estimate = est
        self.assessments_run += 1

        if emit_event:
            ws = self._workspace or getattr(self.mind, "workspace", None)
            if ws is not None:
                from ..workspace import CognitiveEventType
                evt = getattr(CognitiveEventType, "UNCERTAINTY_QUANTIFIED", None)
                if evt is not None:
                    ws.bus.emit(
                        evt,
                        source="uncertainty_model",
                        payload=est.to_dict(),
                    )
        return est

    def observe_outcome(self, predicted_confidence: float, actual_correct: bool) -> None:
        self._calibration_samples.append((max(0.0, min(1.0, float(predicted_confidence))), 1.0 if actual_correct else 0.0))
        self._calibration_samples = self._calibration_samples[-500:]

    def calibration_metrics(self) -> Dict[str, Any]:
        if not self._calibration_samples:
            return {"samples": 0, "brier_score": None, "ece": None}
        n = len(self._calibration_samples)
        brier = sum((p - y) ** 2 for p, y in self._calibration_samples) / n
        # 5-bin Expected Calibration Error
        ece = 0.0
        for b in range(5):
            lo, hi = b * 0.2, (b + 1) * 0.2
            bucket = [(p, y) for p, y in self._calibration_samples if (lo <= p < hi or (b == 4 and p == 1.0))]
            if bucket:
                avg_p = sum(p for p, _ in bucket) / len(bucket)
                avg_y = sum(y for _, y in bucket) / len(bucket)
                ece += (len(bucket) / n) * abs(avg_p - avg_y)
        return {
            "samples": n,
            "brier_score": round(brier, 4),
            "ece": round(ece, 4),
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "assessments_run": self.assessments_run,
            "calibration": self.calibration_metrics(),
            "last_estimate": self.last_estimate.to_dict() if self.last_estimate else None,
            "connected_to_core": self.mind is not None,
        }
