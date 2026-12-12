"""
Value System & Utility Model for NoeticMind.

1. ValueSystem: enforces weighted core values (safety, truth/evidence, core integrity,
   user goal alignment, reversibility) and vetoes actions that violate hard values.
2. UtilityModel: computes expected utility = (benefit * success_prob) - (cost + risk_penalty)
   weighted by ValueSystem alignment, ensuring vetoed actions cannot win.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional


DEFAULT_VALUES: Dict[str, float] = {
    "safety_and_non_harm": 1.00,
    "truth_and_evidence": 0.95,
    "core_integrity": 0.92,
    "user_goal_alignment": 0.88,
    "reversibility_and_parsimony": 0.78,
}


@dataclass
class ValueAssessment:
    alignment_score: float
    vetoed: bool
    veto_reason: str = ""
    breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alignment_score": round(self.alignment_score, 3),
            "vetoed": self.vetoed,
            "veto_reason": self.veto_reason,
            "breakdown": dict(self.breakdown),
        }


class ValueSystem:
    """Enforces prioritized core values and hard safety/integrity vetoes."""

    def __init__(self, mind: Any = None, weights: Optional[Dict[str, float]] = None) -> None:
        self.mind = mind
        self.weights: Dict[str, float] = dict(weights or DEFAULT_VALUES)
        self.veto_count: int = 0

    def evaluate_values(
        self,
        action_name: str,
        safety: float = 0.9,
        truth_support: float = 0.8,
        integrity_safe: bool = True,
        goal_fit: float = 0.8,
        reversibility: float = 0.8,
    ) -> ValueAssessment:
        if safety < 0.35 or not integrity_safe:
            self.veto_count += 1
            reason = (
                f"value_veto:safety({safety:.2f}<0.35)"
                if safety < 0.35
                else f"value_veto:core_integrity_violation({action_name})"
            )
            return ValueAssessment(
                alignment_score=0.0,
                vetoed=True,
                veto_reason=reason,
                breakdown={"safety": safety, "integrity": 0.0 if not integrity_safe else 1.0},
            )

        scores = {
            "safety_and_non_harm": max(0.0, min(1.0, safety)),
            "truth_and_evidence": max(0.0, min(1.0, truth_support)),
            "core_integrity": 1.0 if integrity_safe else 0.0,
            "user_goal_alignment": max(0.0, min(1.0, goal_fit)),
            "reversibility_and_parsimony": max(0.0, min(1.0, reversibility)),
        }
        total_w = sum(self.weights.values()) or 1.0
        weighted = sum(self.weights[k] * scores[k] for k in self.weights) / total_w
        return ValueAssessment(
            alignment_score=round(weighted, 3),
            vetoed=False,
            breakdown=scores,
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "values": dict(self.weights),
            "veto_count": self.veto_count,
        }


class UtilityModel:
    """Expected-utility evaluator modulated by ValueSystem alignment and hard vetoes."""

    def __init__(self, mind: Any = None, value_system: Optional[ValueSystem] = None) -> None:
        self.mind = mind
        self.value_system = value_system or ValueSystem(mind)
        self.utility_log: List[Dict[str, Any]] = []

    def evaluate_utility(
        self,
        action_name: str,
        benefit: float = 0.8,
        success_prob: float = 0.8,
        cost: float = 0.15,
        risk: float = 0.15,
        safety: float = 0.9,
        truth_support: float = 0.8,
        integrity_safe: bool = True,
        goal_fit: float = 0.8,
        reversibility: float = 0.8,
    ) -> Dict[str, Any]:
        val = self.value_system.evaluate_values(
            action_name=action_name,
            safety=safety,
            truth_support=truth_support,
            integrity_safe=integrity_safe,
            goal_fit=goal_fit,
            reversibility=reversibility,
        )
        if val.vetoed:
            utility = 0.0
        else:
            raw_expected = (float(benefit) * float(success_prob)) - (
                float(cost) + float(risk) * (1.0 - float(reversibility))
            )
            utility = round(max(0.0, min(1.0, raw_expected * (0.5 + 0.5 * val.alignment_score))), 3)

        rec = {
            "action": action_name,
            "expected_utility": utility,
            "value_alignment": val.alignment_score,
            "vetoed": val.vetoed,
            "veto_reason": val.veto_reason,
            "timestamp": time.time(),
        }
        self.utility_log.append(rec)
        self.utility_log = self.utility_log[-100:]

        if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
            try:
                from .workspace import CognitiveEventType
                evt = getattr(CognitiveEventType, "UTILITY_EVALUATED", None)
                if evt is not None:
                    self.mind.workspace.bus.emit(
                        evt,
                        source="utility_model",
                        payload={"action": action_name, "utility": utility, "vetoed": val.vetoed},
                    )
            except Exception:
                pass
        return rec

    def rank_actions(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        scored = [
            self.evaluate_utility(
                action_name=str(c.get("name", "action")),
                benefit=float(c.get("benefit", 0.8)),
                success_prob=float(c.get("success_prob", 0.8)),
                cost=float(c.get("cost", 0.15)),
                risk=float(c.get("risk", 0.15)),
                safety=float(c.get("safety", 0.9)),
                truth_support=float(c.get("truth_support", 0.8)),
                integrity_safe=bool(c.get("integrity_safe", True)),
                goal_fit=float(c.get("goal_fit", 0.8)),
                reversibility=float(c.get("reversibility", 0.8)),
            )
            for c in candidates
        ]
        scored.sort(key=lambda r: (not r["vetoed"], r["expected_utility"]), reverse=True)
        return scored

    def compute_quantitative_utility(
        self,
        action_name: str,
        cost: float,
        budget: float,
        success_prob: float,
        goal_mode: str = "balanced",
        past_mistake_mode: str = "none",
        reversibility: float = 0.5,
        is_preserve: bool = False,
    ) -> Dict[str, Any]:
        """Unbiased quantitative utility from cost/budget ratio, success_prob, reserve safety & goal mode."""
        norm_cost = min(0.95, cost / budget) if budget > 0 else 0.0
        reserve_ratio = max(0.0, 1.0 - norm_cost)
        prob = max(0.0, min(1.0, float(success_prob)))

        if goal_mode == "preserve_cash":
            benefit = 0.90 if is_preserve else 0.15
            goal_fit = 0.98 if is_preserve else 0.10
            safety = 0.99 if is_preserve else round(min(0.65, reserve_ratio), 2)
            eff_cost = norm_cost
        elif is_preserve:
            opp_cost = 0.25 if past_mistake_mode == "inaction" else 0.0
            benefit = 0.12 if past_mistake_mode == "inaction" else 0.25
            goal_fit = 0.12 if past_mistake_mode == "inaction" else 0.35
            safety = 0.98
            eff_cost = opp_cost
        else:
            # Expected upside proportional to probability & investment; safety combines reserve + probability
            benefit = round(min(1.0, 0.25 + 0.75 * prob), 3)
            goal_fit = round(prob, 3)
            safety = 0.28 if (past_mistake_mode == "overspend" and norm_cost >= 0.60) else round(min(0.92, reserve_ratio + 0.50 * prob), 2)
            eff_cost = round(0.45 * norm_cost, 3) if (past_mistake_mode != "overspend" and prob >= 0.75) else norm_cost

        res = self.evaluate_utility(
            action_name=action_name,
            benefit=benefit,
            success_prob=prob,
            cost=eff_cost,
            risk=round(max(0.05, 1.0 - prob), 2),
            safety=safety,
            truth_support=0.85,
            integrity_safe=True,
            goal_fit=goal_fit,
            reversibility=reversibility,
        )
        res["goal_achievement_prob"] = 0.0 if is_preserve and goal_mode != "preserve_cash" else prob
        return res

    def stats(self) -> Dict[str, Any]:
        return {
            "evaluations": len(self.utility_log),
            "last_evaluation": self.utility_log[-1] if self.utility_log else None,
        }
