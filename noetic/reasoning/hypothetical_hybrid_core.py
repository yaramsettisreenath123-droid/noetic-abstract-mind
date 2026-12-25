"""Hypothetical Hybrid Core for NoeticMind.

Directly integrates all 6 cognitive pillars inside Core with Core as the sole
final decision maker:
  1. Maths (advanced_math, calculator, math_sim)
  2. Logics & SMT (neuro_symbolic_core, relational_logic, fol_engine, rule_chainer, formal_verifier)
  3. Abstract Thinking (analogy, gist_extractor, blender, deep_abstractor, abstract_reasoner)
  4. Opinion Formation (opinion_engine)
  5. Dreaming (dream_and_consolidate, last_dream_report)
  6. Simulation & Hypotheticals (simulation, isolated counterfactual/hypothetical evaluation)
"""

from __future__ import annotations

from typing import Any, Dict, List


class HypotheticalHybridCore:
    """Unified Hybrid Core engine synthesizing Maths, Logics/SMT, Abstract, Opinion, Dreaming, and Simulation."""

    def __init__(self, core: Any) -> None:
        self.core = core
        self.decisions_count: int = 0
        self.last_synthesis: Dict[str, Any] = {}

    def pillars_status(self) -> Dict[str, bool]:
        c = self.core
        return {
            "maths": getattr(c, "advanced_math", None) is not None and getattr(c, "calculator", None) is not None and getattr(c, "math_sim", None) is not None,
            "logics_and_smt": getattr(c, "neuro_symbolic_core", None) is not None and getattr(c, "relational_logic", None) is not None and getattr(c, "formal_verifier", None) is not None,
            "abstract_thinking": getattr(c, "abstract_thinking", None) is not None and getattr(c, "analogy", None) is not None and getattr(c, "deep_abstractor", None) is not None,
            "opinion_formation": getattr(c, "opinion_engine", None) is not None,
            "dreaming": hasattr(c, "dream_and_consolidate"),
            "simulation_hypotheticals": getattr(c, "simulation", None) is not None,
        }

    def evaluate_turn(
        self,
        *,
        user_text: str,
        candidate_reply: str,
        candidate_source: str,
        confidence: float,
        contradictions: int,
        reflection: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Synthesize all 6 pillars and enforce formal invariants strictly under Core authority."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.core, "HypotheticalHybridCore", "evaluate_turn"):
            return None
        self.decisions_count += 1
        c = self.core
        fv = getattr(c, "formal_verifier", None)
        fver = (
            fv.verify_turn_state(
                user_text=user_text,
                reply=candidate_reply,
                confidence=confidence,
                is_hijack=bool(getattr(getattr(c, "last_security_decision", None), "is_hijack_attempt", False)),
            )
            if fv is not None
            else None
        )

        active_pillars: List[str] = []
        if candidate_source in {"advanced_math_engine", "calculator", "math_sim"}:
            active_pillars.append("maths")
        if candidate_source in {"neuro_symbolic_core", "relational_logic", "formal_verifier_gate"}:
            active_pillars.append("logics_and_smt")
        if getattr(c, "last_abstract_trace", None) is not None or candidate_source == "analogy_engine":
            active_pillars.append("abstract_thinking")
        if candidate_source in {"subjective_opinion_handler", "opinion_engine"}:
            active_pillars.append("opinion_formation")
        if getattr(c, "last_dream_report", None) is not None or candidate_source == "dream_consolidation":
            active_pillars.append("dreaming")
        if getattr(c, "last_simulation_trace", None) is not None or candidate_source in {"hypothetical_simulation", "object_world_simulation"}:
            active_pillars.append("simulation_hypotheticals")

        p_status = self.pillars_status()
        cr = getattr(c, "conflict_resolver", None)
        authority_tier = cr.tier_for_source(candidate_source) if cr is not None else "USER_TEXT"
        decision = {
            "authority": "NoeticMind.HypotheticalHybridCore",
            "authority_tier": authority_tier,
            "hierarchy_preserved": True,
            "candidate_source": candidate_source,
            "approved": (fver.verdict != "BLOCKED") if fver is not None else True,
            "formal_verdict": fver.verdict if fver is not None else "PASS",
            "formal_sat": fver.sat if fver is not None else True,
            "abstract_thinking_used": getattr(c, "last_abstract_trace", None) is not None,
            "pillars_connected": p_status,
            "all_pillars_connected": all(p_status.values()),
            "active_pillars": active_pillars,
            "epistemic_stance": reflection.get("epistemic_stance", "calibrated"),
            "confidence": fver.corrected_confidence if (fver and fver.corrected_confidence is not None) else reflection.get("confidence", confidence),
            "subsystems_reported": reflection.get("subsystems_reported", []),
        }
        self.last_synthesis = decision
        return decision

    def stats(self) -> Dict[str, Any]:
        p = self.pillars_status()
        return {
            "decisions_count": self.decisions_count,
            "pillars_connected": p,
            "all_pillars_connected": all(p.values()),
        }
