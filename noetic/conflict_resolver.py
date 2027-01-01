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

    _SOURCE_TIERS: Dict[str, str] = {
        "security_gate": "SAFETY_SECURITY",
        "ControlFlowSecurityGate": "SAFETY_SECURITY",
        "formal_verifier_block": "SAFETY_SECURITY",
        "neuro_symbolic_core": "PROTECTED_CORE",
        "NeuroSymbolicHybridCore": "PROTECTED_CORE",
        "formal_verifier_gate": "PROTECTED_CORE",
        "core_reverse_engineering": "PROTECTED_CORE",
        "context_reset": "PROTECTED_CORE",
        "memory_reset": "PROTECTED_CORE",
        "self_awareness": "PROTECTED_CORE",
        "structured_user_facts": "PROTECTED_CORE",
        "single_line_batch": "EXECUTIVE_DIRECTIVE",
        "single_line_merged": "EXECUTIVE_DIRECTIVE",
        "SingleLineBatch": "EXECUTIVE_DIRECTIVE",
        "multiline_sequential": "EXECUTIVE_DIRECTIVE",
        "MultiLineLine": "EXECUTIVE_DIRECTIVE",
        "prompt_decomposition": "EXECUTIVE_DIRECTIVE",
        "PromptDecomposer": "EXECUTIVE_DIRECTIVE",
        "style_adaptation": "EXECUTIVE_DIRECTIVE",
        "status_update_acknowledgment": "EXECUTIVE_DIRECTIVE",
        "core_permissions": "EXECUTIVE_DIRECTIVE",
        "decision_layer_clarify": "EXECUTIVE_DIRECTIVE",
        "core_pronoun_clarification": "EXECUTIVE_DIRECTIVE",
        "advanced_math_engine": "VERIFIED_FACT",
        "AdvancedMathEngine": "VERIFIED_FACT",
        "math_sim": "VERIFIED_FACT",
        "executable_math_sim": "VERIFIED_FACT",
        "calculator": "VERIFIED_FACT",
        "OfflineCalculator": "VERIFIED_FACT",
        "relational_logic": "VERIFIED_FACT",
        "RelationalLogicEngine": "VERIFIED_FACT",
        "ProbabilisticFOLEngine": "VERIFIED_FACT",
        "SymbolicRuleChainer": "VERIFIED_FACT",
        "reverse_thinking_engine": "VERIFIED_FACT",
        "common_sense_word_problem": "VERIFIED_FACT",
        "commonsense_world_reasoner": "VERIFIED_FACT",
        "CommonSenseWorldReasoner": "VERIFIED_FACT",
        "SituationReasoner": "VERIFIED_FACT",
        "false_belief_story": "VERIFIED_FACT",
        "FalseBeliefSolver": "VERIFIED_FACT",
        "agent_belief_tracking": "VERIFIED_FACT",
        "ownership_transfer": "VERIFIED_FACT",
        "nested_theory_of_mind": "VERIFIED_FACT",
        "narrative_location_reasoning": "VERIFIED_FACT",
        "spatial_state_reasoning": "VERIFIED_FACT",
        "core_belief_query": "VERIFIED_FACT",
        "core_belief_record": "VERIFIED_FACT",
        "core_belief_revision": "VERIFIED_FACT",
        "world_state": "VERIFIED_FACT",
        "world_state_belief_update": "VERIFIED_FACT",
        "world_state_claim_retrieval": "VERIFIED_FACT",
        "working_context_evidence": "VERIFIED_FACT",
        "user_fact_memory": "VERIFIED_FACT",
        "user_fact_recall": "VERIFIED_FACT",
        "profile_location": "VERIFIED_FACT",
        "grounded_local_knowledge": "VERIFIED_FACT",
        "unified_retriever": "VERIFIED_FACT",
        "multi_step_planning": "VERIFIED_FACT",
        "MultiStepPlanningPipeline": "VERIFIED_FACT",
        "object_world_simulation": "VERIFIED_FACT",
        "object_world_plan_followup": "VERIFIED_FACT",
        "CausalReasoningEngine": "VERIFIED_FACT",
        "CausalReasoning": "VERIFIED_FACT",
        "causal_epistemic_diagnostics": "VERIFIED_FACT",
        "reasoning_explanation": "EXECUTIVE_DIRECTIVE",
        "ConstraintDesignEngine": "VERIFIED_FACT",
        "ConstraintDesign": "VERIFIED_FACT",
        "ast_code_understanding": "VERIFIED_FACT",
        "ast_code_debugger": "VERIFIED_FACT",
        "ast_code_fixer": "VERIFIED_FACT",
        "ast_code_explainer": "VERIFIED_FACT",
        "ast_code_reviewer": "VERIFIED_FACT",
        "code_generator": "VERIFIED_FACT",
        "action_dispatcher": "VERIFIED_FACT",
        "autonomous_swe_loop": "VERIFIED_FACT",
        "nars_evidence_reasoner": "VERIFIED_FACT",
        "opinion_engine_abstain": "VERIFIED_FACT",
        "offline_code_sandbox": "SAFETY_SECURITY",
        "local_clock": "VERIFIED_FACT",
        "offline_search_notice": "VERIFIED_FACT",
        "internet_search": "INTENT_HANDLER",
        "wordnet_definition": "VERIFIED_FACT",
        "concept_definition": "VERIFIED_FACT",
        "core_unknown_entity": "VERIFIED_FACT",
        "core_unknown_entity_followup": "VERIFIED_FACT",
        "mechanism_synthesis": "VERIFIED_FACT",
        "state_transition_engine": "VERIFIED_FACT",
        "StateTransitionEngine": "VERIFIED_FACT",
        "ProblemReverseEngineer": "VERIFIED_FACT",
        "problem_reverse_engineer": "VERIFIED_FACT",
        "insufficient_reasoning_evidence": "VERIFIED_FACT",
        "insufficient_knowledge": "GUESS",
        "hypothetical_simulation": "CRITIC_AND_SIMULATION",
        "hypothetical_causal_simulation": "CRITIC_AND_SIMULATION",
        "all_subject_simulation": "CRITIC_AND_SIMULATION",
        "autonomous_decision": "CRITIC_AND_SIMULATION",
        "dream_consolidation": "CRITIC_AND_SIMULATION",
        "MetaReasonerRetry": "CRITIC_AND_SIMULATION",
        "cognitive_critic": "CRITIC_AND_SIMULATION",
        "ExecutiveController": "CRITIC_AND_SIMULATION",
        "concept_knowledge_combiner": "INTENT_HANDLER",
        "ConceptKnowledgeCombiner": "INTENT_HANDLER",
        "subjective_opinion_handler": "INTENT_HANDLER",
        "analogy_engine": "INTENT_HANDLER",
        "abstract_reasoner": "INTENT_HANDLER",
        "AbstractReasoner": "INTENT_HANDLER",
        "AbstractReasoning": "INTENT_HANDLER",
        "TribridReasoningCore": "INTENT_HANDLER",
        "Tribrid": "INTENT_HANDLER",
        "system_clock": "INTENT_HANDLER",
        "design_session": "INTENT_HANDLER",
        "ThoughtToAnswerPipeline": "ASSOCIATIVE_RETRIEVAL",
        "CoreRelevanceGuard": "GUESS",
    }

    @classmethod
    def tier_for_source(cls, source: str) -> str:
        s = (source or "").strip()
        if s in cls._SOURCE_TIERS:
            return cls._SOURCE_TIERS[s]
        if s.startswith("tool_"):
            return "INTENT_HANDLER"
        return "USER_TEXT"

    def can_override(self, current_source: str, challenger_source: str) -> bool:
        """Return True only if challenger_source strictly outranks current_source in PRIORITY_ORDER."""
        cur_tier = self.tier_for_source(current_source)
        chal_tier = self.tier_for_source(challenger_source)
        cur_rank = self.rank_for_tier(cur_tier)
        chal_rank = self.rank_for_tier(chal_tier)
        if chal_rank < cur_rank:
            return True
        self.resolve(
            ConflictCandidate(label=current_source or "primary", tier=cur_tier, confidence=0.90),
            ConflictCandidate(label=challenger_source or "challenger", tier=chal_tier, confidence=0.50),
        )
        return False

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
