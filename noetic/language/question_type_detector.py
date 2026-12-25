"""Question Type Detector for NoeticMind.

Classifies every incoming query into one of 9 canonical reasoning categories
before routing, without adding any separate reasoning module:
  - ARITHMETIC
  - SEQUENCE
  - DEDUCTION
  - BELIEF_REASONING
  - OBJECT_TRACKING
  - COMMONSENSE
  - ABSTRACTION
  - PLANNING
  - EPISTEMIC_UNCERTAINTY
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Tuple


QUESTION_TYPES: Tuple[str, ...] = (
    "ARITHMETIC",
    "SEQUENCE",
    "DEDUCTION",
    "BELIEF_REASONING",
    "OBJECT_TRACKING",
    "COMMONSENSE",
    "ABSTRACTION",
    "PLANNING",
    "EPISTEMIC_UNCERTAINTY",
    "HYPOTHETICAL",
    "FACTUAL",
)

_RECOMMENDED_SUBSYSTEM: Dict[str, str] = {
    "ARITHMETIC": "AdvancedMathEngine",
    "SEQUENCE": "AdvancedMathEngine",
    "DEDUCTION": "RelationalLogicEngine",
    "BELIEF_REASONING": "FalseBeliefSolver",
    "OBJECT_TRACKING": "FalseBeliefSolver",
    "COMMONSENSE": "CommonSenseWorldReasoner",
    "ABSTRACTION": "CommonSenseWorldReasoner",
    "PLANNING": "MultiStepPlanningPipeline",
    "EPISTEMIC_UNCERTAINTY": "RelationalLogicEngine",
    # Hypotheticals and factual lookups are answered by the core reasoning
    # path; mapping them to a specialist would force a one-shot handler that
    # cannot handle the premise/answer relationship.
    "HYPOTHETICAL": "NaturalLanguageCortex",
    "FACTUAL": "NaturalLanguageCortex",
    "GENERAL": "NaturalLanguageCortex",
}

_OPERATOR_FOR_TYPE: Dict[str, str] = {
    "ARITHMETIC": "Math Operator",
    "SEQUENCE": "Math Operator",
    "DEDUCTION": "Logic Operator",
    "EPISTEMIC_UNCERTAINTY": "Logic Operator",
    "BELIEF_REASONING": "Commonsense Operator",
    "OBJECT_TRACKING": "Commonsense Operator",
    "COMMONSENSE": "Commonsense Operator",
    "ABSTRACTION": "Commonsense Operator",
    "PLANNING": "Planning Operator",
    "HYPOTHETICAL": "Simulation Operator",
    "FACTUAL": "Commonsense Operator",
    "GENERAL": "Commonsense Operator",
}


@dataclass
class QuestionTypeResult:
    question_type: str
    confidence: float
    recommended_subsystem: str
    operator: str = "Commonsense Operator"
    signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "question_type": self.question_type,
            "confidence": round(self.confidence, 3),
            "recommended_subsystem": self.recommended_subsystem,
            "operator": self.operator,
            "signals": list(self.signals),
        }


class QuestionTypeDetector:
    """Deterministic structural classifier for the 9 core question types."""

    def detect(self, text: str) -> QuestionTypeResult:
        raw = (text or "").strip()
        low = raw.lower()
        scores: Dict[str, float] = {qt: 0.0 for qt in QUESTION_TYPES}
        signals: Dict[str, List[str]] = {qt: [] for qt in QUESTION_TYPES}

        def _hit(qt: str, weight: float, sig: str) -> None:
            scores[qt] += weight
            signals[qt].append(sig)

        # 1. SEQUENCE
        if re.search(r"\b(?:complete\s+the\s+sequence|continue\s+the\s+sequence|what\s+comes\s+next|next\s+(?:number|letter|term))\b", low):
            _hit("SEQUENCE", 0.90, "sequence_cue")
        if re.search(r"(?:(?:\b\d+(?:\.\d+)?\b|\b[a-z]\b)\s*,\s*){2,}(?:\b\d+(?:\.\d+)?\b|\b[a-z]\b|\?)", low):
            _hit("SEQUENCE", 0.45, "comma_series")

        # 2. EPISTEMIC_UNCERTAINTY
        if re.search(r"\b(?:with\s+certainty|remains?\s+uncertain|cannot\s+see\s+inside|know\s+for\s+sure)\b", low):
            _hit("EPISTEMIC_UNCERTAINTY", 0.90, "epistemic_cue")
        if re.search(r"\beither\b.+\bor\b", low) and ("uncertain" in low or "certainty" in low):
            _hit("EPISTEMIC_UNCERTAINTY", 0.45, "disjunctive_uncertainty")

        # 3. BELIEF_REASONING
        if re.search(
            r"\b(?:where\s+(?:will|would|does)\s+\S+\s+(?:look|search|think|believe)|"
            r"does\s+\S+\s+know|while\s+\S+\s+(?:is\s+away|sleeps|isn't\s+watching)|"
            r"without\s+(?:telling|knowing|seeing|observing)|secretly|believes?\s+(?:his|her|their|the))\b",
            low,
        ):
            _hit("BELIEF_REASONING", 0.92, "theory_of_mind_cue")

        # 4. OBJECT_TRACKING
        if re.search(r"\b(?:puts?|placed?|moves?|moved|took|dropped|left)\b", low) and re.search(r"\b(?:where\s+(?:is|are))\b", low):
            _hit("OBJECT_TRACKING", 0.85, "move_and_where_query")

        # 5. DEDUCTION
        if re.search(r"^(?:prove|check\s+entailment|smt\s+prove)\s*:", low):
            _hit("DEDUCTION", 0.95, "formal_proof_prefix")
        if re.search(r"\b(?:all|every|each|any|no|some)\s+[a-z]+\b", low) and re.search(
            r"\b(?:therefore|can\s+we\s+conclude|is\s+this\s+(?:reasoning|argument)\s+valid|conclude\s+about|is\s+\S+\s+a\s+|are\s+\S+)\b",
            low,
        ):
            _hit("DEDUCTION", 0.88, "syllogism_cue")
        if re.search(r"\b(?:taller|shorter|older|younger|faster|slower|farther|more|less)\s+than\b|\b(?:north|south|east|west)\s+of\b", low):
            _hit("DEDUCTION", 0.85, "transitive_ordering")

        # 6. PLANNING
        if re.search(r"\b(?:design\s+a\s+plan|create\s+a\s+plan|make\s+a\s+plan|step-by-step\s+plan|plan\s+for)\b", low):
            _hit("PLANNING", 0.90, "planning_cue")

        # 7. ARITHMETIC
        if re.search(
            r"\b(?:which\s+(?:is|number\s+is)\s+(?:larger|bigger|greater|smaller|less)|"
            r"how\s+(?:many|long|far|much)|calculate|differentiate|integrate|factor)\b|\d+\s*[+\-*/×÷^=]\s*\d+",
            low,
        ):
            _hit("ARITHMETIC", 0.82, "arithmetic_cue")
        # A bare verb like "solve" is not a math question ("which strategy should
        # solve both?"); require an actual quantity or computation cue.
        if re.search(r"\d", low) and re.search(
            r"\b(?:average|total|altogether|remaining|left|probability|chance|"
            r"percent(?:age)?|per\s+hour|speed|rate|sum|difference|product|quotient)\b",
            low,
        ):
            _hit("ARITHMETIC", 0.80, "numeric_quantity_cue")
        if re.search(r"\b(?:probability|chance|odds)\b", low) and re.search(
            r"\b(?:drawn|drew|pick|picked|random|balls?|cards?|coins?|dice|without\s+replacement)\b",
            low,
        ):
            _hit("ARITHMETIC", 0.86, "probability_cue")

        # 7b. HYPOTHETICAL - counterfactual / imagined-world setups.  Detected
        # from the setup framing, not from a stray keyword like "if".
        if re.match(
            r"^\s*(?:suppose|imagine|assume|hypothetically|what\s+if|let'?s\s+say|"
            r"in\s+a\s+world\s+where|consider\s+a\s+world\s+where)\b",
            low,
        ):
            _hit("HYPOTHETICAL", 0.93, "hypothetical_setup")
        if re.search(r"\bif\b[^.?!]{0,80}\b(?:would|could|might)\b", low) and re.search(
            r"\b(?:what|how|why)\b", low
        ):
            _hit("HYPOTHETICAL", 0.78, "counterfactual_question")

        # 7c. DEDUCTION - conditional premises, consistency puzzles, and
        # inductive-justification questions that no keyword list covered.
        if re.search(r"\bif\b.{0,120}\b(?:requires?|implies?|then)\b", low) and re.search(
            r"\b(?:does|do|is|are|can|should|what)\b[^?]*\?", low
        ):
            _hit("DEDUCTION", 0.80, "conditional_premise")
        if re.search(r"\b(?:conflicting|consistent|inconsistent|lying|liar|truth[- ]teller)\b", low):
            _hit("DEDUCTION", 0.86, "consistency_puzzle")
        if re.search(r"\b(?:logically\s+justified|valid\s+argument|follows\s+logically|is\s+entailed)\b", low):
            _hit("DEDUCTION", 0.86, "justification_question")

        # 7d. BELIEF_REASONING - a premise about what someone believes, followed
        # by a question about what they will expect or do.
        if re.search(r"\bbelieves?\b", low) and re.search(
            r"\bwhat\s+(?:will|would|might|could|should)\b", low
        ):
            _hit("BELIEF_REASONING", 0.80, "belief_expectation")

        # 7e. BELIEF/UNDERSTANDING REVISION - a premise about what something
        # learned or remembers followed by how its understanding/belief should
        # change, or an explicit conflict between trusted sources.
        if re.search(r"\b(?:learns?|discovers?|finds?\s+out|observes?|notices?)\b", low) and re.search(
            r"\b(?:understanding|beliefs?|concept|model|assumption|expectation)s?\b", low
        ) and re.search(r"\b(?:change|revise|update|adjust|should|how)\b", low):
            _hit("BELIEF_REASONING", 0.84, "belief_revision")
        if re.search(r"\bremembers?\b", low) and re.search(
            r"\b(?:differently|different|actually\s+happened|verified\s+facts?|preserve\s+both)\b", low
        ):
            _hit("BELIEF_REASONING", 0.84, "memory_vs_fact")
        if re.search(r"\b(?:trusted\s+)?sources?\b.{0,30}\bcontradict\b|\bsources?\s+contradict\s+each\s+other\b", low):
            _hit("BELIEF_REASONING", 0.85, "source_conflict")

        # 7f. EPISTEMIC UNCERTAINTY - bounded estimates compared against a
        # limit, causal claims that must not be assumed, open investigation,
        # and sufficiency-of-evidence questions.
        if re.search(r"\bbetween\s+\d+(?:\.\d+)?\s+and\s+\d+(?:\.\d+)?\b", low) and re.search(
            r"\b(?:should|decide|decides|safe|safety|guarantee|guarantees|supports?|limit|capacity|risk|uncertain)\b", low
        ):
            _hit("EPISTEMIC_UNCERTAINTY", 0.82, "bounded_estimate_vs_limit")
        if re.search(r"\bwithout\s+(?:immediately\s+)?assuming\b", low) and re.search(
            r"\b(?:cause|causes|caused|causation|explanation|explanations|explain|how)\b", low
        ):
            _hit("EPISTEMIC_UNCERTAINTY", 0.80, "causal_claim_not_assumed")
        if re.search(r"\binvestigate\b", low) and re.search(r"\b(?:behavior|behaviour|cause|without)\b", low):
            _hit("EPISTEMIC_UNCERTAINTY", 0.78, "investigation_under_uncertainty")
        if re.search(r"\b(?:is\s+that\s+sufficient|sufficient\s+to\s+establish|enough\s+to\s+(?:prove|establish))\b", low):
            _hit("EPISTEMIC_UNCERTAINTY", 0.82, "sufficiency_of_evidence")

        # 8. ABSTRACTION
        if re.search(
            r"\b(?:more\s+abstract|have\s+in\s+common|does\s+not\s+belong|odd\s+one\s+out|analogy|metaphor|common\s+principle|difference\s+between)\b",
            low,
        ):
            _hit("ABSTRACTION", 0.88, "abstraction_cue")
        if re.search(r"\bhow\s+is\s+.+?\s+like\s+.+?\??$", low) or re.search(
            r"\bhow\s+are\s+.+?\s+and\s+.+?\s+similar\b", low
        ):
            _hit("ABSTRACTION", 0.86, "similarity_analogy")
        if re.search(r"\b(?:identical|same)\s+logical\s+(?:structure|form)s?\b", low) and re.search(
            r"\b(?:same|both|solve|apply|transfer)\b", low
        ):
            _hit("ABSTRACTION", 0.84, "structural_isomorphism")
        if re.search(r"\b(?:memorized\s+patterns?|memorised\s+patterns?|reasoning)\b", low) and re.search(
            r"\b(?:evidence\s+of\s+understanding|demonstrates?\s+(?:stronger\s+)?understanding|understand(?:ing)?)\b", low
        ):
            _hit("ABSTRACTION", 0.80, "understanding_vs_memorization")

        # 9. COMMONSENSE
        if re.search(
            r"\b(?:what\s+(?:will|would|might|is\s+likely\s+to)\s+(?:probably\s+|likely\s+)?happen|"
            r"which\s+is\s+heavier|light\s+first|opposite\s+of|what\s+is\s+likely\s+to\s+happen)\b",
            low,
        ):
            _hit("COMMONSENSE", 0.84, "commonsense_cue")
        if re.match(
            r"^\s*why\s+do\s+[a-z0-9 _-]{2,45}\s+(?:crash|collapse|fail|fall|rise|break|melt|freeze|burn|explode|decay|spread|erupt|burst|sink|float)\b",
            low,
        ):
            _hit("COMMONSENSE", 0.78, "causal_phenomenon")

        # 10. FACTUAL - a plain information question (what/who/where/when/which/
        # why/how) that no reasoning class above claimed.  Deliberately below
        # every reasoning cue so it never overrides one.
        if max(scores.values()) < 0.35 and re.match(
            r"^\s*(?:what|who|where|when|which|why|how|is|are|does|do|did|can)\b",
            low,
        ):
            _hit("FACTUAL", 0.56, "wh_question")

        best_qt = max(QUESTION_TYPES, key=lambda qt: scores[qt])
        best_score = scores[best_qt]
        if best_score < 0.35:
            return QuestionTypeResult(
                question_type="GENERAL",
                confidence=0.50,
                recommended_subsystem="NaturalLanguageCortex",
                operator=_OPERATOR_FOR_TYPE["GENERAL"],
                signals=[],
            )
        return QuestionTypeResult(
            question_type=best_qt,
            confidence=min(0.99, best_score),
            recommended_subsystem=_RECOMMENDED_SUBSYSTEM[best_qt],
            operator=_OPERATOR_FOR_TYPE[best_qt],
            signals=signals[best_qt],
        )
