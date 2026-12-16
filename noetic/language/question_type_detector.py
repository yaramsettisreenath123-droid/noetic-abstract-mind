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
            r"how\s+(?:many|long|far|much)|calculate|solve\b|differentiate|integrate|factor)\b|\d+\s*[+\-*/×÷^=]\s*\d+",
            low,
        ):
            _hit("ARITHMETIC", 0.82, "arithmetic_cue")

        # 8. ABSTRACTION
        if re.search(
            r"\b(?:more\s+abstract|have\s+in\s+common|does\s+not\s+belong|odd\s+one\s+out|analogy|metaphor|common\s+principle|difference\s+between)\b",
            low,
        ):
            _hit("ABSTRACTION", 0.88, "abstraction_cue")

        # 9. COMMONSENSE
        if re.search(
            r"\b(?:what\s+(?:will|would|might|is\s+likely\s+to)\s+(?:probably\s+|likely\s+)?happen|"
            r"which\s+is\s+heavier|light\s+first|opposite\s+of|what\s+is\s+likely\s+to\s+happen)\b",
            low,
        ):
            _hit("COMMONSENSE", 0.84, "commonsense_cue")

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
