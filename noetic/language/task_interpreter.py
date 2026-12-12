"""
Semantic Task Interpretation & Abstraction Routing Engine for NoeticMind.

Interprets arbitrary natural-language wording into a canonical TaskInterpretation
(task_type, goals, constraints, concepts, abstraction_level, turn_mode) so downstream
reasoning modules generalize across unseen phrasings rather than relying on exact strings.
Connected to Core, SemanticFrameExtractor, PromptDecomposer, AbstractReasoner,
CausalReasoningEngine, ExecutiveController, HumanLanguageVerbalizer, and GlobalWorkspace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple


_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of",
    "in", "on", "at", "for", "with", "from", "by", "and", "or", "but", "if", "then",
    "that", "this", "these", "those", "it", "its", "they", "them", "we", "you", "your",
    "what", "why", "how", "when", "where", "which", "who", "do", "does", "did", "can",
    "could", "should", "would", "will", "about", "into", "more", "less", "most", "both",
    "same", "explain", "describe", "tell", "give", "show", "please",
}


@dataclass
class TaskInterpretation:
    task_type: str  # CAUSAL_DIAGNOSIS | CONFOUNDER_CHECK | COUNTERFACTUAL | FACTOR_RANKING | SIMPSONS_PARADOX | EXOGENOUS_ATTRIBUTION | ABSTRACTION_TRANSFER | TRADEOFF_SYNTHESIS | DECISION_EVALUATION | MULTI_TASK | FACT_MEMORY | CONVERSATIONAL_QA
    turn_mode: str  # REASONING | LEARNING | HYBRID | SAFETY
    goals: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    concepts: List[str] = field(default_factory=list)
    concept_pairs: List[Tuple[str, str]] = field(default_factory=list)
    abstraction_required: bool = False
    confidence: float = 0.80


class SemanticTaskInterpreter:
    """Maps diverse user phrasings to canonical task interpretations and abstraction routes."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._frame_extractor: Any = None
        self._prompt_decomposer: Any = None
        self._abstract_reasoner: Any = None
        self._causal_engine: Any = None
        self._executive: Any = None
        self._workspace: Any = None
        self.interpretations_count: int = 0
        self.last_interpretation: Optional[TaskInterpretation] = None

    @staticmethod
    def extract_key_concepts(text: str, limit: int = 8) -> List[str]:
        words = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", (text or "").lower())
        out: List[str] = []
        for w in words:
            if w not in _STOPWORDS and w not in out:
                out.append(w)
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def extract_concept_pair(text: str) -> Optional[Tuple[str, str]]:
        """Extract two compared/contrasted/transferred concepts from diverse phrasings."""
        low = (text or "").lower().strip()
        patterns = (
            r"(?:tradeoff|balance|tension|relationship|difference|connection|link|parallel|similarity)\s+between\s+([a-z0-9 _-]{2,40}?)\s+and\s+([a-z0-9 _-]{2,40})(?:\?|$|\.|,)",
            r"(?:what\s+do(?:es)?|how\s+do(?:es)?)\s+([a-z0-9 _-]{2,40}?)\s+and\s+([a-z0-9 _-]{2,40}?)\s+(?:have\s+in\s+common|share|compare|differ|relate)",
            r"how\s+(?:is|are)\s+(?:a\s+|an\s+)?([a-z0-9 _-]{2,40}?)\s+(?:like|similar\s+to|analogous\s+to|related\s+to)\s+(?:a\s+|an\s+)?([a-z0-9 _-]{2,40})(?:\?|$|\.|,)",
            r"(?:lessons|principles|insights|ideas)\s+from\s+([a-z0-9 _-]{2,40}?)\s+(?:apply|help|transfer)\s+(?:to|in)\s+([a-z0-9 _-]{2,40})(?:\?|$|\.|,)",
            r"(?:compare|contrast)\s+([a-z0-9 _-]{2,40}?)\s+(?:with|and|vs\.?|versus)\s+([a-z0-9 _-]{2,40})(?:\?|$|\.|,)",
            r"\b([a-z0-9 _-]{2,30}?)\s+(?:vs\.?|versus)\s+([a-z0-9 _-]{2,30})(?:\?|$|\.|,)",
        )
        for pat in patterns:
            m = re.search(pat, low)
            if m:
                a = re.sub(r"^(?:a|an|the)\s+", "", m.group(1).strip())
                b = re.sub(r"^(?:a|an|the)\s+", "", m.group(2).strip())
                if a and b and a != b:
                    return (a, b)
        return None

    def interpret(self, text: str, frame: Any = None, decomposed: Any = None, emit_event: bool = True) -> TaskInterpretation:
        raw = (text or "").strip()
        low = raw.lower()
        concepts = self.extract_key_concepts(raw)
        pair = self.extract_concept_pair(raw)
        pairs = [pair] if pair else []

        goals: List[str] = []
        if any(k in low for k in ("why", "cause", "reason", "explain", "mechanism", "driver")):
            goals.append("explain_mechanism")
        if any(k in low for k in ("should", "recommend", "avoid", "best", "abandon", "reduce", "cut", "stop")):
            goals.append("recommend_action")
        if any(k in low for k in ("rank", "prioritize", "which factors", "mattered most", "strongest")):
            goals.append("rank_causes")
        if any(k in low for k in ("compare", "contrast", "tradeoff", "vs", "versus", "like ", "share", "common", "apply to")):
            goals.append("extract_abstraction")
        if any(k in low for k in ("predict", "what happens", "downstream", "would have")):
            goals.append("predict_outcome")
        if not goals:
            goals.append("answer_query")

        constraints: List[str] = []
        if any(k in low for k in ("preserve cash", "at all costs", "minimize risk")):
            constraints.append("preserve_cash")
        if any(k in low for k in ("without retrieving", "do not retrieve", "stored facts")):
            constraints.append("no_retrieval")

        turn_mode = getattr(frame, "turn_mode", None) or (
            "REASONING" if ("?" in raw or any(g != "answer_query" for g in goals)) else "LEARNING"
        )

        # Determine canonical task_type
        task_type = "CONVERSATIONAL_QA"
        abstraction_required = False
        conf = 0.75

        if decomposed is not None and getattr(decomposed, "is_multi_part", False) and getattr(decomposed, "independent_count", 0) >= 2 and not getattr(decomposed, "shared_context", ""):
            task_type = "MULTI_TASK"
            conf = 0.94
        elif frame is not None and getattr(frame, "is_causal", lambda: False)():
            ft = frame.frame_type
            mapping = {
                "CAUSAL_GRAPH": "CAUSAL_DIAGNOSIS",
                "PROSE_CAUSAL": "CAUSAL_DIAGNOSIS",
                "CORRELATION_CONFOUNDER": "CONFOUNDER_CHECK",
                "COUNTERFACTUAL": "COUNTERFACTUAL",
                "FACTOR_ATTRIBUTION": "FACTOR_RANKING",
                "EXOGENOUS_INTERVENTION": "EXOGENOUS_ATTRIBUTION",
                "SIMPSONS_PARADOX": "SIMPSONS_PARADOX",
            }
            task_type = mapping.get(ft, "CAUSAL_DIAGNOSIS")
            conf = float(getattr(frame, "confidence", 0.92))
        elif "option a" in low and "option b" in low:
            task_type = "DECISION_EVALUATION"
            conf = 0.95
        elif pair is not None:
            is_trade = any(k in low for k in ("tradeoff", "balance", "tension", "vs", "versus"))
            task_type = "TRADEOFF_SYNTHESIS" if is_trade else "ABSTRACTION_TRANSFER"
            abstraction_required = True
            conf = 0.92
        elif re.search(
            r"\b(?:deeper\s+principle|underlying\s+pattern|common\s+pattern|abstract\s+pattern|complex\s+systems|incentives\s+shape|what\s+makes\s+a\s+good|why\s+do\s+.{3,35}\s+(?:fail|break|collapse|succeed)|how\s+does\s+feedback)\b",
            low,
        ):
            task_type = "ABSTRACTION_TRANSFER"
            abstraction_required = True
            conf = 0.89
        elif turn_mode == "LEARNING":
            task_type = "FACT_MEMORY"
            conf = 0.85

        interp = TaskInterpretation(
            task_type=task_type,
            turn_mode=turn_mode,
            goals=goals,
            constraints=constraints,
            concepts=concepts,
            concept_pairs=pairs,
            abstraction_required=abstraction_required,
            confidence=conf,
        )
        self.interpretations_count += 1
        self.last_interpretation = interp

        ws = self._workspace or getattr(self.mind, "workspace", None)
        if emit_event and ws is not None:
            from ..workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "TASK_INTERPRETED", None)
            if evt is not None:
                ws.bus.emit(
                    evt,
                    source="task_interpreter",
                    payload={
                        "task_type": task_type,
                        "turn_mode": turn_mode,
                        "abstraction": abstraction_required,
                        "goals": goals[:3],
                    },
                )
        return interp

    def stats(self) -> Dict[str, Any]:
        return {
            "interpretations_count": self.interpretations_count,
            "last_task_type": self.last_interpretation.task_type if self.last_interpretation else None,
            "last_abstraction_required": self.last_interpretation.abstraction_required if self.last_interpretation else False,
            "connected_to_core": self.mind is not None,
        }
