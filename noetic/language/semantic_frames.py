"""
Semantic Frame Extraction Engine for NoeticMind.

Parses unstructured natural-language prompts into structured SemanticFrames
(frame_type, entities, causal_edges, facts, temporal_periods, external_disruptions,
question_focus, turn_mode) and connects to NLU, CausalReasoningEngine,
SecurityGate, GlobalWorkspace, and Core.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple

from ..reasoning.constraint_design import ConstraintDesignEngine


@dataclass
class SemanticFrame:
    frame_type: str  # CAUSAL_GRAPH | SIMPSONS_PARADOX | COUNTERFACTUAL | FACTOR_ATTRIBUTION | EXOGENOUS_INTERVENTION | CORRELATION_CONFOUNDER | DECISION_ANALYSIS | FACT_TEACH | GENERAL_QUERY
    turn_mode: str   # REASONING | LEARNING | HYBRID | SAFETY
    entities: Dict[str, str] = field(default_factory=dict)
    causal_edges: List[Tuple[str, str]] = field(default_factory=list)
    facts: List[str] = field(default_factory=list)
    temporal_periods: List[str] = field(default_factory=list)
    external_disruptions: List[str] = field(default_factory=list)
    question_focus: str = ""
    confidence: float = 0.75
    premises: List[Dict[str, Any]] = field(default_factory=list)
    operations: List[Dict[str, Any]] = field(default_factory=list)
    goals: List[Dict[str, Any]] = field(default_factory=list)

    def is_causal(self) -> bool:
        return self.frame_type in {
            "CAUSAL_GRAPH",
            "SIMPSONS_PARADOX",
            "COUNTERFACTUAL",
            "FACTOR_ATTRIBUTION",
            "EXOGENOUS_INTERVENTION",
            "CORRELATION_CONFOUNDER",
            "PROSE_CAUSAL",
        }


class SemanticFrameExtractor:
    """Extracts structured semantic frames from natural-language text."""

    _DISRUPTION_TERMS = (
        "earthquake", "bridge", "hurricane", "flood", "storm", "meteor",
        "wildfire", "power outage", "power cut", "regulation", "banned", "ban ",
        "prohibited", "tariff", "pandemic", "strike", "supply chain", "lockdown",
    )

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._causal_engine: Any = None
        self._nlu: Any = None
        self._workspace: Any = None
        self.extractions_count: int = 0
        self.last_frame: Optional[SemanticFrame] = None

    def extract(self, text: str, emit_event: bool = True) -> SemanticFrame:
        raw = text or ""
        low = raw.lower()

        # Turn mode: separate REASONING from LEARNING
        has_teach = bool(re.search(r"\b(?:remember\s+that|learn\s+that|store\s+this|teach\s+you)\b", low))
        has_q = ("?" in raw) or bool(
            re.search(
                r"\b(?:question\s*:|explain\.?|rank\s+them|what\s+would|did\s+the|should\s+the|how\s+can|"
                r"design\s+(?:three|a|an|\d+)|propose\s+(?:a|an)|compare\s+.+\s+with|identify\s+(?:a|the))\b",
                low,
            )
        )
        if has_teach and has_q:
            turn_mode = "HYBRID"
        elif has_teach:
            turn_mode = "LEARNING"
        elif has_q:
            turn_mode = "REASONING"
        else:
            turn_mode = "LEARNING"

        # Extract explicit causal edges ("A -> B", "A → B") and prose causal clauses ("X led to Y", "because of X, Y", "despite X, Y")
        causal_edges: List[Tuple[str, str]] = []
        prose_causal_clauses: List[Tuple[str, str, str]] = []  # (relation_type, cause_or_factor, effect_or_outcome)
        for line in raw.splitlines():
            if "->" in line or "→" in line:
                parts = [p.strip() for p in re.split(r"\s*(?:->|→)\s*", line.strip()) if p.strip()]
                if len(parts) >= 2 and all(len(p) <= 45 for p in parts):
                    for i in range(len(parts) - 1):
                        c, e = parts[i], parts[i + 1]
                        if re.match(r"^[A-Za-z][A-Za-z0-9 _-]{0,44}$", c) and re.match(r"^[A-Za-z][A-Za-z0-9 _-]{0,44}$", e):
                            causal_edges.append((c, e))

        for sent in re.split(r"(?<=[.!?])\s+|\n+", raw):
            s = sent.strip().rstrip(".!?")
            if not s or "?" in sent:
                continue
            m_bec = re.match(r"^(?:because\s+of|due\s+to)\s+([^,]{3,60}?),\s+(.{3,80})$", s, flags=re.IGNORECASE)
            if m_bec:
                c, e = m_bec.group(1).strip(), m_bec.group(2).strip()
                prose_causal_clauses.append(("cause", c, e))
                causal_edges.append((c, e))
                continue
            m_led = re.match(r"^([A-Za-z0-9 ,_-]{3,50}?)\s+(?:led\s+to|caused|resulted\s+in|triggered|drove)\s+(.{3,80})$", s, flags=re.IGNORECASE)
            if m_led:
                c, e = m_led.group(1).strip(), m_led.group(2).strip()
                prose_causal_clauses.append(("cause", c, e))
                causal_edges.append((c, e))
                continue
            m_desp = re.match(r"^despite\s+([^,]{3,60}?),\s+(.{3,80})$", s, flags=re.IGNORECASE)
            if m_desp:
                f, out = m_desp.group(1).strip(), m_desp.group(2).strip()
                prose_causal_clauses.append(("countervailing", f, out))

        # Extract bulleted/listed facts
        facts = [
            ln.strip().lstrip("-•* ").strip()
            for ln in raw.splitlines()
            if ln.strip().startswith(("-", "•", "*"))
        ]

        # Extract temporal markers
        temporal_periods = re.findall(
            r"\b(?:year\s+\d+|month\s+\d+|week\s+\d+|one\s+week\s+later|six\s+months\s+ago|halfway\s+through)\b",
            low,
        )

        # Extract external disruptions
        external_disruptions = [t.strip() for t in self._DISRUPTION_TERMS if t in low]

        # Extract question focus
        q_m = re.search(r"question\s*:\s*([\s\S]+)$", raw, flags=re.IGNORECASE)
        question_focus = q_m.group(1).strip() if q_m else ""
        if not question_focus:
            qs = [s.strip() for s in re.split(r"(?<=[.?])\s+", raw) if "?" in s]
            question_focus = " ".join(qs)

        # Classify frame type structurally
        entities: Dict[str, str] = {}
        frame_type = "GENERAL_QUERY"
        conf = 0.65

        if causal_edges and any(k in low for k in ("causal graph", "downstream", "what happens if", "predict", "increased", "decreased")):
            frame_type = "CAUSAL_GRAPH"
            conf = 0.96
            entities["root_cause"] = causal_edges[0][0]
        elif (
            any(k in low for k in ("worse overall", "better overall", "in aggregate", "pooled", "overall average"))
            and any(k in low for k in ("group 1", "group 2", "beats", "every subgroup", "each subgroup", "each group", "each category", "each department", "both groups"))
        ):
            frame_type = "SIMPSONS_PARADOX"
            conf = 0.95
        elif re.search(
            r"\bif\b.+\bhad\s+not\b|\bhad\s+[a-z0-9 _-]{2,30}\s+not\b|\bwithout\s+(?:the\s+)?[a-z]+\b.+\bwhat\s+would\b|\bin\s+the\s+absence\s+of\b.+\bwhat\s+would\b",
            low,
        ):
            frame_type = "COUNTERFACTUAL"
            conf = 0.94
        elif any(k in low for k in ("which factors", "rank them", "which mattered most", "what drove", "prioritize")) and facts:
            frame_type = "FACTOR_ATTRIBUTION"
            conf = 0.94
        elif (
            external_disruptions
            and not re.search(r"\b(?:believes?|belief|change\s+(?:its|their|his|her)\s+belief|revise\s+(?:its|their|the)\s+belief)\b", low)
            and any(k in low for k in ("route", "delivery", "deliveries", "earthquake", "storm", "flood", "outage", "delay", "shipment", "supply chain"))
            and ("question:" in low or "year 1" in low or "should " in low or "mean " in low or "does this show" in low)
            and not any(k in low for k in ("launch failed", "pilot failed", "what lesson should be stored", "reevaluate"))
        ):
            frame_type = "EXOGENOUS_INTERVENTION"
            conf = 0.93
        elif (
            re.search(r"\bdo(?:es)?\s+[a-z0-9 _-]{2,40}?\s+(?:actually\s+)?cause\s+[a-z0-9 _-]{2,40}?\?", low)
            or re.search(r"\b(?:reduce|cut|ban|stop)\s+[a-z0-9 _-]{2,40}?\s+to\s+(?:reduce|prevent|stop|lower)\s+", low)
            or ("causal explanation" in low and ("both increased" in low or "rise together" in low or "move together" in low or "correlated" in low))
            or (
                any(k in low for k in ("correlated with", "associated with", "linked with", "linked to", "rise together", "move together", "increase together", "decrease together", "grow together", "vary together"))
                and any(k in low for k in ("cause", "causing", "responsible", "ban", "reduce", "cut", "should", "alternative explanations"))
            )
        ):
            frame_type = "CORRELATION_CONFOUNDER"
            conf = 0.94
        elif "option a" in low and "option b" in low:
            frame_type = "DECISION_ANALYSIS"
            conf = 0.95
        elif ConstraintDesignEngine.is_constraint_problem(text):
            frame_type = "CONSTRAINT_DESIGN_SYNTHESIS"
            conf = 0.95
        elif prose_causal_clauses and turn_mode == "REASONING":
            frame_type = "PROSE_CAUSAL"
            conf = 0.91
            entities["prose_clauses"] = str(len(prose_causal_clauses))
            if prose_causal_clauses:
                entities["primary_factor"] = prose_causal_clauses[0][1]
                entities["primary_outcome"] = prose_causal_clauses[0][2]
        elif turn_mode == "LEARNING":
            frame_type = "FACT_TEACH"
            conf = 0.85

        premises, operations, goals = self._extract_premises_ops_goals(raw, low, question_focus)

        frame = SemanticFrame(
            frame_type=frame_type,
            turn_mode=turn_mode,
            entities=entities,
            causal_edges=causal_edges,
            facts=facts,
            temporal_periods=temporal_periods,
            external_disruptions=external_disruptions,
            question_focus=question_focus,
            confidence=conf,
            premises=premises,
            operations=operations,
            goals=goals,
        )
        self.extractions_count += 1
        self.last_frame = frame

        if emit_event and self.mind is not None and getattr(self.mind, "workspace", None) is not None:
            from ..workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "SEMANTIC_FRAME_EXTRACTED", None)
            if evt is not None:
                self.mind.workspace.bus.emit(
                    evt,
                    source="frame_extractor",
                    payload={"frame_type": frame_type, "turn_mode": turn_mode},
                )
        return frame

    @staticmethod
    def _extract_premises_ops_goals(
        raw: str,
        low: str,
        question_focus: str,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Decompose arbitrary natural-language prompts into structured (premises, operations, goals) IR."""
        premises: List[Dict[str, Any]] = []
        operations: List[Dict[str, Any]] = []
        goals: List[Dict[str, Any]] = []

        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw or "") if s.strip()]
        for s in sents:
            sl = s.lower()
            is_q = s.endswith("?")
            # Conditional/interrogative premise clause ("If ..., can we conclude?")
            clause = s
            if is_q and "," in s and re.match(r"^(?:if|given|when|suppose|assuming)\b", sl):
                clause = s.rsplit(",", 1)[0].strip()
            elif is_q:
                continue

            cl = clause.lower()
            if re.search(r"\b(?:every|all|each|any)\s+", cl):
                premises.append({"kind": "universal", "text": clause})
            elif re.search(r"\bno\s+[a-z]", cl):
                premises.append({"kind": "negative_universal", "text": clause})
            elif re.search(r"\bsome\s+[a-z]", cl):
                premises.append({"kind": "existential", "text": clause})
            elif re.search(r"\beither\b.+\bor\b", cl):
                premises.append({"kind": "disjunctive", "text": clause})
            elif re.search(r"\brequires?\b", cl):
                premises.append({"kind": "conjunctive_requirement", "text": clause})
            elif re.search(r"\b(?:whenever|if)\b", cl):
                premises.append({"kind": "conditional_rule", "text": clause})
            elif re.search(r"\b(?:believes?|thinks?|assumes?)\b", cl):
                premises.append({"kind": "agent_belief", "text": clause})
            elif re.search(r"\b(?:observes?|sees?|saw|finds?|found|reports?|reported|measures?|measured)\b", cl):
                premises.append({"kind": "observation", "text": clause})
            elif re.search(r"\b(?:at\s+(?:noon|\d{1,2}(?::\d{2})?\s*(?:am|pm))|on\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", cl):
                premises.append({"kind": "temporal_event", "text": clause})
            else:
                premises.append({"kind": "state_assertion", "text": clause})

            # Extract operations
            if re.search(r"\b(?:plans?\s+to|scheduled)\b", cl):
                operations.append({"op": "PLAN_MOVE", "text": clause})
            elif re.search(r"\b(?:moves?|moved|transfers?|transferred|relocates?|relocated|puts?|placed?|stored|carries|carried)\b", cl):
                operations.append({"op": "MOVE", "text": clause})
            for m_op in re.finditer(
                r"\b(tripl\w*|doubl\w*|halv\w*|half\s+(?:was|were)\s+removed|"
                r"(?:add(?:ed|s)?|receives?|earns?|gains?|increases?\s+by)\s+\d+(?:\.\d+)?%?|"
                r"(?:subtracts?|subtracted|spends?|spent|loses?|lost|gives?\s+away|consumes?|uses?|decreases?\s+by|removes?)\s+\d+(?:\.\d+)?%?|"
                r"\d+(?:\.\d+)?\s+(?:[a-z]+\s+){0,2}(?:was|were)\s+(?:added|removed|subtracted))\b",
                cl,
            ):
                tok = m_op.group(1)
                if tok.startswith("tripl"):
                    op_kind = "TRIPLE"
                elif tok.startswith("doubl"):
                    op_kind = "DOUBLE"
                elif tok.startswith(("halv", "half")):
                    op_kind = "HALVE"
                elif any(k in tok for k in ("add", "receiv", "earn", "gain", "increas")):
                    op_kind = "ADD"
                else:
                    op_kind = "SUBTRACT"
                operations.append({"op": op_kind, "text": tok})

        # Extract structured goals from questions
        q_target = (question_focus or raw).strip()
        ql = q_target.lower()
        t_anchors = re.findall(
            r"\b(?:(?:at|before)\s+(?:noon|\d{1,2}(?::\d{2})?\s*(?:am|pm))|(?:on|before)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b",
            ql,
        )
        asks_latest = bool(re.search(r"\b(?:now|currently|latest|present|afterwards|after\s+[a-z]+day|after\s+the\s+latest)\b", ql))
        if t_anchors:
            goals.append({
                "goal_type": "TEMPORAL_STATE_AT",
                "time_anchors": t_anchors,
                "asks_latest": asks_latest,
                "text": q_target,
            })
        elif re.search(r"\b(?:original(?:ly)?\s+[a-z]+|was\s+originally|starting\s+[a-z]+|initial\s+[a-z]+)\b", ql):
            goals.append({"goal_type": "INITIAL_VALUE", "text": q_target})
        elif re.search(r"\b(?:how\s+many|how\s+much|what\s+output|current\s+balance|current\s+quantity)\b", ql):
            goals.append({"goal_type": "TARGET_QUANTITY", "text": q_target})
        elif re.search(r"\b(?:believe|look\s+first|think)\b.*\b(?:actually|real|really|located)\b", ql):
            goals.append({"goal_type": "BELIEF_VS_ACTUAL", "text": q_target})
        elif re.search(r"\b(?:update\s+(?:the\s+|its\s+|his\s+|her\s+)?belief|abandon\s+[^?]+\s+or\s+revise)\b", ql):
            goals.append({"goal_type": "BELIEF_REVISION", "text": q_target})
        elif re.search(r"\b(?:logically\s+equivalent|same\s+meaning)\b", ql):
            goals.append({"goal_type": "EQUIVALENCE", "text": q_target})
        elif re.search(r"\b(?:exact\s+cause|additional\s+evidence|necessarily\s+mean|defective)\b", ql):
            goals.append({"goal_type": "CAUSE_IDENTIFICATION", "text": q_target})
        elif re.search(r"\b(?:can\s+(?:it|a|an|we)|could\s+(?:a|an|it)|does\s+this\s+prove|can\s+we\s+conclude|conclude\s+that|violate\s+the\s+rule)\b", ql):
            goals.append({"goal_type": "DEDUCTIVE_VALIDITY", "text": q_target})
        else:
            goals.append({"goal_type": "GENERAL_INFO", "text": q_target})

        return premises, operations, goals

    def stats(self) -> Dict[str, Any]:
        return {
            "extractions_count": self.extractions_count,
            "last_frame_type": self.last_frame.frame_type if self.last_frame else None,
            "last_turn_mode": self.last_frame.turn_mode if self.last_frame else None,
            "connected_to_core": self.mind is not None,
        }
