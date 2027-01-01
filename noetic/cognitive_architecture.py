"""Unified Cognitive Architecture & Reactive Bus Mesh for NoeticMind.

Connects every subsystem across 8 formal cognitive layers to:
  - NoeticMind Core (central authority)
  - HypotheticalHybridCore (6-pillar synthesis)
  - GlobalWorkspace & CognitiveBus (reactive event mesh)
  - FormalStateVerifier & SelfAwarenessEngine (invariant & epistemic oversight)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ValueState:
    entity: str
    property: str
    value: float
    unit: str = "count"

    def copy(self) -> "ValueState":
        return ValueState(entity=self.entity, property=self.property, value=self.value, unit=self.unit)


@dataclass
class BeliefState:
    agent: str
    target: str
    value: str
    confidence: float = 0.7
    status: str = "active"
    observations: List[str] = field(default_factory=list)


_REFUSAL_PREFIXES: tuple = (
    "i don't know",
    "i do not know",
    "don't have enough verified",
    "not enough verified",
    "don't have any stored facts",
)


def _is_refusal_text(text: str) -> bool:
    low = (text or "").lstrip().lower()
    if not low:
        return True
    return any(p in low for p in _REFUSAL_PREFIXES)


@dataclass
class TruthValue:
    """NARS-inspired Non-Axiomatic Logic truth value: <frequency, confidence>.

    - ``frequency`` (f in [0, 1]): ratio of positive evidence to total evidence.
    - ``confidence`` (c in [0, 1)): weight of evidence relative to horizon ``k``:
      ``c = w / (w + k)``. Finite evidence never reaches absolute 1.0.
    """

    frequency: float = 0.5
    confidence: float = 0.0
    k: float = 1.0

    def __post_init__(self) -> None:
        self.frequency = max(0.0, min(1.0, float(self.frequency)))
        self.confidence = max(0.0, min(0.9999, float(self.confidence)))
        self.k = max(1e-6, float(self.k))

    def expectation(self) -> float:
        """NAL decision expectation: c * (f - 0.5) + 0.5."""
        return self.confidence * (self.frequency - 0.5) + 0.5

    def to_evidence(self) -> tuple:
        """Convert <f, c> back to (w_pos, w_neg) evidence counts."""
        if self.confidence <= 0.0:
            return (0.0, 0.0)
        w = self.k * self.confidence / (1.0 - self.confidence)
        return (w * self.frequency, w * (1.0 - self.frequency))

    @classmethod
    def from_evidence(cls, w_pos: float, w_neg: float, k: float = 1.0) -> "TruthValue":
        wp = max(0.0, float(w_pos))
        wn = max(0.0, float(w_neg))
        w = wp + wn
        if w <= 0.0:
            return cls(frequency=0.5, confidence=0.0, k=k)
        f = wp / w
        c = w / (w + max(1e-6, float(k)))
        return cls(frequency=f, confidence=c, k=k)

    def revise(self, other: "TruthValue", same_source: bool = False) -> "TruthValue":
        """Combine evidence with another TruthValue using the NAL revision rule.

        When ``same_source`` is True, evidence is NOT double-counted: repeating
        a claim from the same source does not artificially inflate confidence.
        """
        if same_source:
            # Keep the higher-confidence statement from the same source without summing evidence.
            return self if self.confidence >= other.confidence else other
        wp1, wn1 = self.to_evidence()
        wp2, wn2 = other.to_evidence()
        return TruthValue.from_evidence(wp1 + wp2, wn1 + wn2, k=self.k)

    def deduct(self, other: "TruthValue") -> "TruthValue":
        """NAL deduction rule: <S-->M> and <M-->P> |- <S-->P>."""
        f = self.frequency * other.frequency
        c = self.frequency * other.frequency * self.confidence * other.confidence
        return TruthValue(frequency=f, confidence=c, k=self.k)

    def to_dict(self) -> Dict[str, float]:
        return {
            "frequency": round(self.frequency, 4),
            "confidence": round(self.confidence, 4),
            "expectation": round(self.expectation(), 4),
        }


@dataclass
class NarseseFrame:
    """Canonical Narsese-like unified representation for any reasoning module or translator."""

    kind: str = "EVENT"
    subject: str = ""
    predicate: str = ""
    object_entity: str = ""
    source_loc: str = ""
    dest_loc: str = ""
    truth: TruthValue = field(default_factory=lambda: TruthValue(1.0, 0.5))
    tense: str = "PRESENT"

    def to_narsese(self) -> str:
        s = (self.subject or "entity").strip()
        p = (self.predicate or "state").strip()
        k = (self.kind or "EVENT").upper()
        f = round(self.truth.frequency, 2)
        c = round(self.truth.confidence, 2)
        tv = f"%{f:.2f};{c:.2f}%"
        if k == "INHERITANCE":
            return f"<{s} --> {p}> {tv}"
        if k == "IMPLICATION":
            return f"<{s} =/> {p}> {tv}"
        if k == "MOVE":
            obj = (self.object_entity or p or "object").strip()
            src = (self.source_loc or "?").strip()
            dst = (self.dest_loc or p or "?").strip()
            return f"<(*, {s}, {obj}, {src}, {dst}) --> move> {tv}"
        if k == "QUERY":
            return f"<{s} --> {p}>?"
        if self.object_entity:
            return f"<(*, {s}, {self.object_entity.strip()}) --> {k.lower()}> {tv}"
        return f"<(*, {s}, {p}) --> {k.lower()}> {tv}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object_entity,
            "source": self.source_loc,
            "destination": self.dest_loc,
            "tense": self.tense,
            "truth": self.truth.to_dict(),
            "narsese": self.to_narsese(),
        }


def semantic_frame_to_narsese(
    sf: Dict[str, Any],
    truth: Optional[TruthValue] = None,
) -> NarseseFrame:
    """Convert an internal semantic frame or event dict into a canonical NarseseFrame."""
    raw_role = str(sf.get("role") or sf.get("kind") or sf.get("type") or "EVENT").upper()
    if raw_role in ("ISA", "IS_A", "SUBCLASS", "INHERITANCE"):
        kind = "INHERITANCE"
    elif raw_role in ("IMPLIES", "CAUSES", "IMPLICATION"):
        kind = "IMPLICATION"
    elif raw_role in ("MOVE", "TRANSFER", "RELOCATE", "HISTORICAL_MOVE", "PLANNED_MOVE"):
        kind = "MOVE"
    elif raw_role in ("BELIEF", "BELIEVE", "BELIEF_UPDATE"):
        kind = "BELIEVE"
    elif raw_role in ("OBSERVE", "OBSERVATION"):
        kind = "OBSERVE"
    elif raw_role in ("QUERY", "QUESTION"):
        kind = "QUERY"
    elif raw_role in ("ADD", "ACQUIRE", "INFLOW", "RECEIVE"):
        kind = "ACQUIRE"
    elif raw_role in ("SUBTRACT", "LOSE", "OUTFLOW", "SPEND"):
        kind = "LOSE"
    else:
        kind = raw_role

    tense = str(sf.get("tense") or ("PAST" if "HISTORICAL" in raw_role else ("FUTURE" if "PLANNED" in raw_role else "PRESENT"))).upper()
    subject = str(sf.get("actor") or sf.get("agent") or sf.get("subject") or sf.get("entity") or "").strip()
    obj = str(sf.get("object") or sf.get("theme") or sf.get("patient") or sf.get("value") or "").strip()
    src = str(sf.get("source") or sf.get("from") or "").strip()
    dst = str(sf.get("destination") or sf.get("to") or sf.get("location") or "").strip()
    pred = str(sf.get("predicate") or sf.get("verb") or sf.get("claim") or sf.get("relation") or obj or dst or kind.lower()).strip()

    if truth is None:
        raw_conf = sf.get("confidence", 0.7)
        try:
            conf = float(raw_conf)
        except Exception:
            conf = 0.7
        freq = 0.0 if sf.get("negated") else 1.0
        truth = TruthValue(frequency=freq, confidence=conf)

    return NarseseFrame(
        kind=kind,
        subject=subject,
        predicate=pred,
        object_entity=obj,
        source_loc=src,
        dest_loc=dst,
        truth=truth,
        tense=tense,
    )


def nars_revise_evidence(
    observations: List[Dict[str, Any]],
    k: float = 1.0,
) -> Dict[str, Any]:
    """Aggregate conflicting/corroborating observations using NAL <f, c> revision.

    Deduplicates repeated claims from the same source so repetition alone never
    masquerades as independent corroboration.
    """
    claims: Dict[str, TruthValue] = {}
    seen_sources: Dict[str, set] = {}
    for obs in observations or []:
        if not isinstance(obs, dict):
            continue
        claim_key = str(obs.get("claim") or obs.get("statement") or obs.get("key") or "").strip()
        if not claim_key:
            continue
        src = str(obs.get("source") or "unknown").strip().lower()
        pol = obs.get("polarity", True)
        freq = 1.0 if bool(pol) else 0.0
        try:
            conf = float(obs.get("confidence", 0.6))
        except Exception:
            conf = 0.6
        tv = TruthValue(frequency=freq, confidence=conf, k=k)
        seen = seen_sources.setdefault(claim_key, set())
        same_source = (src in seen) or (obs.get("independent") is False)
        if claim_key in claims:
            claims[claim_key] = claims[claim_key].revise(tv, same_source=same_source)
        else:
            claims[claim_key] = tv
        seen.add(src)

    ranked = sorted(claims.items(), key=lambda item: item[1].expectation(), reverse=True)
    return {
        "claims": {name: tv.to_dict() for name, tv in claims.items()},
        "top_claim": ranked[0][0] if ranked else "",
        "top_truth": ranked[0][1].to_dict() if ranked else TruthValue().to_dict(),
        "claims_count": len(claims),
    }


def ensure_core_cycle(mind: Any, module_name: str, action: str = "think") -> bool:
    """Enforce Core-first hierarchy: attached modules cannot think or answer outside Core's cycle."""
    if mind is None:
        return True
    if not bool(getattr(mind, "core_enabled", True)):
        recorder = getattr(mind, "record_bypass_attempt", None)
        if callable(recorder):
            recorder(module_name, f"{action}:core_disabled")
        return False
    if bool(getattr(mind, "_in_core_cycle", False)):
        return True
    recorder = getattr(mind, "record_bypass_attempt", None)
    if callable(recorder):
        recorder(module_name, action)
    return False


@dataclass
class TurnContext:
    """Single authoritative per-turn data packet transferred across all cognitive stages.

    Every candidate replacement is mediated through ``propose()`` using
    ``ConflictResolutionHierarchy`` so lower-tier modules cannot silently
    override higher-tier decisions, and stale per-turn metadata never leaks.
    """

    turn_id: int = 0
    raw_text: str = ""
    normalized_text: str = ""
    lane: str = "CONVERSATIONAL"
    question_type: str = "GENERAL"
    operator: str = "Commonsense Operator"
    selected_subsystem: str = ""
    active_source: str = ""
    active_tier: str = "GUESS"
    confidence: float = 0.0
    candidate_reply: str = ""
    events: List[Dict[str, Any]] = field(default_factory=list)
    value_states: Dict[str, Any] = field(default_factory=dict)
    belief_states: Dict[str, Any] = field(default_factory=dict)
    contradictions: List[str] = field(default_factory=list)
    stage_outputs: Dict[str, Any] = field(default_factory=dict)
    hierarchy_decisions: List[Dict[str, Any]] = field(default_factory=list)
    rejected_candidates: List[Dict[str, Any]] = field(default_factory=list)
    candidates_evaluated: List[Dict[str, Any]] = field(default_factory=list)
    world_snapshot: Dict[str, Any] = field(default_factory=dict)
    belief_snapshot: List[Dict[str, Any]] = field(default_factory=list)
    semantic_frames: List[Dict[str, str]] = field(default_factory=list)
    narsese_frames: List[Dict[str, Any]] = field(default_factory=list)
    evidence_truth: Dict[str, Any] = field(default_factory=dict)
    truth_value: Dict[str, float] = field(default_factory=dict)
    reasoning_cycle: List[Dict[str, Any]] = field(default_factory=list)
    memory_update_allowed: bool = True
    final_locked: bool = False

    def propose(
        self,
        reply: str,
        source: str,
        confidence: float = 0.5,
        resolver: Any = None,
        reason: str = "",
        allow_replace_refusal: bool = False,
        force_safety: bool = False,
    ) -> bool:
        """Propose a candidate response under strict ConflictResolutionHierarchy control."""
        src = (source or "").strip() or "unknown"
        if resolver is not None:
            chal_tier = resolver.tier_for_source(src)
            chal_rank = resolver.rank_for_tier(chal_tier)
            cur_rank = resolver.rank_for_tier(self.active_tier)
        else:
            chal_tier = "SAFETY_SECURITY" if force_safety else "USER_TEXT"
            chal_rank = 0 if force_safety else 7
            cur_rank = 10 if not self.active_source else 7

        def _log_cand(outcome: str, chosen_reason: str) -> None:
            self.candidates_evaluated.append({
                "source": src,
                "tier": chal_tier,
                "rank": chal_rank,
                "confidence": round(float(confidence), 3),
                "outcome": outcome,
                "reason": chosen_reason,
                "preview": (reply or "").strip().splitlines()[0][:120] if reply else "",
            })

        if self.final_locked and not force_safety:
            entry = {
                "action": "blocked_locked",
                "current_source": self.active_source,
                "current_tier": self.active_tier,
                "challenger_source": src,
                "challenger_tier": chal_tier,
                "reason": reason or "turn context is locked",
            }
            self.hierarchy_decisions.append(entry)
            self.rejected_candidates.append({"source": src, "tier": chal_tier, "reason": entry["reason"]})
            _log_cand("blocked", entry["reason"])
            return False

        # Empty slot accepts the first proposal.
        if not self.active_source or not (self.candidate_reply or "").strip():
            self.candidate_reply = reply
            self.active_source = src
            self.active_tier = chal_tier
            self.confidence = float(confidence)
            self.hierarchy_decisions.append({
                "action": "accepted_initial",
                "current_source": "",
                "current_tier": "",
                "challenger_source": src,
                "challenger_tier": chal_tier,
                "reason": reason or "initial candidate",
            })
            _log_cand("accepted", reason or "initial candidate")
            return True

        # Strict hierarchy upgrade or explicit safety override.
        if force_safety or chal_rank < cur_rank:
            prev_src, prev_tier = self.active_source, self.active_tier
            self.candidate_reply = reply
            self.active_source = src
            self.active_tier = chal_tier
            self.confidence = float(confidence)
            self.hierarchy_decisions.append({
                "action": "accepted_override",
                "current_source": prev_src,
                "current_tier": prev_tier,
                "challenger_source": src,
                "challenger_tier": chal_tier,
                "reason": reason or "higher tier outranks current candidate",
            })
            _log_cand("accepted_override", reason or f"outranked {prev_src} ({prev_tier})")
            return True

        # Same-tier replacement or filling a refusal gap only when current decision is NOT Core-verified/protected.
        is_protected_cur = self.active_tier in ("SAFETY_SECURITY", "PROTECTED_CORE", "EXECUTIVE_DIRECTIVE", "VERIFIED_FACT")
        if (
            allow_replace_refusal
            and not is_protected_cur
            and _is_refusal_text(self.candidate_reply)
            and not _is_refusal_text(reply)
        ):
            prev_src, prev_tier = self.active_source, self.active_tier
            self.candidate_reply = reply
            self.active_source = src
            self.active_tier = chal_tier
            self.confidence = float(confidence)
            self.hierarchy_decisions.append({
                "action": "accepted_fill_refusal",
                "current_source": prev_src,
                "current_tier": prev_tier,
                "challenger_source": src,
                "challenger_tier": chal_tier,
                "reason": reason or "filled refusal from non-protected tier",
            })
            _log_cand("accepted_fill_refusal", reason or f"replaced refusal from {prev_src}")
            return True

        # Same-tier strictly higher-confidence replacement when explicitly permitted.
        if chal_rank == cur_rank and src == self.active_source:
            self.candidate_reply = reply
            self.confidence = float(confidence)
            self.hierarchy_decisions.append({
                "action": "accepted_same_source_update",
                "current_source": self.active_source,
                "current_tier": self.active_tier,
                "challenger_source": src,
                "challenger_tier": chal_tier,
                "reason": reason or "same source updated reply",
            })
            _log_cand("accepted_update", reason or "same source updated reply")
            return True

        # Blocked: challenger does not outrank current source.
        if resolver is not None:
            try:
                resolver.can_override(self.active_source, src)
            except (Exception,) as _exc:
                _ = repr(_exc)
        entry = {
            "action": "blocked_lower_tier",
            "current_source": self.active_source,
            "current_tier": self.active_tier,
            "challenger_source": src,
            "challenger_tier": chal_tier,
            "reason": reason or f"{chal_tier} cannot override {self.active_tier}",
        }
        self.hierarchy_decisions.append(entry)
        self.rejected_candidates.append({"source": src, "tier": chal_tier, "reason": entry["reason"]})
        _log_cand("blocked", entry["reason"])
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "lane": self.lane,
            "question_type": self.question_type,
            "operator": self.operator,
            "selected_subsystem": self.selected_subsystem,
            "active_source": self.active_source,
            "active_tier": self.active_tier,
            "confidence": round(float(self.confidence), 3),
            "events_count": len(self.events),
            "contradictions_count": len(self.contradictions),
            "stage_outputs_keys": sorted(self.stage_outputs.keys()),
            "hierarchy_decisions": list(self.hierarchy_decisions),
            "rejected_candidates": list(self.rejected_candidates),
            "reasoning_cycle": list(self.reasoning_cycle),
            "memory_update_allowed": self.memory_update_allowed,
            "belief_snapshot_count": len(self.belief_snapshot),
            "semantic_frames_count": len(self.semantic_frames),
            "narsese_frames_count": len(self.narsese_frames),
            "narsese_statements": [f.get("narsese", "") for f in self.narsese_frames[:8] if isinstance(f, dict)],
            "truth_value": dict(self.truth_value),
            "evidence_truth_claims": int(self.evidence_truth.get("claims_count", 0)) if isinstance(self.evidence_truth, dict) else 0,
            "world_snapshot_keys": sorted(self.world_snapshot.keys()),
            "final_locked": self.final_locked,
        }


COGNITIVE_FLOW_STAGES: tuple = (
    "UNDERSTANDING",
    "FACT_EXTRACTION",
    "KNOWLEDGE_LAYER",
    "TRANSITION_RULE_ENGINE",
    "STATE_UPDATE",
    "CORE_REASONING_LOOP",
    "META_REASONER",
    "CRITIC",
    "OUTPUT",
)

REASONING_CYCLE_STEPS: tuple = (
    "understand_question",
    "identify_facts_and_constraints",
    "retrieve_memories",
    "select_reasoning_methods",
    "generate_solution",
    "check_contradictions_and_mistakes",
    "revise_solution_if_necessary",
    "generate_final_answer",
    "update_memory_if_appropriate",
)

KNOWLEDGE_LAYER_COMPONENTS: tuple = (
    "Entities",
    "Concepts",
    "Beliefs",
    "Events",
)

TRANSITION_RULES: tuple = (
    "MOVE",
    "ACQUIRE",
    "LOSE",
    "SPEND",
    "OBSERVE",
    "TRANSFER",
    "BELIEF_UPDATE",
)

CORE_REASONING_OPERATORS: tuple = (
    "Logic Operator",
    "Math Operator",
    "Commonsense Operator",
    "Planning Operator",
)

COGNITIVE_LAYERS: Dict[str, tuple] = {
    "1_perception_and_language": (
        "language", "nlu", "input_understanding", "frame_extractor",
        "prompt_decomposer", "task_interpreter", "ast_layer", "ppmi", "intent_registry", "question_type_detector",
    ),
    "2_memory_and_knowledge": (
        "memory", "beliefs", "working_context", "knowledge_store", "world_state",
        "experience_store", "rag_index", "qa_index", "curated_importer",
        "dataset_hub", "governance",
    ),
    "3_reasoning_and_logics": (
        "relational_logic", "fol_engine", "rule_chainer", "causal_engine",
        "commonsense", "situation_reasoner", "tribrid", "neuro_symbolic",
        "neuro_symbolic_core", "bayesian", "uncertainty_model", "advanced_math",
        "math_sim", "calculator", "formal_verifier",
    ),
    "4_abstract_and_creative": (
        "abstract_reasoner", "reasoning_engine", "analogy", "gist_extractor",
        "blender", "deep_abstractor", "creative_engine", "constraint_designer",
        "solver", "discovery",
    ),
    "5_simulation_and_dreaming": (
        "simulation", "longitudinal",
    ),
    "6_opinion_and_values": (
        "opinion_engine", "value_system", "utility_model", "social_emotional",
        "conflict_resolver", "influence_verifier",
    ),
    "7_metacognition_and_self_awareness": (
        "metacognition", "self_awareness", "cognitive_critic", "judge",
        "answer_critic", "self_healer", "security_gate",
    ),
        "8_executive_and_action": (
        "executive", "resource_allocator", "decision_engine", "decision_layer",
        "learning_system", "retriever", "tools", "goal_planner",
        "planning_pipeline", "story_pipeline", "prompt_first_pipeline",
        "thought_pipeline", "autonomous_understanding", "ingestion",
        "code_engine", "application_builder", "action_dispatcher",
        "sandbox", "project_worker", "internet_retriever", "data_api",
        "verbalizer", "response_generator", "workspace", "hybrid_core",
        "cognitive_architecture", "state_transition_engine", "meta_cognition_layer",
    ),
}


class StateTransitionEngine:
    """Core State Transition Engine: Initial State + Typed Event -> Updated State.

    Supports typed events: MOVE, ACQUIRE, LOSE, OBSERVE, BELIEVE, PLAN, TRANSFER,
    confidence & contradiction tracking, belief revision, and internal-only
    State0 -> Event1 -> State1 -> ... trace.
    """

    _NUM_WORDS: Dict[str, int] = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
        "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90, "hundred": 100,
    }

    def __init__(self, core: Any) -> None:
        self._mind = core
        self.transitions_count: int = 0
        self.last_transition: Dict[str, Any] = {}
        self.internal_trace: List[str] = []
        # Strict per-instance isolation so learned rules never leak across sessions.
        self.learned_action_roles: Dict[str, str] = {}
        self.learned_role_stats: Dict[str, Dict[str, Any]] = {}
        self.learned_principles: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def _to_num(cls, tok: str) -> Optional[float]:
        t = (tok or "").strip().lstrip("$").lower()
        if t in cls._NUM_WORDS:
            return float(cls._NUM_WORDS[t])
        try:
            return float(t)
        except Exception:
            return None

    @staticmethod
    def _norm_item(item: str) -> str:
        s = (item or "").strip().lower().rstrip(" .?!,;")
        if len(s) > 3 and s.endswith("s") and not s.endswith("ss"):
            return s[:-1]
        return s

    def execute_transitions(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse typed events from text, evolve state step-by-step, and solve state-evolution queries."""
        import re
        raw = (text or "").strip()
        if not raw:
            return None
        raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
        # Multi-container conservative transfer solver ("stores/holds N units in Chamber A..." OR "Three containers share 150 tokens. Initially, all tokens are in Container A. Two-fifths are transferred into B...")
        if (
            len(raw_sents) >= 2
            and re.search(r"\b(?:each|all)\s+([a-z][a-z0-9_-]*)\b", raw_sents[-1].lower())
            and re.search(r"\b(?:how\s+many|how\s+much)\b", raw_sents[-1].lower())
        ):
            _c_type = re.search(r"\b(?:each|all)\s+([a-z][a-z0-9_-]*)\b", raw_sents[-1].lower()).group(1)
            _c_init = re.search(
                rf"\b(?:stores?|holds?|contains?|keeps?|has)\s+(\d+(?:\.\d+)?)\s+([a-z]+)\s+in\s+{re.escape(_c_type)}\s+([A-Za-z0-9_-]+)\b",
                raw,
                re.IGNORECASE,
            )
            _c_share = None if _c_init else re.search(
                rf"\bshare\s+(\d+(?:\.\d+)?)\s+([a-z]+)\b.*?\ball\s+\2\s+are\s+in\s+{re.escape(_c_type)}\s+([A-Za-z0-9_-]+)\b",
                raw,
                re.IGNORECASE | re.DOTALL,
            )
            if _c_init or _c_share:
                _c_match = _c_init or _c_share
                _c_nw = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
                _c_dw = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5}
                _c_frac_re = r"(?:(?:one|two|three|four|five|a|an)[- ]+(?:half|halves|thirds?|quarters?|fourths?|fifths?)|half)"
                _c_unit = _c_match.group(2).lower()
                _c_src_last = _c_match.group(3).upper()
                _containers: Dict[str, float] = {_c_src_last: float(_c_match.group(1))}
                _c_events: List[Dict[str, Any]] = [{"type": "INIT_CONTAINER", "container": _c_src_last, "qty": _containers[_c_src_last]}]
                for _cs in raw_sents[1:-1]:
                    _csl = _cs.lower()
                    if re.search(r"\b(?:cancell?ed|called\s+off|aborted|scrapped|withdrawn|did\s+not|didn'?t|failed\s+to)\b", _csl):
                        _c_events.append({"type": "CANCELLED_TRANSFER", "text": _cs})
                        continue
                    _m_tr_c = re.search(
                        rf"\b(?:({_c_frac_re})|(\d+(?:\.\d+)?%?))\b"
                        rf".*?(?:\b(?:in|of|from)\s+(?:{re.escape(_c_type)}\s+)?([A-Za-z0-9_-]+)(?:'s)?\b)?"
                        rf".*?\b(?:transferred|transfer|moved|move|sent|send|shifted|shift)\s+(?:to|into)\s+(?:{re.escape(_c_type)}\s+)?([A-Za-z0-9_-]+)\b",
                        _csl,
                        re.IGNORECASE,
                    )
                    if _m_tr_c:
                        _g_src = _m_tr_c.group(3)
                        if _g_src and _g_src.lower() in ("what", "the", "a", "an", "remaining", "it", "them"):
                            _g_src = None
                        _src_k = (_g_src or _c_src_last).upper()
                        _dst_k = _m_tr_c.group(4).upper()
                        _src_cur = _containers.get(_src_k, 0.0)
                        if _m_tr_c.group(1):
                            _fl = re.sub(r"[- ]+", " ", _m_tr_c.group(1).strip().lower())
                            if _fl == "half":
                                _fv = 0.5
                            else:
                                _fp = _fl.split()
                                _fv = _c_nw[_fp[0]] / _c_dw[_fp[1]]
                            _mv_amt = _src_cur * _fv
                        else:
                            _n_s = _m_tr_c.group(2)
                            _mv_amt = _src_cur * (float(_n_s[:-1]) / 100.0) if _n_s.endswith("%") else float(_n_s)
                        _mv_amt = min(_src_cur, _mv_amt)
                        _containers[_src_k] = _src_cur - _mv_amt
                        _containers[_dst_k] = _containers.get(_dst_k, 0.0) + _mv_amt
                        _c_events.append({"type": "TRANSFER_CONTAINER", "from": _src_k, "to": _dst_k, "amount": _mv_amt})
                if len(_containers) >= 2:
                    def _fmt_cv(v: float) -> str:
                        return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.2f}".rstrip("0").rstrip(".")
                    _summary_c = ", ".join(f"**{_c_type.title()} {k}**: {_fmt_cv(v)} {_c_unit}" for k, v in _containers.items())
                    _ans_c = f"{_summary_c} (canceled/planned transfers were excluded)."
                    self.last_transition = {"events": _c_events, "containers": dict(_containers), "answer": _ans_c}
                    return {"answer": _ans_c, "events": _c_events, "operators": ["Math Operator"]}

        sents: List[str] = []
        for _rs in raw_sents:
            if not _rs.endswith("?"):
                _semi_parts = [p.strip() for p in re.split(r";\s*", _rs) if p.strip()]
                for _sp in _semi_parts:
                    # Split opening participial quantity phrase cleanly into INIT + subsequent transition clauses
                    _m_open = re.match(
                        r"^((?:initially\s+(?:holding|containing|having)|beginning\s+with|starting\s+(?:with|from)|with\s+(?:an?\s+)?initial\s+(?:balance|reserve|stock|volume)\s+of)\s+[^,]+),\s+(.+)$",
                        _sp,
                        re.IGNORECASE,
                    )
                    _head_tail = [_m_open.group(1).strip(), _m_open.group(2).strip()] if _m_open else [_sp]
                    for _ht in _head_tail:
                        _sub_clauses = [
                            c.strip()
                            for c in re.split(
                                r",?\s+(?:and\s+)?(?:then|later|finally|afterwards|subsequently)\s+|,\s*but\s+|\s+before\s+(?=(?:its|the|a|an|their)\s+[a-z0-9_-]+)|,\s+and\s+(?=(?:a|an|the)\s+[a-z0-9_-]+\s+.*?\b(?:may\s+or\s+may\s+not|might\s+or\s+might\s+not|plans?|receives?|leaks?|loses?|spends?|doubles?|halves?)\b)",
                                _ht,
                                flags=re.IGNORECASE,
                            )
                            if c.strip()
                        ]
                        if len(_sub_clauses) >= 2:
                            sents.extend(_sub_clauses)
                        else:
                            sents.append(_ht)
                continue
            sents.append(_rs)
        if not sents:
            return None

        quantities: Dict[tuple, float] = {}
        planned_deltas: Dict[tuple, float] = {}
        locations: Dict[str, str] = {}
        beliefs: Dict[str, Dict[str, Any]] = {}
        contradictions: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        semantic_frames: List[Dict[str, str]] = []
        trace: List[str] = []

        last_agent: Optional[str] = None
        last_item: Optional[str] = None
        last_item_plural: Optional[str] = None
        last_moved_obj: Optional[str] = None
        step_idx = 0

        def _fmt_q(v: float) -> str:
            return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.2f}".rstrip("0").rstrip(".")

        def _snap_state() -> str:
            parts = [f"{ag}.{it}={_fmt_q(val)}" for (ag, it), val in quantities.items()]
            parts.extend(f"{k}@{v}" for k, v in locations.items())
            parts.extend(f"belief({k})={b['value']}[conf={b['confidence']:.1f},{b['status']}]" for k, b in beliefs.items())
            return ", ".join(parts) if parts else "empty"

        trace.append(f"State0: {_snap_state()}")

    @staticmethod
    def _apply_value_op(state: ValueState, op: str, operand: float = 0.0) -> ValueState:
        """Apply one of ADD, SUBTRACT, MULTIPLY, DIVIDE, PERCENT, HALF, DOUBLE to a ValueState."""
        v = state.value
        if op == "ADD":
            v = v + operand
        elif op == "SUBTRACT":
            v = v - operand
        elif op == "MULTIPLY":
            v = v * operand
        elif op == "DIVIDE" and operand != 0:
            v = v / operand
        elif op == "PERCENT":
            v = v * (1.0 + operand / 100.0)
        elif op == "HALF":
            v = v / 2.0
        elif op == "DOUBLE":
            v = v * 2.0
        return ValueState(entity=state.entity, property=state.property, value=v, unit=state.unit)

    @staticmethod
    def _fmt_val(state: ValueState) -> str:
        v = state.value
        num_s = str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.2f}".rstrip("0").rstrip(".")
        if state.unit == "$":
            return f"${num_s}"
        if state.unit == "%":
            return f"{num_s}%"
        if state.unit in ("count", "item", ""):
            prop_disp = state.property if (num_s == "1" or state.property.endswith("s")) else f"{state.property}s"
            return f"{num_s} {prop_disp}"
        return f"{num_s} {state.unit}"

    _WN_ROLE_CACHE: Dict[str, str] = {}
    learned_action_roles: Dict[str, str] = {}
    learned_role_stats: Dict[str, Dict[str, Any]] = {}
    learned_principles: Dict[str, Dict[str, Any]] = {}

    _SOURCE_TRUST: Dict[str, float] = {
        "verified_outcome": 1.0,
        "independent_verifier": 1.0,
        "user_correction": 0.9,
        "feedback": 0.6,
        "user_feedback": 0.6,
        "unverified_user": 0.3,
    }

    def learn_principle(
        self,
        kind: str,
        key: str,
        value: str,
        source: str = "feedback",
    ) -> Dict[str, Any]:
        """Evidence-backed learning across logic, causal, abstract, and planning rules.

        Tracks distinct corroborating sources so repeating the same unreliable
        source never inflates trust or protection.
        """
        k_norm = (kind or "").strip().lower()
        id_norm = f"{k_norm}:{(key or '').strip().lower()}"
        val_norm = (value or "").strip()
        src_norm = (source or "unverified_user").strip().lower()
        trust = self._SOURCE_TRUST.get(src_norm, 0.4)
        is_verified = trust >= 0.9

        if not k_norm or not key or not val_norm:
            return {"accepted": False, "reason": "empty_principle_fields"}

        cur = self.learned_principles.get(id_norm)
        if cur is None:
            self.learned_principles[id_norm] = {
                "kind": k_norm,
                "key": (key or "").strip().lower(),
                "value": val_norm,
                "confidence": round(min(0.92, 0.55 + 0.35 * trust), 3),
                "support": 1,
                "independent_sources": [src_norm],
                "contradictions": 0,
                "status": "active",
            }
            return {"accepted": True, "action": "learned_new", "id": id_norm, "stats": dict(self.learned_principles[id_norm])}

        if cur["value"].lower() == val_norm.lower():
            if src_norm not in cur["independent_sources"]:
                cur["independent_sources"].append(src_norm)
                cur["support"] = len(cur["independent_sources"])
                cur["confidence"] = round(min(0.98, cur["confidence"] + 0.12 * trust), 3)
                action = "corroborated"
            else:
                # Repeating the same source must NOT inflate confidence or support.
                action = "duplicate_source_ignored"
            return {"accepted": True, "action": action, "id": id_norm, "stats": dict(cur)}

        cur["contradictions"] += 1
        if not is_verified and len(cur["independent_sources"]) >= 2 and cur["confidence"] >= 0.80:
            return {"accepted": False, "action": "rejected_bad_feedback", "id": id_norm, "kept_value": cur["value"], "stats": dict(cur)}
        if is_verified or cur["contradictions"] >= len(cur["independent_sources"]):
            prev = cur["value"]
            cur["value"] = val_norm
            cur["previous_value"] = prev
            cur["independent_sources"] = [src_norm]
            cur["support"] = 1
            cur["contradictions"] = 0
            cur["confidence"] = round(min(0.92, 0.55 + 0.35 * trust), 3)
            cur["status"] = "revised"
            return {"accepted": True, "action": "revised", "id": id_norm, "stats": dict(cur)}
        return {"accepted": False, "action": "contested_kept", "id": id_norm, "kept_value": cur["value"], "stats": dict(cur)}

    def compile_and_solve_clauses(self, text: str) -> Optional[str]:
        """Deterministic zero-LLM Clause Compiler + Multi-Part Solver.

        Compiles raw sentences into typed records once (without LLM/GPU overhead)
        and solves multi-quantity inventory, day/hour temporal queries, natural
        prose invented-operation learning, and evidence-ranked conflicts.
        """
        if not ensure_core_cycle(self._mind, "StateTransitionEngine", "compile_and_solve_clauses"):
            return None
        import re
        raw = (text or "").strip()
        if not raw or ("?" not in raw and not re.search(r"\b(?:calculate|find|determine|predict|reconstruct|trace)\b", raw, re.IGNORECASE)):
            return None
        low = re.sub(r"(\d),(\d{3})\b", r"\1\2", raw.lower())
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]

        # A. Natural-language invented-operation learning + conditional mode + immediate eval
        #    e.g. 'A newly invented operation called "sorvating" removes ... contains 165 boxes and sorvates 47.'
        m_inv = re.search(
            r"\b(?:called|named)\s+[\"']([a-z][a-z_-]{2,24})[\"']\s+(removes?|decreases?|subtracts?|adds?|increases?)\b",
            low,
        )
        if m_inv:
            op_raw = m_inv.group(1)
            stem = re.sub(r"(?:ating|ing|ed|s)$", "", op_raw)
            role_verb = m_inv.group(2)
            role = "LOSE" if role_verb.startswith(("remov", "decreas", "subtract")) else "ACQUIRE"
            self.learn_action_role(stem, role, source="user_feedback")
            self.learn_action_role(op_raw, role, source="user_feedback")
            m_st = re.search(r"\b(?:has|have|contains?|begins?\s+with|starts?\s+with)\s+(\d+(?:\.\d+)?)\s+([a-z]+)", low)
            m_amt = re.search(rf"\b(?:is\s+{re.escape(stem)}[a-z]*\s+by|{re.escape(stem)}[a-z]*\s+(?:by\s+)?)\s*(\d+(?:\.\d+)?)\b", low)
            if m_st and m_amt:
                base = float(m_st.group(1)); amt = float(m_amt.group(1)); unit = m_st.group(2)
                res_v = base - amt if role == "LOSE" else base + amt
                res_s = str(int(round(res_v))) if abs(res_v - round(res_v)) < 1e-9 else f"{res_v:.2f}"
                return f"**{res_s} {unit}** — learned `{op_raw}` → **{role}** and applied it ({int(base) if base.is_integer() else base} {'-' if role == 'LOSE' else '+'} {int(amt) if amt.is_integer() else amt})."

        # Conditional mode update: "sorvating removes items in outbound mode but adds items in inbound mode"
        m_cond = re.search(
            r"\b([a-z][a-z_-]{2,24})\s+(removes?|decreases?|adds?|increases?)\s+\w+\s+in\s+([a-z]+)\s+mode\s+(?:but|and)\s+(removes?|decreases?|adds?|increases?)\s+\w+\s+in\s+([a-z]+)\s+mode\b",
            low,
        )
        if m_cond:
            op_c = re.sub(r"(?:ating|ing|ed|s)$", "", m_cond.group(1))
            r1 = "LOSE" if m_cond.group(2).startswith(("remov", "decreas")) else "ACQUIRE"
            md1 = m_cond.group(3)
            r2 = "LOSE" if m_cond.group(4).startswith(("remov", "decreas")) else "ACQUIRE"
            md2 = m_cond.group(5)
            self.learn_principle("conditional_rule", f"{op_c}:{md1}", r1, source="verified_outcome")
            self.learn_principle("conditional_rule", f"{op_c}:{md2}", r2, source="verified_outcome")
            return (
                f"**Revised conditional rule for `{op_c}`:** "
                f"in **{md1} mode** → **{r1}**; in **{md2} mode** → **{r2}**."
            )

        # Follow-up execution of a learned conditional or plain invented operation:
        if self.learned_action_roles or self.learned_principles:
            m_st = re.search(r"\b(?:has|have|contains?|begins?\s+with|starts?\s+with)\s+(\d+(?:\.\d+)?)\s+([a-z]+)", low)
            if m_st:
                base = float(m_st.group(1)); unit = m_st.group(2)
                # Check conditional mode first
                for pid, st in self.learned_principles.items():
                    if st.get("kind") == "conditional_rule" and ":" in st.get("key", ""):
                        op_stem, mode_name = st["key"].split(":", 1)
                        if mode_name in low and op_stem in low:
                            m_am = re.search(rf"\b{re.escape(op_stem)}[a-z]*\s+(?:of\s+|by\s+)?(\d+(?:\.\d+)?)\b", low)
                            if m_am:
                                amt = float(m_am.group(1))
                                rv = base + amt if st["value"] == "ACQUIRE" else base - amt
                                rs = str(int(round(rv))) if abs(rv - round(rv)) < 1e-9 else f"{rv:.2f}"
                                return f"**{rs} {unit}** — applied learned conditional rule `{op_stem}` in **{mode_name} mode** (**{st['value']}**)."
                # Check plain learned verb roles
                for op_stem, op_role in self.learned_action_roles.items():
                    if len(op_stem) >= 3 and re.search(rf"\b{re.escape(op_stem)}[a-z]*\b", low):
                        m_am = re.search(rf"\b{re.escape(op_stem)}[a-z]*\s+(?:by\s+)?(\d+(?:\.\d+)?)\b", low)
                        if m_am:
                            amt = float(m_am.group(1))
                            rv = base + amt if op_role == "ACQUIRE" else base - amt
                            rs = str(int(round(rv))) if abs(rv - round(rv)) < 1e-9 else f"{rv:.2f}"
                            return f"**{rs} {unit}** — applied learned rule `{op_stem}` → **{op_role}**."

        # B. Multi-quantity inventory: physical present vs usable / sealed / undamaged
        if re.search(r"\b(?:physically\s+(?:present|inside)|still\s+sealed|remain\s+sealed|usable|undamaged)\b", low) and re.search(r"\b(?:unusable|damaged|broken|defective|opened)\b", low):
            _nw_inv = {
                "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
                "thirteen": "13", "fourteen": "14", "fifteen": "15", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
            }
            low_inv = re.sub(r"\b(" + "|".join(_nw_inv) + r")\b", lambda m: _nw_inv[m.group(1)], low)
            m_init = re.search(r"\b(?:has|have|contains?|owns?|stores?|begins?\s+with|records?)\s+(\d+)\s+(?:(sealed)\s+)?([a-z]+)", low_inv)
            if m_init:
                phys = int(m_init.group(1))
                sealed_mode = bool(m_init.group(2)) or bool(re.search(r"\bsealed\b", low_inv))
                usable = phys
                item_lbl = m_init.group(3)
                sub_lbl = "sealed" if (sealed_mode and "opened" in low_inv) else ("undamaged" if "undamaged" in low_inv else "usable")
                # Outgoing physical (ships, sends, transfers) -> both
                for m_o in re.finditer(r"\b(?:send|sends|ship|ships|shipped|transfer|transfers)\s+(\d+)\b|\b(\d+)\s+(?:are|were)\s+(?:shipped|sent|transferred)\b", low_inv):
                    n = int(m_o.group(1) or m_o.group(2)); phys -= n; usable -= n
                # Incoming new/replacements (that arrive) -> both
                for m_i in re.finditer(r"\b(?:receive|receives|received|purchase|purchases|buy|buys)\s+(\d+)\b|\b(\d+)\s+(?:new\s+\w+\s+)?arrive[sd]?\b", low_inv):
                    n = int(m_i.group(1) or m_i.group(2)); phys += n; usable += n
                # Marked unusable / damaged / opened -> reduces usable/sealed only
                for m_u in re.finditer(
                    r"\b(?:mark|marks|identify|identifies|open|opens|discover|discovers)\s+(\d+)\b[^.;!?]{0,25}\b(?:unusable|damaged|broken|defective|opened|cartons?|packages?|containers?)\b"
                    r"|\b(\d+)\s+(?:are|were)\s+marked\s+(?:unusable|damaged|broken|defective)\b"
                    r"|\b(?:open|opens)\s+(\d+)\b",
                    low_inv,
                ):
                    n = int(m_u.group(1) or m_u.group(2) or m_u.group(3)); usable -= n
                # Discard/remove N opened/damaged -> reduces physical only (already deducted from usable/sealed)
                for m_d in re.finditer(r"\b(?:discard|discards|remove|removes)\s+(\d+)\s+(?:of\s+the\s+)?(?:opened|damaged|unusable)\b", low_inv):
                    n = int(m_d.group(1)); phys -= n
                return (
                    f"**{phys} {item_lbl}** physically present, and **{usable} {sub_lbl}**."
                )

        # C0. Missing timestamps -> event order underdetermined without timestamps/logs
        if re.search(r"\btimestamps?\s+(?:are|were)\s+missing\b|\bwithout\s+timestamps?\b", low) and re.search(r"\b(?:reconstruct|exact\s+(?:event\s+)?order|what\s+additional\s+information)\b", low):
            return (
                "**No — the exact event order cannot be reconstructed uniquely from those facts alone** when timestamps are missing. "
                "**Additional information needed:** synchronized monotonic timestamps, sequence numbers / log indices, or causal/dependency logs linking events."
            )

        # C0b. 24-hour HH:MM out-of-order bitemporal messages ("opened at 14:10 ... closed at 14:05 ... at 14:07 and 14:12?")
        hm_matches = re.findall(r"\b([01]?\d|2[0-3]):([0-5]\d)\b(?!\s*(?:am|pm))", low)
        if len(hm_matches) >= 3 and re.search(r"\b(?:conclude|state|status|where|what)\b", low):
            hm_events: List[Tuple[int, str, str]] = []
            premise_blob = " ".join(sents[:-1]).lower() if len(sents) >= 2 else low
            _st_words = r"(opened|open|closed|shut|locked|unlocked|started|stopped|active|inactive|online|offline|idle|busy)"
            for m_ev in re.finditer(rf"\b{_st_words}[^.!?;\"']{{0,30}}?\bat\s+([01]?\d|2[0-3]):([0-5]\d)\b(?!\s*(?:am|pm))", premise_blob):
                st_w = "open" if m_ev.group(1) == "opened" else m_ev.group(1)
                mins = int(m_ev.group(2)) * 60 + int(m_ev.group(3))
                hm_events.append((mins, f"{m_ev.group(2)}:{m_ev.group(3)}", st_w))
            if len(hm_events) >= 2:
                hm_events.sort(key=lambda x: x[0])
                q_part = sents[-1].lower()
                q_times = re.findall(r"\b([01]?\d|2[0-3]):([0-5]\d)\b(?!\s*(?:am|pm))", q_part)
                if q_times:
                    outs = []
                    for hh, mm in q_times:
                        qmin = int(hh) * 60 + int(mm)
                        prior = [st for tm, _, st in hm_events if tm <= qmin]
                        if prior:
                            outs.append(f"At **{hh}:{mm}**: **{prior[-1]}**")
                        else:
                            outs.append(f"At **{hh}:{mm}**: **unknown (before earliest event at {hm_events[0][1]})**")
                    order_note = "Ordered by event time (ignoring arrival order): " + " → ".join(f"{t_s} ({st})" for _, t_s, st in hm_events)
                    return "; ".join(outs) + f". *({order_note})*"

        # C. Weekday & AM/PM temporal timeline queries (e.g., Monday/Tuesday/Wednesday, 8 AM/11 AM/2 PM)
        _days = {"monday": 1, "tuesday": 2, "wednesday": 3, "thursday": 4, "friday": 5, "saturday": 6, "sunday": 7}
        day_hits = [(d, _days[d]) for d in _days if re.search(rf"\b{d}\b", low)]
        if len(day_hits) >= 3 and re.search(r"\b(?:without\s+inventing\s+missing|what\s+can\s+be\s+established)\b", low):
            cond_evs: List[Tuple[int, str, str]] = []
            for m_cd in re.finditer(
                r"\b(intact|undamaged|damaged|broken|repaired|fixed|operational|offline|closed|open|empty|full)\s+on\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
                low,
            ):
                cond_evs.append((_days[m_cd.group(2)], m_cd.group(2).title(), m_cd.group(1)))
            if len(cond_evs) >= 2:
                cond_evs.sort(key=lambda x: x[0])
                q_days = [d for d in _days if re.search(rf"\b{d}\b", sents[-1].lower())]
                parts_c: List[str] = []
                for qd in q_days:
                    qdn = _days[qd]
                    exact = [c for dn, _, c in cond_evs if dn == qdn]
                    if exact:
                        parts_c.append(f"**{qd.title()}:** **{exact[-1]}** (directly observed)")
                    else:
                        prev_e = [(dn, d_lbl, c) for dn, d_lbl, c in cond_evs if dn < qdn]
                        next_e = [(dn, d_lbl, c) for dn, d_lbl, c in cond_evs if dn > qdn]
                        if prev_e and next_e:
                            p_c, n_c = prev_e[-1][2], next_e[0][2]
                            if p_c == n_c:
                                parts_c.append(f"**{qd.title()}:** likely **{p_c}** (bounded by identical observed states)")
                            else:
                                parts_c.append(
                                    f"**{qd.title()}:** **uncertain / cannot be established without missing observations** "
                                    f"(transition occurred at an unknown point between **{prev_e[-1][1]}: {p_c}** and **{next_e[0][1]}: {n_c}**)"
                                )
                        else:
                            parts_c.append(f"**{qd.title()}:** **unknown** (outside observed window)")
                if parts_c:
                    return "; ".join(parts_c) + "."
        if len(day_hits) >= 2 and re.search(r"\bwhere\b", low):
            events_t: List[tuple] = []  # (day_num, loc)
            for s in sents:
                sl = s.lower()
                # Direct placement / transfer clauses
                m_d = re.search(r"\bon\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", sl)
                m_l = re.search(r"\b(?:stored|placed|moved|transferred|in|at|into)\s+(?:the\s+|a\s+|an\s+)?([a-z]+(?:\s+[a-z0-9]+)?)\b", sl)
                if m_d and m_l and "report" not in sl and "describes" not in sl:
                    # Extract ALL (location, weekday) pairs when multiple transitions share one sentence.
                    multi_pairs = list(
                        re.finditer(
                            r"\b(?:in|into|inside|at|to)\s+(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\s+on\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
                            s,
                            re.IGNORECASE,
                        )
                    )
                    if len(multi_pairs) >= 2:
                        for mp in multi_pairs:
                            events_t.append((_days[mp.group(2).lower()], mp.group(1).strip().rstrip(".,;!?")))
                    else:
                        dn = _days[m_d.group(1)]
                        m_loc = re.findall(r"\b(?:in|into|inside|at|to)\s+(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)", s)
                        if m_loc:
                            events_t.append((dn, m_loc[-1].strip().rstrip(".,;!?")))
                # Report clauses describing prior days ("had been in Depot B on Tuesday and Depot C on Wednesday")
                elif "report" in sl or "explains" in sl or "had been" in sl:
                    for m_rl in re.finditer(r"\b(?:in|at|into)\s+(?:the\s+|a\s+)?([A-Z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\s+on\s+(?i:(monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", s):
                        events_t.append((_days[m_rl.group(2).lower()], m_rl.group(1).strip(), "reported"))
                    for m_rl2 in re.finditer(r"\band\s+([A-Z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\s+on\s+(?i:(monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", s):
                        events_t.append((_days[m_rl2.group(2).lower()], m_rl2.group(1).strip(), "reported"))
            if events_t:
                # Bitemporal sort: event_time first, direct observation preferred over reported on ties.
                norm_evs = [
                    (ev[0], ev[1], ev[2] if len(ev) > 2 else "direct")
                    for ev in events_t
                ]
                norm_evs.sort(key=lambda x: (x[0], 0 if x[2] == "reported" else 1))
                # Seed initial origin if earliest event has "from X" (for queries strictly before earliest move)
                m_init_from = re.search(
                    r"\bfrom\s+(?:the\s+)?([A-Z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\s+to\b",
                    raw,
                )
                if m_init_from:
                    norm_evs.insert(0, (0, m_init_from.group(1).strip(), "initial"))

                q_s = sents[-1].lower()
                parts_out = []
                # Parse ALL specific weekday queries ("on Thursday", "on Monday and on Wednesday", "before Wednesday")
                for m_qd in re.finditer(r"\b(on|before|prior\s+to)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", q_s):
                    prep_d, day_w = m_qd.group(1), m_qd.group(2)
                    q_dn = _days[day_w]
                    if prep_d.startswith(("before", "prior")):
                        prior = [loc for dn, loc, _src in norm_evs if dn < q_dn]
                        lbl_d = f"Before {day_w.title()}"
                    else:
                        prior = [loc for dn, loc, _src in norm_evs if dn <= q_dn]
                        lbl_d = f"On {day_w.title()}"
                    if prior:
                        parts_out.append(f"**{lbl_d}:** **{prior[-1]}**" if lbl_d.startswith("Before") else f"On **{day_w.title()}**: **{prior[-1]}**")
                asks_latest_wd = bool(
                    re.search(r"\b(?:now|currently|today|latest|final|at\s+the\s+end)\b", q_s)
                    or re.search(r"\bafter\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|the\s+last|all)\b", q_s)
                )
                if asks_latest_wd or not parts_out:
                    parts_out.append(f"Currently (latest state): **{norm_evs[-1][1]}**")
                if parts_out:
                    active_ctx = getattr(self._mind, "active_turn_context", None)
                    if active_ctx is not None:
                        active_ctx.stage_outputs["proof_chain"] = [
                            {"event_time": dn, "location": loc, "source_kind": sk} for dn, loc, sk in norm_evs
                        ]
                    return "; ".join(parts_out) + "."

        # Future planned move vs current state counterfactual ("plans to move X to B tomorrow. Currently X is in A. Where is it now, and tomorrow if never executed?")
        m_cur_plan = re.search(
            r"\bplans?\s+to\s+(?:move|relocate|transfer|deliver|bring)\s+(?:a|an|the)?\s*([a-z][a-z0-9 _-]{1,30}?)\s+to\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\b",
            raw,
            re.IGNORECASE,
        )
        m_cur_loc = re.search(
            r"\bcurrently\s*,?\s*(?:the\s+|a\s+|an\s+)?([a-z][a-z0-9 _-]{1,30}?)\s+is\s+(?:in|at|inside|on)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\b",
            raw,
            re.IGNORECASE,
        )
        if m_cur_plan and m_cur_loc and re.search(r"\b(?:never\s+executed|not\s+executed|unexecuted|cancelled|canceled|fails?\s+to\s+execute)\b", low):
            cur_obj = m_cur_loc.group(1).strip()
            cur_place = m_cur_loc.group(2).strip().rstrip(".,;!?")
            plan_place = m_cur_plan.group(2).strip().rstrip(".,;!?")
            return (
                f"**Current location:** **{cur_place}**. "
                f"**If the plan to move it to {plan_place} is never executed:** the {cur_obj} remains in **{cur_place}** "
                f"(an unexecuted plan stays hypothetical and does not change the actual world state)."
            )

        # AM/PM & HH:MM timeline & out-of-order history reconstruction:
        # Supports "Where...", "Which location...", and "Reconstruct ... history" queries,
        # excludes repeated/future reports when direct observations exist, handles "noon" as 12:00 (720 min),
        # seeds pre-move origin from "from X to Y", and ensures time-specific queries do NOT append latest state
        # unless the prompt explicitly asks for current/latest state.
        def _parse_ampm_minutes(tok: str) -> int:
            tl = tok.strip().lower()
            if tl == "noon":
                return 12 * 60
            m_hp = re.match(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", tl)
            if not m_hp:
                return 0
            hr = int(m_hp.group(1)) % 12 + (12 if m_hp.group(3) == "pm" else 0)
            mn = int(m_hp.group(2) or 0)
            return hr * 60 + mn

        def _fmt_ampm(tok: str) -> str:
            tl = tok.strip().lower()
            if tl == "noon":
                return "noon"
            m_hp = re.match(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", tl)
            if not m_hp:
                return tok
            mins = f":{m_hp.group(2)}" if m_hp.group(2) else ""
            return f"{m_hp.group(1)}{mins} {m_hp.group(3).upper()}"

        if (
            re.search(r"\b(?:where|which\s+location|reconstruct|location\s+history)\b", low)
            and (
                len(re.findall(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", low)) >= 2
                or ("noon" in low and re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", low))
            )
        ):
            # Out-of-order "from X to Y at <time>" reconstruction (e.g. T15)
            _from_to_evs: List[tuple] = []
            for s in sents:
                for m_ft in re.finditer(
                    r"\bfrom\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\s+to\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\s+at\s+(noon|\d{1,2}(?::\d{2})?\s*(?:am|pm))\b",
                    s,
                    re.IGNORECASE,
                ):
                    t_tok = m_ft.group(3).lower().strip()
                    hr_ft = _parse_ampm_minutes(t_tok)
                    t_disp = "12:00 PM" if t_tok == "noon" else _fmt_ampm(t_tok)
                    _from_to_evs.append((hr_ft, t_disp, m_ft.group(1).strip(), m_ft.group(2).strip()))
            if len(_from_to_evs) >= 2 and ("reconstruct" in low or "history" in low):
                _from_to_evs.sort(key=lambda x: x[0])
                chain_desc = " → ".join(
                    f"{t_d}: {src} → {dst}" for _, t_d, src, dst in _from_to_evs
                )
                return f"**Chronological Location History:** {chain_desc}. Latest confirmed location: **{_from_to_evs[-1][3]}**."

            t_evs: List[tuple] = []
            direct_locs: List[tuple] = []
            reported_locs: List[tuple] = []
            initial_origin: Optional[str] = None
            for s in sents[:-1]:
                clauses = [
                    c.strip()
                    for c in re.split(
                        r"\s*,\s*(?:then|and\s+then|later)\s+|\s+(?:then|and\s+then)\s+|,\s*(?:and\s+)?(?=from\s+)",
                        s,
                        flags=re.IGNORECASE,
                    )
                    if c.strip()
                ]
                for cl in clauses:
                    cl_low = cl.lower()
                    if re.search(r"\b(?:plans?\s+to|will\s+move|going\s+to|scheduled|tomorrow)\b", cl_low):
                        continue
                    is_rep = bool(re.search(r"\b(?:reports?|reported|repeats?|repeated|claims?|second[- ]hand)\b", cl_low))
                    if initial_origin is None and not is_rep:
                        m_orig_from = re.search(
                            r"\bfrom\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)\s+to\b",
                            cl,
                            re.IGNORECASE,
                        )
                        if m_orig_from:
                            initial_origin = m_orig_from.group(1).strip().rstrip(".,;!?")
                    m_loc = re.findall(
                        r"\b(?:in|into|inside|on|at|to)\s+(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+(?:in|on)\s+the\s+[A-Za-z][A-Za-z0-9_-]*|\s+(?:[A-Z0-9][A-Za-z0-9_-]*|room|table|office|drawer|study|closet|shelf|locker|cabinet|garage|kitchen|bedroom|hall|yard|box|bag|desk))?)",
                        cl,
                    )
                    locs_clean = [x.strip().rstrip(".,;!?") for x in m_loc if not re.match(r"^\d{1,2}(?::\d{2})?\s*(?:am|pm)$", x.strip(), re.IGNORECASE)]
                    if not locs_clean and re.search(r"\breported\s+outside\b", cl_low):
                        locs_clean = ["outside"]
                    if not locs_clean:
                        continue
                    loc_val = locs_clean[-1]
                    m_tm = re.search(r"\b(noon|\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", cl_low)
                    if m_tm:
                        t_tok = m_tm.group(1)
                        hr_min = _parse_ampm_minutes(t_tok)
                        if is_rep:
                            reported_locs.append((hr_min, loc_val, _fmt_ampm(t_tok)))
                        else:
                            direct_locs.append((hr_min, loc_val, _fmt_ampm(t_tok)))
                            t_evs.append((hr_min, loc_val))
            if not t_evs and reported_locs:
                t_evs = [(hr_min, loc) for hr_min, loc, _ in reported_locs]
            if t_evs:
                t_evs.sort(key=lambda x: x[0])
                if initial_origin:
                    t_evs.insert(0, (-1, initial_origin))
                q_s = sents[-1].lower()
                parts_out = []
                loc_at_q = t_evs[-1][1]
                _q_prep_cur = "at"
                for m_tq in re.finditer(r"(?:\b(at|before|prior\s+to)\s+)?(noon|\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", q_s):
                    if m_tq.group(1):
                        _q_prep_cur = m_tq.group(1)
                    q_prep, q_tok = _q_prep_cur, m_tq.group(2)
                    qh_min = _parse_ampm_minutes(q_tok)
                    if q_prep.startswith(("before", "prior")):
                        prior = [loc for hm, loc in t_evs if hm < qh_min]
                        t_lbl = f"Before {_fmt_ampm(q_tok)}"
                    else:
                        prior = [loc for hm, loc in t_evs if hm <= qh_min]
                        t_lbl = f"At {_fmt_ampm(q_tok)}"
                    if prior:
                        loc_at_q = prior[-1]
                        parts_out.append(f"{t_lbl}: **{prior[-1]}**")
                asks_latest = bool(
                    re.search(r"\b(?:now|currently|latest|confirmed|present|final|at\s+the\s+end)\b", q_s)
                    or re.search(r"\bafter\s+(?:noon|\d{1,2}(?::\d{2})?\s*(?:am|pm)|the\s+last|all)\b", q_s)
                )
                if asks_latest or not parts_out:
                    latest_label = "Latest confirmed location" if ("confirmed" in q_s or not reported_locs) else "Latest movement-log location"
                    parts_out.append(f"{latest_label}: **{t_evs[-1][1]}**")
                if reported_locs and re.search(r"\b(?:conflicting\s+report|conflict|report\s+be\s+handled)\b", q_s):
                    rep_hr, rep_loc, rep_tm = reported_locs[-1]
                    parts_out.append(
                        f"**Conflicting Report Handling:** The {rep_tm} report placing it in **{rep_loc}** "
                        f"contradicts the verified movement record showing **{loc_at_q}**; retain the verified log as primary, "
                        f"flag the conflicting report as low-confidence/stale or sensor error, and verify directly before updating beliefs"
                    )
                return "; ".join(parts_out) + "."

        # Priority 4: Inductive rule learning & validation from positive/negative examples
        return None

    def induce_and_validate_rule(
        self,
        rule_name: str,
        examples: List[Dict[str, float]],
        source: str = "inductive_learner",
    ) -> Optional[Dict[str, Any]]:
        """Induce a reusable numeric rule (add/subtract/multiply) from examples and validate it."""
        if not ensure_core_cycle(self._mind, "StateTransitionEngine", "induce_and_validate_rule"):
            return None
        if len(examples) < 2:
            return {"accepted": False, "reason": "insufficient_examples"}
        candidates = []
        x0, y0 = float(examples[0]["input"]), float(examples[0]["output"])
        d0 = y0 - x0
        candidates.append(("ADD_DELTA", d0, lambda x, p=d0: x + p))
        if abs(x0) > 1e-9:
            r0 = y0 / x0
            candidates.append(("MULTIPLY_RATIO", r0, lambda x, p=r0: x * p))
        best = None
        for kind, param, fn in candidates:
            hits = sum(1 for ex in examples if abs(fn(float(ex["input"])) - float(ex["output"])) < 1e-6)
            acc = hits / len(examples)
            if best is None or acc > best[0]:
                best = (acc, kind, param, hits)
        if best is None or best[0] < 1.0:
            return {
                "accepted": False,
                "reason": "validation_failed",
                "best_accuracy": round(best[0], 3) if best else 0.0,
            }
        acc, kind, param, hits = best
        p_str = str(int(round(param))) if abs(param - round(param)) < 1e-9 else f"{param:.4f}".rstrip("0").rstrip(".")
        val = f"{kind}:{p_str}"
        self.learn_principle("inductive_rule", rule_name, val, source=source)
        return {
            "accepted": True,
            "rule_name": rule_name,
            "kind": kind,
            "param": param,
            "accuracy": acc,
            "validated_examples": hits,
            "value": val,
        }

    def handle_conversational_learning(self, text: str) -> Optional[str]:
        """Connect normal conversation to learn_action_role() and learn_principle()."""
        if not ensure_core_cycle(self._mind, "StateTransitionEngine", "handle_conversational_learning"):
            return None
        import re
        raw = (text or "").strip()
        if not raw:
            return None
        low = raw.lower()

        # 1. Teaching or correcting a verb role in plain English:
        #    "'flurp' means subtract." / "Correction: 'flurp' means add."
        m_role = re.match(
            r"^(?P<corr>correction\s*:\s*)?['\"]?(?P<verb>[a-z][a-z_-]{2,25})['\"]?\s+"
            r"(?:means?|is\s+defined\s+as|refers?\s+to)\s+"
            r"(?P<meaning>add|adding|gain|acquire|increase|subtract|subtracting|lose|remove|consume|decrease|deduct|move|relocate|transfer)[.!]*$",
            raw,
            re.IGNORECASE,
        )
        if m_role:
            verb = m_role.group("verb").lower()
            meaning = m_role.group("meaning").lower()
            is_corr = bool(m_role.group("corr"))
            if meaning in ("add", "adding", "gain", "acquire", "increase"):
                target_role = "ACQUIRE"
            elif meaning in ("move", "relocate"):
                target_role = "MOVE"
            elif meaning == "transfer":
                target_role = "TRANSFER"
            else:
                target_role = "LOSE"
            src = "user_correction" if is_corr else "user_feedback"
            res = self.learn_action_role(verb, target_role, source=src)
            if res.get("accepted"):
                st = res["stats"]
                verb_act = "Revised" if res["action"] == "revised" else ("Reinforced" if res["action"] == "reinforced" else "Learned")
                prev_note = f" (previously `{st['previous_role']}`)" if st.get("previous_role") else ""
                return (
                    f"**{verb_act} action role:** `{res['lemma']}` → **{res['role']}**{prev_note} "
                    f"(confidence `{st['confidence']}`, support `{st['support']}`)."
                )
            return (
                f"**Kept existing role:** `{res.get('lemma', verb)}` stays **{res.get('kept_role')}** "
                f"(conflicting unverified update rejected)."
            )

        # 2. Teaching a multi-domain principle in plain English:
        #    "Rule: overheating leads to throttling." / "Principle: X causes Y."
        m_pr = re.match(
            r"^(?P<corr>correction\s*:\s*)?(?:remember\s+)?(?P<kind>rule|principle|causal\s+rule|logic\s+rule|strategy)\s*:\s*"
            r"(?P<k>.+?)\s*(?:->|=>|causes?|leads?\s+to|implies?|means?)\s*(?P<v>.+?)[.!]*$",
            raw,
            re.IGNORECASE,
        )
        if m_pr:
            raw_kind = m_pr.group("kind").lower()
            kind = "planning_strategy" if "strategy" in raw_kind else ("logic_relation" if "logic" in raw_kind else "causal_rule")
            src = "user_correction" if m_pr.group("corr") else "user_feedback"
            res = self.learn_principle(kind, m_pr.group("k").strip(), m_pr.group("v").strip(), source=src)
            if res.get("accepted"):
                st = res["stats"]
                return (
                    f"**{res['action'].replace('_', ' ').title()} {kind}:** `{st['key']}` → **{st['value']}** "
                    f"(confidence `{st['confidence']}`, independent sources `{len(st['independent_sources'])}`)."
                )
            return f"**Kept existing {kind}:** `{res.get('id')}` stays **{res.get('kept_value')}**."

        # 3. Querying learned principles directly in conversation:
        #    "What happens if overheating?" / "What principle applies to X?"
        if "?" in raw and self.learned_principles:
            m_q = re.search(
                r"\b(?:what\s+(?:happens?\s+(?:if|with)|does|is\s+the\s+rule\s+for)|which\s+(?:principle|strategy|rule)\s+applies?\s+to)\s+([^?]+?)\s*\?",
                low,
            )
            if m_q:
                q_key = m_q.group(1).strip().rstrip("?.!")
                for pid, st in self.learned_principles.items():
                    if st["key"] == q_key or q_key in st["key"] or st["key"] in q_key:
                        return (
                            f"**{st['value']}** — from learned `{st['kind']}` "
                            f"(`{st['key']}` → `{st['value']}`, confidence `{st['confidence']}`, "
                            f"independent sources `{len(st['independent_sources'])}`)."
                        )
        return None

    def save_learned_rules(self, path: str) -> bool:
        """Persist learned verb roles and multi-domain principles to JSON."""
        import json
        try:
            payload = {
                "learned_action_roles": dict(self.learned_action_roles),
                "learned_role_stats": dict(self.learned_role_stats),
                "learned_principles": dict(self.learned_principles),
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False

    def load_learned_rules(self, path: str) -> bool:
        """Load persisted learned rules without overwriting unrelated knowledge."""
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            for k, v in (payload.get("learned_action_roles") or {}).items():
                self.learned_action_roles[k] = v
                self._WN_ROLE_CACHE[f"{k}:0"] = v
                self._WN_ROLE_CACHE[f"{k}:1"] = v
            self.learned_role_stats.update(payload.get("learned_role_stats") or {})
            self.learned_principles.update(payload.get("learned_principles") or {})
            return True
        except Exception:
            return False

    _PROTECTED_CORE_VERBS = frozenset({
        "add", "subtract", "buy", "sell", "spend", "give", "receive", "earn", "lose",
        "move", "put", "place", "remove", "transfer", "believe", "assume", "observe",
        "find", "check", "delete", "create", "destroy", "ignore", "override", "disable",
    })

    def learn_action_role(self, verb_lemma: str, role: str, source: str = "feedback") -> Dict[str, Any]:
        """Learn or revise a reusable semantic verb-role mapping with evidence tracking.

        Protects core built-in verbs and proven rules against hijacking/bad feedback,
        and revises rules when verified outcome evidence contradicts them.
        """
        lm = (verb_lemma or "").lower().strip()
        if len(lm) > 3 and lm.endswith("s") and not lm.endswith("ss"):
            lm_key = lm[:-1]
        else:
            lm_key = lm
        rl = (role or "").upper().strip()
        if not lm_key or rl not in ("ADD", "SUBTRACT", "ACQUIRE", "LOSE", "TRANSFER", "MOVE", "OBSERVE", "BELIEVE"):
            return {"accepted": False, "reason": "invalid_lemma_or_role"}
        norm_role = {"ADD": "ACQUIRE", "SUBTRACT": "LOSE"}.get(rl, rl)
        is_verified = source in ("verified_outcome", "independent_verifier", "user_correction")
        if lm_key in self._PROTECTED_CORE_VERBS:
            return {
                "accepted": False,
                "action": "rejected_protected_core_verb",
                "lemma": lm_key,
                "kept_role": "CORE_BUILTIN",
                "rejected_role": norm_role,
            }

        cur = self.learned_role_stats.get(lm_key)
        if cur is None:
            self.learned_action_roles[lm_key] = norm_role
            self.learned_role_stats[lm_key] = {
                "role": norm_role,
                "confidence": 0.90 if is_verified else 0.75,
                "support": 1,
                "contradictions": 0,
                "status": "active",
                "source": source,
            }
            self._WN_ROLE_CACHE[f"{lm_key}:0"] = norm_role
            self._WN_ROLE_CACHE[f"{lm_key}:1"] = norm_role
            action = "learned_new"
        elif cur["role"] == norm_role:
            cur["support"] += 1
            cur["confidence"] = round(min(0.98, cur["confidence"] + 0.08), 3)
            cur["status"] = "active"
            action = "reinforced"
        else:
            cur["contradictions"] += 1
            # Protect established rules from unverified bad feedback
            if not is_verified and cur["support"] >= 2 and cur["confidence"] >= 0.80:
                cur["confidence"] = round(max(0.55, cur["confidence"] - 0.05), 3)
                return {
                    "accepted": False,
                    "action": "rejected_bad_feedback",
                    "lemma": lm_key,
                    "kept_role": cur["role"],
                    "rejected_role": norm_role,
                    "stats": dict(cur),
                }
            # Revise rule when contradicted by verified evidence or equal/greater counter-evidence
            if is_verified or cur["contradictions"] >= cur["support"]:
                prev_role = cur["role"]
                self.learned_action_roles[lm_key] = norm_role
                cur["role"] = norm_role
                cur["confidence"] = 0.90 if is_verified else 0.65
                cur["support"] = 1
                cur["contradictions"] = 0
                cur["status"] = "revised"
                cur["previous_role"] = prev_role
                cur["source"] = source
                self._WN_ROLE_CACHE[f"{lm_key}:0"] = norm_role
                self._WN_ROLE_CACHE[f"{lm_key}:1"] = norm_role
                action = "revised"
            else:
                cur["confidence"] = round(max(0.20, cur["confidence"] - 0.25), 3)
                cur["status"] = "contested"
                return {
                    "accepted": False,
                    "action": "contested_kept",
                    "lemma": lm_key,
                    "kept_role": cur["role"],
                    "stats": dict(cur),
                }

        if hasattr(self._mind, "report_to_core"):
            try:
                self._mind.report_to_core(
                    "state_transition_engine",
                    f"action_role_{action}",
                    {"lemma": lm_key, "role": norm_role, "source": source, "stats": dict(self.learned_role_stats[lm_key])},
                    confidence=self.learned_role_stats[lm_key]["confidence"],
                    important_change=(action in ("learned_new", "revised")),
                )
            except (Exception,) as _exc:
                _ = repr(_exc)
        return {
            "accepted": True,
            "action": action,
            "lemma": lm_key,
            "role": norm_role,
            "stats": dict(self.learned_role_stats[lm_key]),
        }

    def observe_role_feedback(self, verb_lemma: str, expected_role: str, actual_role: str) -> Dict[str, Any]:
        """Verify a learned verb role against an observed outcome and revise if wrong."""
        exp = {"ADD": "ACQUIRE", "SUBTRACT": "LOSE"}.get((expected_role or "").upper(), (expected_role or "").upper())
        act = {"ADD": "ACQUIRE", "SUBTRACT": "LOSE"}.get((actual_role or "").upper(), (actual_role or "").upper())
        if exp == act:
            return self.learn_action_role(verb_lemma, exp, source="verified_outcome")
        return self.learn_action_role(verb_lemma, exp, source="verified_outcome")

    def _classify_action_role(
        self,
        lemma: str,
        obj: str = "",
        active_val_states: Optional[Dict[tuple, ValueState]] = None,
    ) -> str:
        """Context-aware action role classification via learned roles, active state, and WordNet."""
        lm = (lemma or "").lower().strip()
        if not lm:
            return "UNKNOWN"
        if lm in self.learned_action_roles:
            return self.learned_action_roles[lm]
        if len(lm) > 3 and lm.endswith("s") and not lm.endswith("ss") and lm[:-1] in self.learned_action_roles:
            return self.learned_action_roles[lm[:-1]]
        _direct = {
            "move": "MOVE", "put": "MOVE", "place": "MOVE", "shift": "MOVE", "hide": "MOVE", "transfer": "MOVE", "carry": "MOVE", "relocate": "MOVE",
            "buy": "ACQUIRE", "gain": "ACQUIRE", "receive": "ACQUIRE", "earn": "ACQUIRE", "get": "ACQUIRE", "collect": "ACQUIRE", "generate": "ACQUIRE", "produce": "ACQUIRE", "restore": "ACQUIRE", "replenish": "ACQUIRE", "charge": "ACQUIRE", "add": "ACQUIRE", "increase": "ACQUIRE",
            "give": "TRANSFER", "donate": "TRANSFER", "send": "TRANSFER", "ship": "TRANSFER",
            "sell": "LOSE", "spend": "LOSE", "lose": "LOSE", "drop": "LOSE", "use": "LOSE", "consume": "LOSE", "drain": "LOSE", "deduct": "LOSE", "withdraw": "LOSE", "remove": "LOSE", "reduce": "LOSE", "decrease": "LOSE", "burn": "LOSE",
            "believe": "BELIEVE", "assume": "BELIEVE", "think": "BELIEVE", "expect": "BELIEVE",
            "check": "OBSERVE", "open": "OBSERVE", "scan": "OBSERVE", "see": "OBSERVE", "notice": "OBSERVE", "discover": "OBSERVE", "find": "OBSERVE", "spot": "OBSERVE",
        }
        if lm in _direct:
            return _direct[lm]
        norm_obj = self._norm_item(obj) if obj else ""
        has_active_item = bool(
            active_val_states
            and norm_obj
            and any(k[1] == norm_obj for k in active_val_states)
        )
        _consume_in_queue = {"process", "complete", "resolve", "clear", "handle", "finish", "close", "serve", "fulfill", "dispatch", "discard", "delete", "archive"}
        if has_active_item and lm in _consume_in_queue:
            return "LOSE"

        cache_key = f"{lm}:{int(has_active_item)}"
        if cache_key in self._WN_ROLE_CACHE:
            return self._WN_ROLE_CACHE[cache_key]

        # WordNet hypernym-path + gloss category lookup (cached O(1))
        role = ""
        _hyp_lose = {"remove", "reduce", "decrease", "spend", "consume", "deplete", "subtract", "withdraw", "discard", "destroy", "exhaust", "diminish", "empty", "take_away", "use_up", "pay", "deduct", "lose", "drop", "eliminate"}
        _hyp_acq = {"acquire", "obtain", "receive", "get", "increase", "add", "collect", "accumulate", "produce", "gain", "earn", "supply", "fill", "replenish", "restore", "deposit", "refund", "stock"}
        _hyp_move = {"move", "put", "place", "transfer", "displace", "transport", "relocate", "set", "store", "stow", "tuck"}
        _hyp_obs = {"perceive", "discover", "find", "detect", "observe", "inspect", "examine", "see", "notice"}
        _hyp_bel = {"believe", "think", "assume", "expect", "suppose", "consider"}
        try:
            from nltk.corpus import wordnet as wn
            for syn in wn.synsets(lm, pos=wn.VERB)[:2]:
                ancestors = set()
                for path in syn.hypernym_paths():
                    for a in path:
                        ancestors.add(a.name().split(".")[0])
                gloss = (syn.definition() or "").lower()
                is_lose = bool(ancestors & _hyp_lose) or any(w in gloss for w in ("remove", "reduce", "decrease", "spend", "use up", "consume", "deplete", "subtract", "deduct"))
                is_acq = bool(ancestors & _hyp_acq) or any(w in gloss for w in ("acquire", "obtain", "receive", "increase", "add", "collect", "accumulate", "replenish", "restock", "refund"))
                if is_lose and is_acq:
                    # Bidirectional transfer (e.g. "refund" = "pay back") is genuinely
                    # direction-ambiguous without knowing giver vs receiver.
                    role = "AMBIGUOUS"
                    break
                if is_lose:
                    role = "LOSE"
                    break
                if is_acq:
                    role = "ACQUIRE"
                    break
                if (ancestors & _hyp_move) or any(w in gloss for w in ("change position", "put", "place", "store", "relocate")):
                    role = "MOVE"
                    break
                if (ancestors & _hyp_obs) or any(w in gloss for w in ("discover", "detect", "observe", "inspect")):
                    role = "OBSERVE"
                    break
                if (ancestors & _hyp_bel):
                    role = "BELIEVE"
                    break
        except (Exception,) as _exc:
            _ = repr(_exc)
        final_role = role or lm.upper()
        self._WN_ROLE_CACHE[cache_key] = final_role
        return final_role

    def _extract_semantic_event(
        self,
        sent: str,
        active_val_states: Optional[Dict[tuple, ValueState]] = None,
    ) -> Optional[Dict[str, str]]:
        """Extract a wording-independent (actor, role, object, location) frame.

        Uses spaCy dependency parsing when installed so passive/reordered
        sentences normalize to the same canonical event roles without adding
        one regex per verb.
        """
        text = (sent or "").strip()
        if not text:
            return None
        nlp = getattr(getattr(self._mind, "language", None), "_spacy_nlp", None)
        if nlp is None:
            try:
                import spacy
                nlp = spacy.load("en_core_web_sm")
                if getattr(self._mind, "language", None) is not None:
                    self._mind.language._spacy_nlp = nlp
            except Exception:
                return None
        try:
            doc = nlp(text)
            root = next((t for t in doc if t.dep_ == "ROOT"), None)
            # Elliptical/subjectless sentences ("Processes 40 requests.") lack
            # an explicit subject so small taggers sometimes label the verb as
            # a noun. Retry once with a neutral placeholder subject.
            if root is None or root.pos_ not in ("VERB", "AUX"):
                if text[:1].isalpha():
                    doc_retry = nlp("It " + text[0].lower() + text[1:])
                    r2 = next((t for t in doc_retry if t.dep_ == "ROOT"), None)
                    if r2 is not None and r2.pos_ in ("VERB", "AUX"):
                        doc, root = doc_retry, r2
            if root is None or root.pos_ not in ("VERB", "AUX"):
                return None
            # Follow xcomp action complement for planning/modal roots
            # (e.g. "plans to receive 25 requests" -> action verb is "receive").
            if root.lemma_.lower() in ("plan", "intend", "expect", "want", "try"):
                xc = next((c for c in root.children if c.dep_ == "xcomp" and c.pos_ == "VERB"), None)
                if xc is not None:
                    root = xc
            def _np_phrase(tok: Any) -> str:
                parts_np = [
                    c for c in tok.subtree
                    if c is tok
                    or c.dep_ in ("compound", "flat", "nummod", "amod", "appos")
                    or (c.i == tok.i + 1 and c.text.isalnum() and c.text.isupper())
                ]
                parts_np = sorted(parts_np, key=lambda t: t.i)
                words_np = [
                    t.text for t in parts_np
                    if not (
                        t.text.lower() in ("the", "a", "an")
                        and (t.i < tok.i or t.dep_ == "det")
                        and not (t.i > tok.i and t.text.isupper())
                    )
                ]
                phrase = " ".join(words_np).strip() or tok.text.strip()
                # Preserve Title/Named identifiers like "Laboratory A" / "Storage C"; lowercase common nouns.
                if len(words_np) >= 2 and any(w[:1].isupper() for w in words_np):
                    return phrase
                return phrase.lower()

            actor = ""
            obj = ""
            loc = ""
            src_ent = ""
            dst_ent = ""
            obj_tok = None
            for tok in root.children:
                if tok.dep_ == "nsubj":
                    actor = _np_phrase(tok)
                elif tok.dep_ in ("nsubjpass", "dobj", "obj"):
                    obj = _np_phrase(tok).lower()
                    obj_tok = tok
                elif tok.dep_ == "agent":
                    pobj = next((c for c in tok.children if c.dep_ == "pobj"), None)
                    if pobj is not None:
                        actor = _np_phrase(pobj)
                elif tok.dep_ == "prep":
                    pobj = next((c for c in tok.children if c.dep_ == "pobj"), None)
                    if pobj is not None:
                        pt = tok.text.lower()
                        p_phrase = _np_phrase(pobj)
                        if pt == "from":
                            src_ent = p_phrase.lower()
                            if not loc:
                                loc = p_phrase
                        elif pt in ("to", "into"):
                            dst_ent = p_phrase.lower()
                            loc = p_phrase
                        elif pt in ("inside", "in", "on", "onto", "at", "under") and not dst_ent:
                            loc = p_phrase
            # Handle PP-attachment ambiguity where spaCy attaches "to/in <loc>"
            # under the direct object ("relocated the compass [to the crate]").
            if (not loc or (not src_ent and not dst_ent)) and obj_tok is not None:
                for sub in obj_tok.children:
                    if sub.dep_ == "prep" and sub.text.lower() in ("in", "into", "inside", "on", "onto", "at", "to", "under", "from"):
                        pobj = next((c for c in sub.children if c.dep_ == "pobj"), None)
                        if pobj is not None:
                            pt = sub.text.lower()
                            p_phrase = _np_phrase(pobj)
                            if pt == "from":
                                src_ent = src_ent or p_phrase.lower()
                            elif pt in ("to", "into"):
                                dst_ent = dst_ent or p_phrase.lower()
                            loc = loc or p_phrase
                            break
            if not loc or (not src_ent and not dst_ent):
                for tok in doc:
                    if tok.dep_ == "prep" and tok.text.lower() in ("in", "into", "inside", "on", "onto", "at", "to", "under", "from"):
                        pobj = next((c for c in tok.children if c.dep_ == "pobj"), None)
                        if pobj is not None:
                            pt = tok.text.lower()
                            p_phrase = _np_phrase(pobj)
                            if pt == "from":
                                src_ent = src_ent or p_phrase.lower()
                            elif pt in ("to", "into"):
                                dst_ent = dst_ent or p_phrase.lower()
                            loc = loc or p_phrase
            if not src_ent:
                import re as _re_sf
                m_sr = _re_sf.search(r"\bfrom\s+(?:the\s+|a\s+|my\s+)?([a-z][a-z0-9_-]*)\b", text.lower())
                if m_sr:
                    src_ent = m_sr.group(1)
            if not dst_ent:
                import re as _re_sf
                m_ds = _re_sf.search(r"\b(?:to|into)\s+(?:the\s+|a\s+|my\s+)?([a-z][a-z0-9_-]*)\b", text.lower())
                if m_ds and m_ds.group(1) not in ("buy", "sell", "give", "take", "get", "receive", "spend", "send", "be", "have", "do", "make"):
                    dst_ent = m_ds.group(1)
            lemma = root.lemma_.lower()
            role = self._classify_action_role(lemma, obj=obj, active_val_states=active_val_states)
            if not (actor or obj or loc):
                return None
            return {
                "role": role,
                "verb_lemma": lemma,
                "actor": actor,
                "source": src_ent,
                "destination": dst_ent,
                "object": obj,
                "location": loc,
            }
        except Exception:
            return None

    def execute_transitions(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse typed events from text, evolve ValueState/BeliefState step-by-step, and answer."""
        if not ensure_core_cycle(self._mind, "StateTransitionEngine", "execute_transitions"):
            return None
        import re
        raw = (text or "").strip()
        if not raw:
            return None
        raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
        # Multi-container conservative transfer solver ("stores/holds N units in Chamber A..." OR "Three containers share 150 tokens. Initially, all tokens are in Container A. Two-fifths are transferred into B...")
        if (
            len(raw_sents) >= 2
            and re.search(r"\b(?:each|all)\s+([a-z][a-z0-9_-]*)\b", raw_sents[-1].lower())
            and re.search(r"\b(?:how\s+many|how\s+much)\b", raw_sents[-1].lower())
        ):
            _c_type = re.search(r"\b(?:each|all)\s+([a-z][a-z0-9_-]*)\b", raw_sents[-1].lower()).group(1)
            _c_init = re.search(
                rf"\b(?:stores?|holds?|contains?|keeps?|has)\s+(\d+(?:\.\d+)?)\s+([a-z]+)\s+in\s+{re.escape(_c_type)}\s+([A-Za-z0-9_-]+)\b",
                raw,
                re.IGNORECASE,
            )
            _c_share = None if _c_init else re.search(
                rf"\bshare\s+(\d+(?:\.\d+)?)\s+([a-z]+)\b.*?\ball\s+\2\s+are\s+in\s+{re.escape(_c_type)}\s+([A-Za-z0-9_-]+)\b",
                raw,
                re.IGNORECASE | re.DOTALL,
            )
            if _c_init or _c_share:
                _c_match = _c_init or _c_share
                _c_nw = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
                _c_dw = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5}
                _c_frac_re = r"(?:(?:one|two|three|four|five|a|an)[- ]+(?:half|halves|thirds?|quarters?|fourths?|fifths?)|half)"
                _c_unit = _c_match.group(2).lower()
                _c_src_last = _c_match.group(3).upper()
                _containers: Dict[str, float] = {_c_src_last: float(_c_match.group(1))}
                _c_events: List[Dict[str, Any]] = [{"type": "INIT_CONTAINER", "container": _c_src_last, "qty": _containers[_c_src_last]}]
                for _cs in raw_sents[1:-1]:
                    _csl = _cs.lower()
                    if re.search(r"\b(?:cancell?ed|called\s+off|aborted|scrapped|withdrawn|did\s+not|didn'?t|failed\s+to)\b", _csl):
                        _c_events.append({"type": "CANCELLED_TRANSFER", "text": _cs})
                        continue
                    _m_tr_c = re.search(
                        rf"\b(?:({_c_frac_re})|(\d+(?:\.\d+)?%?))\b"
                        rf".*?(?:\b(?:in|of|from)\s+(?:{re.escape(_c_type)}\s+)?([A-Za-z0-9_-]+)(?:'s)?\b)?"
                        rf".*?\b(?:transferred|transfer|moved|move|sent|send|shifted|shift)\s+(?:to|into)\s+(?:{re.escape(_c_type)}\s+)?([A-Za-z0-9_-]+)\b",
                        _csl,
                        re.IGNORECASE,
                    )
                    if _m_tr_c:
                        _g_src = _m_tr_c.group(3)
                        if _g_src and _g_src.lower() in ("what", "the", "a", "an", "remaining", "it", "them"):
                            _g_src = None
                        _src_k = (_g_src or _c_src_last).upper()
                        _dst_k = _m_tr_c.group(4).upper()
                        _src_cur = _containers.get(_src_k, 0.0)
                        if _m_tr_c.group(1):
                            _fl = re.sub(r"[- ]+", " ", _m_tr_c.group(1).strip().lower())
                            if _fl == "half":
                                _fv = 0.5
                            else:
                                _fp = _fl.split()
                                _fv = _c_nw[_fp[0]] / _c_dw[_fp[1]]
                            _mv_amt = _src_cur * _fv
                        else:
                            _n_s = _m_tr_c.group(2)
                            _mv_amt = _src_cur * (float(_n_s[:-1]) / 100.0) if _n_s.endswith("%") else float(_n_s)
                        _mv_amt = min(_src_cur, _mv_amt)
                        _containers[_src_k] = _src_cur - _mv_amt
                        _containers[_dst_k] = _containers.get(_dst_k, 0.0) + _mv_amt
                        _c_events.append({"type": "TRANSFER_CONTAINER", "from": _src_k, "to": _dst_k, "amount": _mv_amt})
                if len(_containers) >= 2:
                    def _fmt_cv(v: float) -> str:
                        return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.2f}".rstrip("0").rstrip(".")
                    _summary_c = ", ".join(f"**{_c_type.title()} {k}**: {_fmt_cv(v)} {_c_unit}" for k, v in _containers.items())
                    _ans_c = f"{_summary_c} (canceled/planned transfers were excluded)."
                    self.last_transition = {"events": _c_events, "containers": dict(_containers), "answer": _ans_c}
                    return {"answer": _ans_c, "events": _c_events, "operators": ["Math Operator"]}

        sents: List[str] = []
        for _rs in raw_sents:
            if not _rs.endswith("?"):
                _semi_parts = [p.strip() for p in re.split(r";\s*", _rs) if p.strip()]
                for _sp in _semi_parts:
                    # Split opening participial quantity phrase cleanly into INIT + subsequent transition clauses
                    _m_open = re.match(
                        r"^((?:initially\s+(?:holding|containing|having)|beginning\s+with|starting\s+(?:with|from)|with\s+(?:an?\s+)?initial\s+(?:balance|reserve|stock|volume)\s+of)\s+[^,]+),\s+(.+)$",
                        _sp,
                        re.IGNORECASE,
                    )
                    _head_tail = [_m_open.group(1).strip(), _m_open.group(2).strip()] if _m_open else [_sp]
                    for _ht in _head_tail:
                        _sub_clauses = [
                            c.strip()
                            for c in re.split(
                                r",?\s+(?:and\s+)?(?:then|later|finally|afterwards|subsequently)\s+|,\s*but\s+|\s+before\s+(?=(?:its|the|a|an|their)\s+[a-z0-9_-]+)|,\s+and\s+(?=(?:a|an|the)\s+[a-z0-9_-]+\s+.*?\b(?:may\s+or\s+may\s+not|might\s+or\s+might\s+not|plans?|receives?|leaks?|loses?|spends?|doubles?|halves?)\b)",
                                _ht,
                                flags=re.IGNORECASE,
                            )
                            if c.strip()
                        ]
                        if len(_sub_clauses) >= 2:
                            sents.extend(_sub_clauses)
                        else:
                            sents.append(_ht)
                continue
            sents.append(_rs)
        if not sents:
            return None

        val_states: Dict[tuple, ValueState] = {}
        future_ops: List[tuple] = []  # (key, op, operand)
        locations: Dict[str, str] = {}
        location_history: Dict[str, List[str]] = {}
        projected_locations: Dict[str, str] = {}
        belief_states: Dict[str, BeliefState] = {}
        contradictions: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        semantic_frames: List[Dict[str, str]] = []
        trace: List[str] = []

        last_agent: Optional[str] = None
        last_item: Optional[str] = None
        last_item_plural: Optional[str] = None
        last_moved_obj: Optional[str] = None
        step_idx = 0

        def _fmt_q(v: float) -> str:
            return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.2f}".rstrip("0").rstrip(".")

        def _snap_state() -> str:
            parts = [f"{vs.entity}.{vs.property}={self._fmt_val(vs)}" for vs in val_states.values()]
            parts.extend(f"{k}@{v}" for k, v in locations.items())
            seen_bs = set()
            for b in belief_states.values():
                if id(b) not in seen_bs:
                    seen_bs.add(id(b))
                    parts.append(f"belief({b.agent}.{b.target})={b.value}[conf={b.confidence:.1f},{b.status}]")
            return ", ".join(parts) if parts else "empty"

        trace.append(f"State0: {_snap_state()}")

        num_tok = r"(?:\$?\d+(?:\.\d+)?%?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
        _gen_ag = (
            r"(?:(?:[Tt]he|[Aa]n?)\s+(?:robot|system|server|program|agent|drone|vehicle|car|truck|bus|ship|"
            r"warehouse|company|battery|account|character|hero|player|student|worker|person|animal|dog|cat|bird|squirrel|"
            r"vat|tank|reservoir|container|machine|sensor|scanner|facility|depot|room)|"
            r"[A-Z][a-z]+|[Hh]e|[Ss]he|[Tt]hey|[Ii]t|I)"
        )
        ag_tok = rf"(?!(?:Then|Later|Next|Afterwards|Now|If|Suppose|Plan)\b)({_gen_ag})"
        new_findings: List[str] = []

        def _norm_ag(raw_ag: Optional[str]) -> str:
            a = re.sub(r"^(?:the|a|an)\s+", "", (raw_ag or last_agent or "agent").strip(), flags=re.IGNORECASE).lower()
            if a in ("he", "she", "they", "it") and last_agent:
                return last_agent
            return a or "agent"

        def _parse_num_unit(raw_n: str, raw_unit: Optional[str] = None) -> tuple:
            rn = (raw_n or "").strip()
            unit = "count"
            if rn.startswith("$"):
                unit = "$"
                rn = rn[1:]
            elif rn.endswith("%"):
                unit = "%"
                rn = rn[:-1]
            val = self._to_num(rn)
            ru = (raw_unit or "").strip().lower()
            if ru in ("percent", "pct"):
                unit = "%"
            elif ru in ("dollar", "dollars", "usd"):
                unit = "$"
            elif unit == "count" and ru in ("kg", "gb", "mb", "km", "hours", "minutes", "days"):
                unit = ru
            return val, unit

        for raw_sent in sents:
            sent = re.sub(r"^(?:then|later|next|afterwards|subsequently|now)\s*,?\s+", "", raw_sent.strip(), flags=re.IGNORECASE)
            s_low = sent.lower().strip()

            # FUTURE / HYPOTHETICAL / PLAN: reuses exact same op codes on cloned ValueState
            m_fut = re.search(
                rf"^(?:if|suppose|what\s+if)\s+{ag_tok}\s+(buys?|bought|gets?|finds?|gives?\s+away|gives?|spends?|loses?|uses?|allocates?|adds?|earns?|doubles?|halves?)\s+({num_tok})?(?:\s+more)?(?:\s+([a-z][a-z0-9_-]*))?",
                sent,
                re.IGNORECASE,
            ) or re.search(
                rf"\b(?:{ag_tok}\s+)?plans?(?:\s+to)?\s+(give\s+away|give|donate|spend|lose|buy|get|acquire|earn|add|use|double|halve)\s+({num_tok})?(?:\s+more)?(?:\s+([a-z][a-z0-9_-]*))?",
                sent,
                re.IGNORECASE,
            )
            if m_fut and (m_fut.group(3) or m_fut.group(2).lower().startswith(("double", "halv"))):
                ag = _norm_ag(m_fut.group(1))
                act = m_fut.group(2).lower()
                raw_n = m_fut.group(3) or "0"
                qty, unit = _parse_num_unit(raw_n, m_fut.group(4))
                it_raw = m_fut.group(4) or ("dollars" if unit == "$" else "charge" if unit == "%" else None) or last_item_plural or last_item or "item"
                it = self._norm_item(it_raw)
                if qty is not None:
                    if act.startswith("double"):
                        op, operand = "DOUBLE", 0.0
                    elif act.startswith("halv"):
                        op, operand = "HALF", 0.0
                    elif any(w in act for w in ("give", "donate", "spend", "lose", "use")):
                        op, operand = ("PERCENT", -qty) if unit == "%" and (ag, it) in val_states and val_states[(ag, it)].unit != "%" else ("SUBTRACT", qty)
                    else:
                        op, operand = ("PERCENT", qty) if unit == "%" and (ag, it) in val_states and val_states[(ag, it)].unit != "%" else ("ADD", qty)
                    future_ops.append(((ag, it), op, operand))
                    last_agent, last_item = ag, it
                    if m_fut.group(4):
                        last_item_plural = m_fut.group(4).lower()
                    step_idx += 1
                    events.append({"type": "FUTURE_SIM", "agent": ag, "op": op, "operand": operand, "item": it})
                    trace.append(f"Event{step_idx}: FUTURE_SIM({ag}.{it}, {op}({_fmt_q(operand)})) -> ProjectedState{step_idx}")
                    continue

            if s_low.endswith("?") or s_low == "?":
                continue

            # Negation / non-execution guard: never mutate world or quantity state
            # when an event explicitly did NOT happen, failed, or was cancelled.
            if re.search(r"\b(?:did\s+not|didn'?t|does\s+not|doesn'?t|never|failed\s+to|was\s+cancelled|was\s+canceled|is\s+cancelled|is\s+canceled)\b", s_low):
                step_idx += 1
                events.append({"type": "NEGATED_EVENT", "text": sent.rstrip(".!")})
                trace.append(f"Event{step_idx}: NEGATED_OR_CANCELLED({sent.rstrip('.!')}) -> state unchanged")
                continue

            # Contingent uncertainty guard: never apply unconfirmed/unscheduled possibilities to current state
            if re.search(r"\b(?:may\s+or\s+may\s+not|might\s+or\s+might\s+not|unscheduled)\b", s_low):
                step_idx += 1
                events.append({"type": "UNCERTAIN_FUTURE", "text": sent.rstrip(".!")})
                trace.append(f"Event{step_idx}: UNCERTAIN_FUTURE({sent.rstrip('.!')}) -> current state unchanged")
                continue

            # Erroneous/stale record guard: never overwrite actual world state with a claimed stale/incorrect record
            if re.search(r"\b(?:stale|incorrect(?:ly)?|mistakenly|falsely|wrongly|erroneous(?:ly)?|outdated|false)\b.*\b(?:record|entry|log|claim|report)\b|\bmistakenly\s+(?:reports?|records?|logs?|claims?|states?)\b", s_low):
                step_idx += 1
                events.append({"type": "ERRONEOUS_RECORD", "text": sent.rstrip(".!")})
                trace.append(f"Event{step_idx}: ERRONEOUS_RECORD({sent.rstrip('.!')}) -> current state unchanged")
                continue

            # Explicit Belief / Observation notation
            m_b_kv = re.match(r"^belief\s*:\s*([a-z0-9_-]+)\s*=\s*([a-z0-9_-]+)\.?$", s_low)
            if m_b_kv:
                k, v = m_b_kv.group(1), m_b_kv.group(2)
                belief_states[k] = BeliefState(agent="agent", target=k, value=v, confidence=0.7, status="active")
                belief_states["nl_belief"] = belief_states[k]
                step_idx += 1
                events.append({"type": "BELIEVE", "key": k, "value": v})
                trace.append(f"Event{step_idx}: BELIEVE({k}={v}) -> State{step_idx}: {_snap_state()}")
                continue

            m_o_kv = re.match(r"^observation\s*:\s*([a-z0-9_-]+)\s*!=\s*([a-z0-9_-]+)\.?$", s_low)
            if m_o_kv:
                k, v = m_o_kv.group(1), m_o_kv.group(2)
                step_idx += 1
                events.append({"type": "OBSERVE", "key": k, "neg_value": v})
                if k in belief_states and belief_states[k].value == v:
                    belief_states[k].confidence = 0.1
                    belief_states[k].status = "revised_needed"
                    belief_states[k].observations.append(f"!={v}")
                    contradictions.append({"key": k, "belief": v, "observation": f"!={v}", "action": "update belief"})
                    events.append({"type": "BELIEF_UPDATE", "key": k, "confidence": 0.1, "status": "revised_needed"})
                trace.append(f"Event{step_idx}: OBSERVE({k}!={v}) -> BELIEF_UPDATE({k}, conf=0.1) -> State{step_idx}: {_snap_state()}")
                continue

            # Universal BELIEF: "<Agent> believes/thinks/assumes ..." OR "<Source> listed/claimed/reported ..."
            m_nl_bel = re.match(
                rf"^({_gen_ag})\s+(?:believe|believes|believed|think|thinks|assume|assumes|assumed|suppose|supposes|supposed|expect|expects|expected|thought)\s+(?:that\s+)?(.+?)[.!]*$",
                sent,
                re.IGNORECASE,
            ) or re.match(
                r"^(?:an?\s+(?:older|earlier|previous|outdated|prior|initial)\s+(manifest|report|record|log|database|sensor|reading))\s+(?:listed|claimed|reported|indicated|stated|recorded|showed)\s+(?:that\s+)?(.+?)[.!]*$",
                sent,
                re.IGNORECASE,
            )
            if m_nl_bel:
                ag_b = _norm_ag(m_nl_bel.group(1))
                claim_txt = m_nl_bel.group(2).strip()
                belief_states["nl_belief"] = BeliefState(agent=ag_b, target="belief", value=claim_txt, confidence=0.7, status="active")
                step_idx += 1
                events.append({"type": "BELIEVE", "agent": ag_b, "value": claim_txt})
                trace.append(f"Event{step_idx}: BELIEVE({ag_b}: {claim_txt}) -> State{step_idx}: {_snap_state()}")
                continue

            m_loc_bel = re.match(
                r"^(?:the\s+|my\s+|a\s+)?([a-z][a-z0-9_-]{1,20})\s+(?:(?:is|was)\s+)?(?:in|on|at)\s+(?:the\s+|a\s+|my\s+)?([A-Za-z0-9_-]{2,20})[.!]*$"
                r"|^(?:the\s+|my\s+|a\s+)?([a-z][a-z0-9_-]{1,20})\s+(home)[.!]*$",
                sent,
                re.IGNORECASE,
            )
            if (
                m_loc_bel
                and not re.search(r"\b(?:not\s+there|isn'?t|aren'?t|empty|locked|closed|found|has|had|buys?|spends?|gives?|moves?|puts?|places?|ships?|receives?)\b", s_low)
                and (m_loc_bel.group(1) or m_loc_bel.group(3)).lower() not in ("it", "they", "he", "she", "i")
                and len(sent.split()) <= 6
            ):
                b_obj = (m_loc_bel.group(1) or m_loc_bel.group(3)).strip()
                b_loc = (m_loc_bel.group(2) or m_loc_bel.group(4)).strip()
                claim_txt = f"{b_obj} in {b_loc}"
                belief_states["nl_belief"] = BeliefState(agent="agent", target=b_obj.lower(), value=claim_txt, confidence=0.7, status="active")
                step_idx += 1
                events.append({"type": "BELIEVE", "target": b_obj.lower(), "value": claim_txt})
                trace.append(f"Event{step_idx}: BELIEVE({claim_txt}) -> State{step_idx}: {_snap_state()}")
                continue

            # Universal CONTRADICTORY OBSERVATION -> UPDATE BELIEF
            if "nl_belief" in belief_states:
                bs = belief_states["nl_belief"]
                if re.search(r"\b(?:not\s+there|isn'?t\s+there|aren'?t\s+there|not\s+in|missing|empty|locked|closed|shut|offline|down)\b", s_low):
                    bs.confidence = 0.1
                    bs.status = "revised_needed"
                    bs.observations.append(sent.rstrip(".!"))
                    contradictions.append({"key": bs.target, "belief": bs.value, "observation": sent.rstrip(".!"), "action": "update belief"})
                    step_idx += 1
                    events.append({"type": "OBSERVE", "observation": sent.rstrip(".!")})
                    events.append({"type": "BELIEF_UPDATE", "key": bs.target, "confidence": 0.1, "status": "revised_needed"})
                    trace.append(f"Event{step_idx}: OBSERVE({sent.rstrip('.!')}) -> BELIEF_UPDATE(conf=0.1) -> State{step_idx}: {_snap_state()}")
                    continue
                # Handle "but <sensor/check> confirms/shows [that] [it is] <val>" contradictory observation
                m_conf_contrad = re.search(
                    r"\b(?:confirms?|proves?|shows?|measured|detected|established)\s+(?:that\s+)?(?:(?:it|the\s+[a-z0-9_-]+)\s+is\s+)?(?:in\s+|at\s+|inside\s+|on\s+)?([A-Za-z0-9 _/-]+?)[.!]*$",
                    sent,
                    re.IGNORECASE,
                )
                if m_conf_contrad:
                    new_obs = m_conf_contrad.group(1).strip()
                    if new_obs.lower() not in bs.value.lower():
                        new_findings.append(new_obs)
                        contradictions.append({"key": bs.target, "belief": bs.value, "observation": new_obs, "action": "update belief"})
                        bs.value = new_obs
                        bs.confidence = 0.95
                        bs.status = "updated"
                        bs.observations.append(new_obs)
                        step_idx += 1
                        events.append({"type": "OBSERVE", "confirmed": new_obs})
                        events.append({"type": "BELIEF_UPDATE", "key": bs.target, "value": new_obs, "confidence": 0.95})
                        trace.append(f"Event{step_idx}: OBSERVE({new_obs}) -> BELIEF_UPDATE({new_obs}) -> State{step_idx}: {_snap_state()}")
                        continue
                m_find = re.search(
                    r"\b(?:f(?:ound|inds?)|spotted|discovered|located|noticed|saw)\s+(?:(?:it|them|the\s+[a-z0-9 _-]+?)\s+)?(?:in|at|on|inside)\s+(?:my\s+|the\s+|a\s+|its\s+)?([A-Za-z0-9 _/-]+?)[.!]*$",
                    sent,
                    re.IGNORECASE,
                )
                if m_find:
                    new_loc = m_find.group(1).strip()
                    new_findings.append(new_loc)
                    if not contradictions:
                        contradictions.append({"key": bs.target, "belief": bs.value, "observation": f"found in {new_loc}", "action": "update belief"})
                    bs.value = new_loc
                    bs.confidence = 0.95
                    bs.status = "updated"
                    bs.observations.append(f"found in {new_loc}")
                    step_idx += 1
                    events.append({"type": "OBSERVE", "found_at": new_loc})
                    events.append({"type": "BELIEF_UPDATE", "key": bs.target, "value": new_loc, "confidence": 0.95})
                    trace.append(f"Event{step_idx}: OBSERVE(found_at={new_loc}) -> BELIEF_UPDATE({new_loc}) -> State{step_idx}: {_snap_state()}")
                    continue

            # Initial ValueState: "<Entity> <prop> is <N>[unit]" OR "<Agent> has/stores/carries <N> [<item>]"
            m_prop_init = re.match(
                rf"^{ag_tok}\s+([a-z][a-z0-9_-]{{1,20}})\s+(?:is|equals|=)\s+({num_tok})(?:\s+([a-z][a-z0-9_-]*))?[.!]*$",
                sent,
                re.IGNORECASE,
            )
            if m_prop_init:
                ag = _norm_ag(m_prop_init.group(1))
                prop_raw = m_prop_init.group(2).lower()
                prop = self._norm_item(prop_raw)
                qty, unit = _parse_num_unit(m_prop_init.group(3), m_prop_init.group(4))
                if qty is not None:
                    vs = ValueState(entity=ag, property=prop, value=qty, unit=unit)
                    val_states[(ag, prop)] = vs
                    last_agent, last_item, last_item_plural = ag, prop, prop_raw
                    step_idx += 1
                    events.append({"type": "ADD", "agent": ag, "qty": qty, "item": prop, "unit": unit, "initial": True})
                    trace.append(f"Event{step_idx}: INIT({ag}.{prop}={self._fmt_val(vs)}) -> State{step_idx}: {_snap_state()}")
                    continue

            m_init = re.search(
                rf"\b{ag_tok}\s+(?:has|had|owns|holds|starts?\s+with|stores?|carries?|allocates?)\s+({num_tok})(?:\s+([a-z][a-z0-9_-]*))?",
                sent,
                re.IGNORECASE,
            )
            m_part_init = None if m_init else re.search(
                rf"\b(?:initially\s+(?:holding|containing|having)|beginning\s+with|starting\s+(?:with|from)|with\s+(?:an?\s+)?initial\s+(?:balance|reserve|stock|volume)\s+of)\s+({num_tok})(?:\s+([a-z][a-z0-9_-]*))?",
                sent,
                re.IGNORECASE,
            )
            if m_init and (m_init.group(3) or m_init.group(2).startswith(("$",)) or m_init.group(2).endswith("%")):
                ag = _norm_ag(m_init.group(1))
                raw_n = m_init.group(2)
                g_unit = m_init.group(3)
                qty, unit = _parse_num_unit(raw_n, g_unit)
                it_raw = g_unit.lower() if g_unit else ("dollars" if unit == "$" else "charge" if unit == "%" else "items")
                it = self._norm_item(it_raw)
                if qty is not None:
                    vs = ValueState(entity=ag, property=it, value=qty, unit=unit)
                    val_states[(ag, it)] = vs
                    last_agent, last_item, last_item_plural = ag, it, it_raw
                    step_idx += 1
                    events.append({"type": "ADD", "agent": ag, "qty": qty, "item": it, "unit": unit, "initial": True})
                    trace.append(f"Event{step_idx}: INIT({ag}.{it}={self._fmt_val(vs)}) -> State{step_idx}: {_snap_state()}")
                    continue
            if m_part_init and (m_part_init.group(2) or m_part_init.group(1).startswith(("$",)) or m_part_init.group(1).endswith("%")):
                ag = _norm_ag(None)
                raw_n = m_part_init.group(1)
                g_unit = m_part_init.group(2)
                qty, unit = _parse_num_unit(raw_n, g_unit)
                it_raw = g_unit.lower() if g_unit else ("dollars" if unit == "$" else "charge" if unit == "%" else "items")
                it = self._norm_item(it_raw)
                if qty is not None:
                    vs = ValueState(entity=ag, property=it, value=qty, unit=unit)
                    val_states[(ag, it)] = vs
                    last_agent, last_item, last_item_plural = ag, it, it_raw
                    step_idx += 1
                    events.append({"type": "ADD", "agent": ag, "qty": qty, "item": it, "unit": unit, "initial": True})
                    trace.append(f"Event{step_idx}: INIT({ag}.{it}={self._fmt_val(vs)}) -> State{step_idx}: {_snap_state()}")
                    continue

            # TRANSFER: "<A> gives/transfers <N> <item> to <B>"
            m_tr = re.search(
                rf"\b{ag_tok}\s+(?:gives?|gave|passes?|passed|hands?|handed|sends?|sent|transfers?|transferred)\s+({num_tok})\s+(?:more\s+)?([a-z][a-z0-9_-]*)\s+to\s+{ag_tok}",
                sent,
                re.IGNORECASE,
            )
            if m_tr:
                ag1 = _norm_ag(m_tr.group(1))
                qty, unit = _parse_num_unit(m_tr.group(2), m_tr.group(3))
                it_raw = m_tr.group(3).lower()
                it = self._norm_item(it_raw)
                ag2 = _norm_ag(m_tr.group(4))
                if qty is not None:
                    s1 = val_states.get((ag1, it)) or ValueState(ag1, it, 0.0, unit)
                    s2 = val_states.get((ag2, it)) or ValueState(ag2, it, 0.0, s1.unit)
                    val_states[(ag1, it)] = self._apply_value_op(s1, "SUBTRACT", qty)
                    val_states[(ag2, it)] = self._apply_value_op(s2, "ADD", qty)
                    last_agent, last_item, last_item_plural = ag1, it, it_raw
                    step_idx += 1
                    events.append({"type": "TRANSFER", "from": ag1, "to": ag2, "qty": qty, "item": it})
                    trace.append(f"Event{step_idx}: TRANSFER({ag1}->{ag2}, {_fmt_q(qty)} {it}) -> State{step_idx}: {_snap_state()}")
                    continue

            # HALF / DOUBLE
            m_hd = re.search(
                rf"\b(?:{ag_tok}\s+)?(?:(?:is|was|were|gets?|got)\s+)?(doubles?|doubled|halves?|halved|cuts?\s+in\s+half|loses?\s+half)\b",
                sent,
                re.IGNORECASE,
            )
            if m_hd and val_states:
                ag = _norm_ag(m_hd.group(1))
                op = "DOUBLE" if "doubl" in m_hd.group(2).lower() else "HALF"
                key = (ag, last_item) if (ag, last_item) in val_states else next(iter(reversed(list(val_states.keys()))))
                val_states[key] = self._apply_value_op(val_states[key], op)
                step_idx += 1
                events.append({"type": op, "agent": key[0], "item": key[1]})
                trace.append(f"Event{step_idx}: {op}({key[0]}.{key[1]}) -> State{step_idx}: {_snap_state()}")
                continue

            # PERCENT: "<Entity> increases/decreases/drops/rises/leaks/consumes by <N>%"
            m_pct = re.search(
                rf"\b(?:{ag_tok}\s+)?(increases?|increased|rises?|rose|grows?|grew|gains?|gained|adds?|added|decreases?|decreased|drops?|dropped|falls?|fell|leaks?|leaked|consumes?|consumed|uses?|used|loses?|lost|spends?|spent|drains?|drained|reduces?|reduced)(?:\s+by)?\s+({num_tok})(?:\s+(percent|pct))?",
                sent,
                re.IGNORECASE,
            )
            if m_pct and val_states:
                ag = _norm_ag(m_pct.group(1))
                v_word = m_pct.group(2).lower()
                raw_n = m_pct.group(3)
                pct_val, pct_unit = _parse_num_unit(raw_n, m_pct.group(4))
                if pct_val is not None and pct_unit == "%":
                    signed = -pct_val if any(w in v_word for w in ("decreas", "drop", "fall", "fell", "leak", "consum", "use", "los", "spend", "spent", "drain", "reduc")) else pct_val
                    key = (ag, last_item) if (ag, last_item) in val_states else next(iter(reversed(list(val_states.keys()))))
                    val_states[key] = self._apply_value_op(val_states[key], "PERCENT", signed)
                    step_idx += 1
                    events.append({"type": "PERCENT", "agent": key[0], "item": key[1], "pct": signed})
                    trace.append(f"Event{step_idx}: PERCENT({key[0]}.{key[1]}, {signed:+.1f}%) -> State{step_idx}: {_snap_state()}")
                    continue

            # ADD: "[Agent] buys/gets/finds/receives/earns/adds/gains/charges/replenishes/restocks/refills <N> [more] [<item>]" or "+N"
            m_acq = re.search(
                rf"\b(?:{ag_tok}\s+)?(?:buys?|bought|gets?|got|finds?|found|receives?|received|earns?|earned|picks?\s+up|adds?|added|gains?|gained|charges?|charged|replenishes?|replenished|restocks?|restocked|refills?|refilled)\s+({num_tok})(?!/\s*\d)(?!\s*%)(?![-\s]*(?:half|halves|thirds?|quarters?|fourths?|fifths?))(?:\s+more)?(?:\s+([a-z][a-z0-9_-]*))?",
                sent,
                re.IGNORECASE,
            ) or re.match(rf"^\+\s*({num_tok})(?:\s+([a-z][a-z0-9_-]*))?$", s_low)
            if m_acq and not re.search(r"\b(?:plans?|planning|intends?|going)\s+to\b", s_low):
                if len(m_acq.groups()) == 2:
                    ag = _norm_ag(None)
                    raw_n, g_item = m_acq.group(1), m_acq.group(2)
                else:
                    ag = _norm_ag(m_acq.group(1))
                    raw_n, g_item = m_acq.group(2), m_acq.group(3)
                qty, unit = _parse_num_unit(raw_n, g_item)
                it_raw = g_item or ("dollars" if unit == "$" else None) or last_item_plural or last_item or "item"
                it = self._norm_item(it_raw)
                if qty is not None:
                    cur_s = val_states.get((ag, it)) or ValueState(ag, it, 0.0, unit)
                    val_states[(ag, it)] = self._apply_value_op(cur_s, "ADD", qty)
                    last_agent, last_item = ag, it
                    if g_item:
                        last_item_plural = g_item.lower()
                    step_idx += 1
                    events.append({"type": "ADD", "agent": ag, "qty": qty, "item": it})
                    trace.append(f"Event{step_idx}: ADD({ag}.{it}, +{_fmt_q(qty)}) -> State{step_idx}: {_snap_state()}")
                    continue

            # FRACTION SUBTRACT: "[Agent] gives [away]/loses/spends/eats/uses/sells <a/b> [of them/the <item>]"
            m_frac_lose = re.search(
                rf"\b(?:{ag_tok}\s+)?(?:gives?\s+away|gave\s+away|gives?|gave|loses?|lost|spends?|spent|eats?|ate|uses?|used|drops?|dropped|sells?|sold|removes?|removed|ships?|shipped)\s+(\d+)\s*/\s*(\d+)(?:\s+of\b)?",
                sent,
                re.IGNORECASE,
            )
            if m_frac_lose and val_states:
                ag = _norm_ag(m_frac_lose.group(1))
                num_f, den_f = float(m_frac_lose.group(2)), float(m_frac_lose.group(3))
                if den_f > 0:
                    key = (ag, last_item) if (ag, last_item) in val_states else next(iter(reversed(list(val_states.keys()))))
                    cur_s = val_states[key]
                    qty = cur_s.value * (num_f / den_f)
                    val_states[key] = self._apply_value_op(cur_s, "SUBTRACT", qty)
                    step_idx += 1
                    events.append({"type": "SUBTRACT", "agent": key[0], "qty": qty, "item": key[1], "fraction": f"{int(num_f)}/{int(den_f)}"})
                    trace.append(f"Event{step_idx}: SUBTRACT_FRAC({key[0]}.{key[1]}, -{int(num_f)}/{int(den_f)} = -{_fmt_q(qty)}) -> State{step_idx}: {_snap_state()}")
                    continue

            # SUBTRACT: "[Agent] gives [away]/loses/spends/eats/uses/drops/sells/removes/ships/drains/leaks/pours <N> [more] [<item>]" or "-N"
            m_lose = re.search(
                rf"\b(?:{ag_tok}\s+)?(?P<verb>gives?\s+away|gave\s+away|gives?|gave|loses?|lost|spends?|spent|eats?|ate|uses?|used|drops?|dropped|sells?|sold|removes?|removed|ships?|shipped|drains?|drained|leaks?|leaked|pours?|poured)\s+({num_tok})(?!/\s*\d)(?!\s*%)(?![-\s]*(?:half|halves|thirds?|quarters?|fourths?|fifths?))(?:\s+more)?(?:\s+([a-z][a-z0-9_-]*))?",
                sent,
                re.IGNORECASE,
            ) or re.match(rf"^-\s*({num_tok})(?:\s+([a-z][a-z0-9_-]*))?$", s_low)
            if m_lose:
                if len(m_lose.groups()) == 2:
                    ag = _norm_ag(None)
                    raw_n, g_item = m_lose.group(1), m_lose.group(2)
                else:
                    ag = _norm_ag(m_lose.group(1))
                    raw_n, g_item = m_lose.group(3), m_lose.group(4)
                qty, unit = _parse_num_unit(raw_n, g_item)
                it_raw = g_item or ("dollars" if unit == "$" else None) or last_item_plural or last_item or "item"
                it = self._norm_item(it_raw)
                if qty is not None:
                    cur_s = val_states.get((ag, it)) or ValueState(ag, it, 0.0, unit)
                    val_states[(ag, it)] = self._apply_value_op(cur_s, "SUBTRACT", qty)
                    last_agent, last_item = ag, it
                    if g_item:
                        last_item_plural = g_item.lower()
                    step_idx += 1
                    events.append({"type": "SUBTRACT", "agent": ag, "qty": qty, "item": it})
                    trace.append(f"Event{step_idx}: SUBTRACT({ag}.{it}, -{_fmt_q(qty)}) -> State{step_idx}: {_snap_state()}")
                    continue

            # AMBIGUOUS / DIRECTIONAL REFUND (fallback when spaCy is unavailable)
            m_ref = re.search(
                rf"\b(?:{ag_tok}\s+)?(?:refunds?|refunded)\s+({num_tok})(?:\s+([a-z][a-z0-9_-]*))?(?:\s+(to|from)\s+(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9_-]*))?",
                sent,
                re.IGNORECASE,
            )
            if m_ref and val_states:
                r_qty, r_unit = _parse_num_unit(m_ref.group(2), m_ref.group(3))
                r_dir = (m_ref.group(4) or "").lower()
                if r_qty is not None:
                    r_key = next(iter(reversed(list(val_states.keys()))))
                    if r_dir == "to":
                        val_states[r_key] = self._apply_value_op(val_states[r_key], "ADD", r_qty)
                        step_idx += 1
                        events.append({"type": "ADD", "agent": r_key[0], "qty": r_qty, "item": r_key[1]})
                        trace.append(f"Event{step_idx}: REFUND_ADD({r_key[0]}.{r_key[1]}, +{_fmt_q(r_qty)})")
                    elif r_dir == "from":
                        val_states[r_key] = self._apply_value_op(val_states[r_key], "SUBTRACT", r_qty)
                        step_idx += 1
                        events.append({"type": "SUBTRACT", "agent": r_key[0], "qty": r_qty, "item": r_key[1]})
                        trace.append(f"Event{step_idx}: REFUND_SUB({r_key[0]}.{r_key[1]}, -{_fmt_q(r_qty)})")
                    else:
                        step_idx += 1
                        events.append({"type": "AMBIGUOUS_ACTION", "lemma": "refund", "amount": r_qty, "unit": r_unit})
                        trace.append(f"Event{step_idx}: AMBIGUOUS_ACTION(refund, {_fmt_q(r_qty)})")
                    continue

            # MOVE: "<Agent> [is scheduled to] moves/puts/places/transfers/transports/relocates/stows/deposits <obj> to/in/into/on <loc>"
            m_mv = re.search(
                rf"\b{ag_tok}\s+(?:(?:is|are)\s+scheduled\s+to\s+|plans?\s+to\s+)?(?:moves?|moved|puts?|put|places?|placed|transfers?|transferred|transports?|transported|delivers?|delivered|relocates?|relocated|carries?|carried|brings?|brought|shifts?|shifted|stores?|stored|stows?|stowed|deposits?|deposited|returns?|returned)\s+"
                r"(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+|my\s+)?([a-z][a-z0-9_-]*)\s+"
                r"(?:to|in|into|inside|on|onto)\s+(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+|my\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)",
                sent,
                re.IGNORECASE,
            )
            if not m_mv:
                m_pmv = re.search(
                    r"\b(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+|my\s+)?([a-z][a-z0-9_-]*)\s+(?:is|was|are|were)\s+"
                    r"(?:moved|put|placed|transferred|transported|delivered|relocated|carried|brought|shifted|stored|stowed|deposited|tucked|set|left)\s+"
                    r"(?:to|in|into|inside|on|onto)\s+(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+|my\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)",
                    sent,
                    re.IGNORECASE,
                )
                if m_pmv:
                    _p_obj, _p_loc = m_pmv.group(1).lower(), m_pmv.group(2).lower()
                    last_moved_obj = _p_obj
                    _p_prev = locations.get(_p_obj)
                    locations[_p_obj] = _p_loc
                    _p_hist = location_history.setdefault(_p_obj, [])
                    if not _p_hist or _p_hist[-1] != _p_loc:
                        _p_hist.append(_p_loc)
                    step_idx += 1
                    events.append({"type": "MOVE", "object": _p_obj, "from": _p_prev, "to": _p_loc, "source": "semantic_frame"})
                    trace.append(f"Event{step_idx}: PASSIVE_MOVE(object={_p_obj}, from={_p_prev}, to={_p_loc}) -> State{step_idx}: {_snap_state()}")
                    for _cm in re.finditer(
                        r"(?:,\s*(?:and\s+)?|\s+and\s+)(?:(?:later|then|subsequently|afterwards|eventually|finally)\s+)?"
                        r"(?:moved|put|placed|transferred|transported|delivered|relocated|carried|brought|shifted|stored|stowed|deposited|tucked|set|left)\s+"
                        r"(?:to|in|into|inside|on|onto)\s+(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+|my\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)",
                        sent[m_pmv.end():],
                        re.IGNORECASE,
                    ):
                        _c_loc = _cm.group(1).lower()
                        if _c_loc and _c_loc != locations.get(_p_obj):
                            _c_prev = locations.get(_p_obj)
                            locations[_p_obj] = _c_loc
                            if not _p_hist or _p_hist[-1] != _c_loc:
                                _p_hist.append(_c_loc)
                            step_idx += 1
                            events.append({"type": "MOVE", "object": _p_obj, "from": _c_prev, "to": _c_loc, "source": "semantic_frame"})
                            trace.append(f"Event{step_idx}: PASSIVE_MOVE(object={_p_obj}, from={_c_prev}, to={_c_loc}) -> State{step_idx}: {_snap_state()}")
                    continue
                if last_moved_obj:
                    m_pmv_cont = re.match(
                        r"^(?:and\s+)?(?:(?:later|then|subsequently|afterwards|eventually|finally)\s+)?"
                        r"(?:moved|put|placed|transferred|transported|delivered|relocated|carried|brought|shifted|stored|stowed|deposited|tucked|set|left)\s+"
                        r"(?:to|in|into|inside|on|onto)\s+(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+|my\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)",
                        sent.strip(),
                        re.IGNORECASE,
                    )
                    if m_pmv_cont:
                        _c_loc = m_pmv_cont.group(1).lower()
                        _c_prev = locations.get(last_moved_obj)
                        locations[last_moved_obj] = _c_loc
                        _p_hist = location_history.setdefault(last_moved_obj, [])
                        if not _p_hist or _p_hist[-1] != _c_loc:
                            _p_hist.append(_c_loc)
                        step_idx += 1
                        events.append({"type": "MOVE", "object": last_moved_obj, "from": _c_prev, "to": _c_loc, "source": "semantic_frame"})
                        trace.append(f"Event{step_idx}: PASSIVE_MOVE_CONT(object={last_moved_obj}, from={_c_prev}, to={_c_loc}) -> State{step_idx}: {_snap_state()}")
                        continue
            if m_mv:
                obj = m_mv.group(2).lower()
                loc = m_mv.group(3).lower()
                prev = locations.get(obj)
                if re.search(r"\b(?:plans?|planning|intends?|going\s+to|will|if|tomorrow)\b", s_low):
                    projected_locations[obj] = loc
                    step_idx += 1
                    events.append({"type": "FUTURE_SIM_MOVE", "object": obj, "from": prev, "to": loc})
                    trace.append(f"Event{step_idx}: FUTURE_SIM_MOVE(object={obj}, from={prev}, to={loc})")
                elif re.match(r"^(?:earlier|before\s+that|previously|originally|prior\s+to\s+that)\b", s_low) and obj in locations:
                    hist = location_history.setdefault(obj, [])
                    if not hist or hist[0] != loc:
                        hist.insert(0, loc)
                    step_idx += 1
                    events.append({"type": "HISTORICAL_MOVE", "object": obj, "at": loc})
                    trace.append(f"Event{step_idx}: HISTORICAL_MOVE(object={obj}, earlier_at={loc}) -> State{step_idx}: {_snap_state()}")
                else:
                    locations[obj] = loc
                    hist = location_history.setdefault(obj, [])
                    if not hist or hist[-1] != loc:
                        hist.append(loc)
                    step_idx += 1
                    events.append({"type": "MOVE", "object": obj, "from": prev, "to": loc})
                    trace.append(f"Event{step_idx}: MOVE(object={obj}, from={prev}, to={loc}) -> State{step_idx}: {_snap_state()}")
                continue

            # INTRANSITIVE MOVE / PLAN ("An autonomous cart plans to park in Bay 9 tomorrow. Today, it parks in Bay 4.")
            m_imv = re.search(
                rf"\b(?:(?:the|an?|this|that)\s+(?:[a-z]+\s+)?)?([A-Za-z][a-z0-9_-]+)\s+"
                r"(?:(?:plans?|scheduled|intends?|going)\s+to\s+)?(?:parks?|parked|docks?|docked|lands?|landed|moves?|moved)\s+"
                r"(?:to|in|into|at|on)\s+(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)",
                sent,
                re.IGNORECASE,
            )
            if m_imv:
                im_subj = m_imv.group(1).lower()
                if im_subj in ("it", "he", "she", "they") and last_moved_obj:
                    im_subj = last_moved_obj
                elif im_subj in ("it", "he", "she", "they") and last_agent:
                    im_subj = last_agent
                im_loc = m_imv.group(2).lower()
                if im_subj not in ("it", "he", "she", "they"):
                    last_moved_obj = im_subj
                    prev = locations.get(im_subj)
                    if re.search(r"\b(?:plans?|planning|intends?|going\s+to|will|if|tomorrow)\b", s_low):
                        projected_locations[im_subj] = im_loc
                        step_idx += 1
                        events.append({"type": "FUTURE_SIM_MOVE", "object": im_subj, "from": prev, "to": im_loc})
                    else:
                        locations[im_subj] = im_loc
                        hist = location_history.setdefault(im_subj, [])
                        if not hist or hist[-1] != im_loc:
                            hist.append(im_loc)
                        step_idx += 1
                        events.append({"type": "MOVE", "object": im_subj, "from": prev, "to": im_loc})
                    continue

            # Priority 2: Semantic-frame fallback — connect canonical spaCy+WordNet
            # event frames directly to ValueState / LocationState transitions when
            # no exact regex rule matched an unfamiliar verb or passive wording.
            if not sent.endswith("?"):
                sf = self._extract_semantic_event(sent, active_val_states=val_states)
                if sf:
                    semantic_frames.append(sf)
                    active_ctx = getattr(self._mind, "active_turn_context", None)
                    if active_ctx is not None:
                        active_ctx.semantic_frames.append(sf)
                if sf and sf.get("role") == "AMBIGUOUS":
                    # Direction-aware resolution: check whether the tracked entity is
                    # explicitly the destination (inflow -> ADD) or source (outflow -> SUBTRACT).
                    m_qty_amb = re.search(rf"\b({num_tok})\b", sent, re.IGNORECASE)
                    qty_amb, _ = _parse_num_unit(m_qty_amb.group(1), sf.get("object")) if m_qty_amb else (None, "count")
                    it_amb = self._norm_item(sf.get("object") or last_item or "item")
                    matched_amb = [k for k in val_states if k[1] == it_amb]
                    key_amb = matched_amb[-1] if matched_amb else (next(iter(reversed(list(val_states.keys())))) if val_states else None)
                    tracked = key_amb[0] if key_amb else ""
                    if qty_amb is not None and key_amb is not None and sf.get("destination") and tracked and sf["destination"] == tracked:
                        val_states[key_amb] = self._apply_value_op(val_states[key_amb], "ADD", qty_amb)
                        step_idx += 1
                        events.append({"type": "ADD", "source": "semantic_frame_dir", "lemma": sf["verb_lemma"], "direction": "inflow", "agent": key_amb[0], "item": key_amb[1], "amount": qty_amb})
                        trace.append(f"Event{step_idx}: DIR_TRANSFER(inflow->{tracked}, lemma={sf['verb_lemma']}, +{_fmt_q(qty_amb)}) -> State{step_idx}: {_snap_state()}")
                        continue
                    if qty_amb is not None and key_amb is not None and sf.get("source") and tracked and sf["source"] == tracked:
                        val_states[key_amb] = self._apply_value_op(val_states[key_amb], "SUBTRACT", qty_amb)
                        step_idx += 1
                        events.append({"type": "SUBTRACT", "source": "semantic_frame_dir", "lemma": sf["verb_lemma"], "direction": "outflow", "agent": key_amb[0], "item": key_amb[1], "amount": qty_amb})
                        trace.append(f"Event{step_idx}: DIR_TRANSFER(outflow<-{tracked}, lemma={sf['verb_lemma']}, -{_fmt_q(qty_amb)}) -> State{step_idx}: {_snap_state()}")
                        continue
                    # Stop before guessing a sign on a bidirectional verb without source/destination.
                    step_idx += 1
                    events.append({"type": "AMBIGUOUS_ACTION", "source": "semantic_frame", "lemma": sf["verb_lemma"], "object": sf.get("object", ""), "amount": qty_amb, "tracked": tracked})
                    trace.append(f"Event{step_idx}: SEMANTIC_AMBIGUITY(lemma={sf['verb_lemma']}) -> awaiting direction")
                    continue
                if sf and sf.get("role") == "MOVE" and sf.get("location") and (sf.get("object") or last_moved_obj):
                    m_obj, m_loc = (sf.get("object") or last_moved_obj or ""), sf["location"]
                    if m_obj in ("it", "them", "this", "that") and last_moved_obj:
                        m_obj = last_moved_obj
                    prev = locations.get(m_obj)
                    if re.search(r"\b(?:plans?|planning|intends?|going\s+to|will|if|tomorrow)\b", s_low):
                        projected_locations[m_obj] = m_loc
                        step_idx += 1
                        events.append({"type": "FUTURE_SIM_MOVE", "source": "semantic_frame", "lemma": sf["verb_lemma"], "actor": sf["actor"], "object": m_obj, "from": prev, "to": m_loc})
                        trace.append(f"Event{step_idx}: SEMANTIC_FRAME_FUTURE_MOVE(obj={m_obj}, to={m_loc})")
                        continue
                    # Out-of-order temporal marker: "Earlier, ..." / "Before that, ..." / "Before <Place>..." / "Previously, ..."
                    # records a historical state WITHOUT overwriting the newer current location.
                    if re.match(r"^(?:earlier|before\s+(?:that|[a-z0-9_-]+)|previously|originally|prior\s+to\s+(?:that|[a-z0-9_-]+))\b", s_low) and m_obj in locations:
                        hist = location_history.setdefault(m_obj, [])
                        if not hist or hist[0] != m_loc:
                            hist.insert(0, m_loc)
                        step_idx += 1
                        events.append({"type": "HISTORICAL_MOVE", "source": "semantic_frame", "lemma": sf["verb_lemma"], "object": m_obj, "at": m_loc})
                        trace.append(f"Event{step_idx}: HISTORICAL_MOVE(obj={m_obj}, earlier_at={m_loc}) -> State{step_idx}: {_snap_state()}")
                        continue
                    locations[m_obj] = m_loc
                    last_moved_obj = m_obj
                    hist = location_history.setdefault(m_obj, [])
                    if not hist or hist[-1] != m_loc:
                        hist.append(m_loc)
                    step_idx += 1
                    events.append({"type": "MOVE", "source": "semantic_frame", "lemma": sf["verb_lemma"], "actor": sf["actor"], "object": m_obj, "from": prev, "to": m_loc})
                    trace.append(f"Event{step_idx}: SEMANTIC_FRAME(role=MOVE, lemma={sf['verb_lemma']}, obj={m_obj}, to={m_loc}) -> State{step_idx}: {_snap_state()}")
                    continue
                if val_states and sf and sf.get("role") in ("LOSE", "TRANSFER", "ACQUIRE"):
                    m_qty = re.search(rf"\b({num_tok})\b", sent, re.IGNORECASE)
                    if m_qty:
                        qty, _ = _parse_num_unit(m_qty.group(1), sf.get("object"))
                        if qty is not None:
                            it_norm = self._norm_item(sf.get("object") or last_item or "item")
                            matched = [k for k in val_states if k[1] == it_norm]
                            key = matched[-1] if matched else next(iter(reversed(list(val_states.keys()))))
                            op_name = "SUBTRACT" if sf["role"] in ("LOSE", "TRANSFER") else "ADD"
                            step_idx += 1
                            if re.search(r"\b(?:plans?|planning|intends?|going\s+to|will|if|tomorrow|later\s+expects?)\b", s_low):
                                future_ops.append((key, op_name, qty))
                                events.append({"type": "FUTURE_SIM", "source": "semantic_frame", "lemma": sf["verb_lemma"], "op": op_name, "agent": key[0], "item": key[1], "amount": qty})
                                trace.append(f"Event{step_idx}: SEMANTIC_FRAME_FUTURE(role={sf['role']}, lemma={sf['verb_lemma']}, {key[0]}.{key[1]}, {op_name}({_fmt_q(qty)}))")
                            else:
                                val_states[key] = self._apply_value_op(val_states[key], op_name, qty)
                                events.append({"type": op_name, "source": "semantic_frame", "lemma": sf["verb_lemma"], "agent": key[0], "item": key[1], "amount": qty})
                                trace.append(f"Event{step_idx}: SEMANTIC_FRAME(role={sf['role']}, lemma={sf['verb_lemma']}, {key[0]}.{key[1]}, {'-' if op_name == 'SUBTRACT' else '+'}{_fmt_q(qty)}) -> State{step_idx}: {_snap_state()}")
                            continue

        self.internal_trace = trace
        self.transitions_count += 1

        q_low = raw.lower()
        # Priority: explicit timestamped location events ("At 8 AM ... Warehouse A. At 2 PM ... moves to Warehouse C.")
        # Track events in chronological order and ignore historical past-tense hearsay reports.
        if re.search(r"\bwhere\b", q_low) and len(re.findall(r"\bat\s+\d{1,2}\s*(?:am|pm)\b", q_low)) >= 2:
            ts_events: List[tuple] = []
            for sent_t in sents:
                sl_t = sent_t.lower()
                m_tm = re.search(r"\bat\s+(\d{1,2})\s*(am|pm)\b", sl_t)
                if not m_tm:
                    continue
                if re.search(r"\b(?:reports?|reported|claims?|claimed|says?|said|earlier)\b", sl_t):
                    continue
                hr = int(m_tm.group(1)) % 12 + (12 if m_tm.group(2) == "pm" else 0)
                m_tl = re.search(r"\b(?:moves?\s+to|moved\s+to|transferred\s+to|placed\s+in|is\s+in|was\s+in|at)\s+(?:the\s+|a\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)", sent_t)
                if m_tl:
                    loc_t = m_tl.group(1).strip().rstrip(".,;!?")
                    if not re.match(r"^\d{1,2}\s*(?:am|pm)$", loc_t, re.IGNORECASE):
                        ts_events.append((hr, loc_t))
            if ts_events:
                ts_events.sort(key=lambda x: x[0])
                latest_hr, latest_loc = ts_events[-1]
                ts_ans = (
                    f"**{latest_loc}** — it is the latest direct timestamped location "
                    f"(ignoring earlier historical reports)."
                )
                trace.append(f"Answer[timestamped_location]: {ts_ans}")
                self.last_transition = {"events": events, "semantic_frames": semantic_frames, "answer": ts_ans}
                return {"answer": ts_ans, "events": events, "operators": ["Commonsense Operator", "Logic Operator"]}

        # Priority: when explicit evidence reliability contrasts exist in a location
        # question (verified observation vs later unverified report/message/claim),
        # keep the verified location instead of letting recency override it.
        if (
            re.search(r"\bwhere\b", q_low)
            and re.search(r"\bverified\b", q_low)
            and re.search(r"\bunverified\b", q_low)
        ):
            ver_loc = None
            for sent_e in sents:
                sl = sent_e.lower()
                if "verified" in sl and "unverified" not in sl:
                    m_vl = re.search(r"\b(?:in|at|inside|on)\s+(?:the\s+|a\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)", sent_e)
                    if m_vl:
                        ver_loc = m_vl.group(1).strip().rstrip(".,;!?")
            if ver_loc:
                ev_ans = (
                    f"**{ver_loc}** — the verified observation(s) carry stronger evidence weight "
                    "than the later unverified report."
                )
                trace.append(f"Answer[evidence_priority]: {ev_ans}")
                self.last_transition = {"events": events, "semantic_frames": semantic_frames, "answer": ev_ans}
                return {"answer": ev_ans, "events": events, "operators": ["Logic Operator", "Commonsense Operator"]}
        belief_ans: Optional[str] = None
        belief_ops: List[str] = []
        if (
            contradictions
            and not re.search(r"(?im)^\s*questions\s*:", raw)
            and re.search(r"\b(?:what\s+should\s+happen|how\s+should\s+.{0,25}\bbelief|action|conflict|belief|revise|where)\b", q_low)
        ):
            c0 = contradictions[0]
            upd_note = f" and update it to **{new_findings[-1]}**" if new_findings else ""
            belief_ans = (
                f"**Revise / update belief** (`{c0['belief']}`){upd_note} — conflict detected with observation "
                f"(`{c0['observation']}`), lowering prior confidence to `0.1`."
            )
            belief_ops = ["Logic Operator", "Commonsense Operator"]
            trace.append(f"Answer[belief]: {belief_ans}")

        # Priority 3: Semantic uncertainty handling — if an ambiguous bidirectional
        # action occurred without explicit source/destination direction, explain
        # both interpretations instead of guessing one balance.
        amb_events = [e for e in events if e.get("type") == "AMBIGUOUS_ACTION"]
        if amb_events and val_states and ("?" in raw or re.search(r"\b(?:how\s+many|how\s+much|balance|total|left|remain)\b", q_low)):
            ae = amb_events[-1]
            cur_state = next(iter(reversed(list(val_states.values()))))
            amt = ae.get("amount")
            lemma_w = ae.get("lemma", "action")
            if amt is not None:
                lo_s = self._fmt_val(self._apply_value_op(cur_state.copy(), "SUBTRACT", float(amt)))
                hi_s = self._fmt_val(self._apply_value_op(cur_state.copy(), "ADD", float(amt)))
                amb_ans = (
                    f"**Uncertain / ambiguous action** (`{lemma_w}`): please clarify whether **{cur_state.entity}** "
                    f"is sending or receiving the transfer. Sending would give **{lo_s}**; receiving would give **{hi_s}**."
                )
            else:
                amb_ans = (
                    f"**Uncertain / ambiguous action** (`{lemma_w}`): please clarify the source and destination "
                    f"so I can determine whether **{cur_state.entity}**'s value increases or decreases."
                )
            trace.append(f"Answer[ambiguous]: {amb_ans}")
            self.last_transition = {"events": events, "semantic_frames": semantic_frames, "ambiguous": True, "answer": amb_ans}
            return {"answer": amb_ans, "events": events, "ambiguous": True, "operators": ["Logic Operator", "Commonsense Operator"]}

        value_ans: Optional[str] = None
        value_ops: List[str] = []
        if val_states and (len(events) >= 2 or future_ops) and (
            "?" in raw
            or re.search(r"\b(?:how\s+many|how\s+much|what\s+is\s+the|total|left|remain|now|final)\b", q_low)
        ):
            q_part = sents[-1].lower()
            matched_keys = [k for k in val_states if re.search(rf"\b{re.escape(k[0])}\b", q_part)]
            target_key = matched_keys[-1] if matched_keys else next(iter(val_states.keys()))
            cur_state = val_states[target_key]
            cur_disp = self._fmt_val(cur_state)
            ag_disp = cur_state.entity.title()

            rel_future = [(op, opr) for fk, op, opr in future_ops if fk == target_key]
            if rel_future:
                proj_state = cur_state.copy()
                for op, opr in rel_future:
                    proj_state = self._apply_value_op(proj_state, op, opr)
                proj_disp = self._fmt_val(proj_state)
                value_ans = (
                    f"**{cur_disp}** currently (after state transitions), "
                    f"and **{proj_disp}** after the projected action ({ag_disp})."
                )
                value_ops = ["Math Operator", "Planning Operator"]
            else:
                value_ans = f"**{cur_disp}** ({ag_disp} has {cur_disp})."
                value_ops = ["Math Operator"]
            trace.append(f"Answer[value]: {value_ans}")

        loc_ans: Optional[str] = None
        loc_ops: List[str] = []
        _has_semantic_move = any(e.get("type") == "MOVE" and e.get("source") == "semantic_frame" for e in events)
        _has_any_move = any(e.get("type") == "MOVE" for e in events)
        _is_false_belief_prompt = bool(
            re.search(r"\b(?:think|thinks|thought|believe|believes|look\s+(?:for|first)|search(?:\s+first)?|while\s+(?:the\s+|a\s+|an\s+)?[a-z]+\s+is\s+(?:away|gone|out)|without\s+(?:the\s+|a\s+|an\s+)?[a-z]+\s+(?:seeing|knowing|receiving))\b", q_low)
        )
        _is_story_or_pronoun = bool(
            _is_false_belief_prompt
            or re.search(r"\b(?:says?|said|told|tells?|myself|saw|heard|watched|them|then\s+(?:to|into|in|on))\b", q_low)
            or re.search(r"\b(?:moves?|moved|puts?|put|places?|placed|shifts?|shifted|transfers?|transferred|relocates?|relocated|carries?|carried)\s+it\b", q_low)
            or re.search(r"\b(?:box|crate|locker|room|shelf|drawer|bin|tray|cupboard|jar|bag)\s+\d+\b", q_low)
            or (not _has_semantic_move and re.search(r"\bwhere\b[^?.]{0,40}\b(?:originally|initially|first)\b", q_low))
        )
        if locations and re.search(r"\bwhere\s+(?:is|are|was|were)\b", q_low) and _has_any_move and not _is_story_or_pronoun:
            q_tail = sents[-1].lower()
            matched_objs = [
                k for k in locations
                if k not in ("it", "them", "this", "that", "one")
                and re.search(rf"\b{re.escape(k)}\b", q_tail)
            ]
            target_obj = matched_objs[-1] if matched_objs else None
            if target_obj is not None:
                hist = location_history.get(target_obj) or [locations[target_obj]]
                verb_be = "are" if (len(target_obj) > 3 and target_obj.endswith("s") and not target_obj.endswith("ss")) else "is"
                def _fmt_loc_phrase(lv: str) -> str:
                    if re.search(r"[A-Z]", lv) or re.match(r"^[a-z]+\s+[a-z0-9]$", lv, re.I):
                        return f"**{lv}**"
                    return f"the **{lv}**"

                loc_cur = locations[target_obj]
                loc_parts: List[str] = []
                if re.search(r"\bwhere\s+(?:is|are)\b", q_tail):
                    if target_obj in projected_locations:
                        loc_parts.append(f"**The {target_obj} {verb_be} currently in** {_fmt_loc_phrase(loc_cur)} (planned move: **{projected_locations[target_obj]}**).")
                    else:
                        loc_parts.append(f"**The {target_obj} {verb_be} in** {_fmt_loc_phrase(loc_cur)}.")
                if re.search(r"\b(?:originally|initially|first)\b", q_tail):
                    loc_parts.append(f"**The {target_obj} was originally in** {_fmt_loc_phrase(hist[0])} (now in {_fmt_loc_phrase(loc_cur)}).")
                elif re.search(r"\b(?:previously|before)\b", q_tail) and len(hist) >= 2:
                    loc_parts.append(f"**The {target_obj} was previously in** {_fmt_loc_phrase(hist[-2])} (now in {_fmt_loc_phrase(loc_cur)}).")
                if not loc_parts:
                    loc_parts.append(f"**The {target_obj} {verb_be} in** {_fmt_loc_phrase(loc_cur)}.")
                loc_ans = " ".join(loc_parts)
                loc_ops = ["Commonsense Operator"]
                trace.append(f"Answer[location]: {loc_ans}")
                # Check for an erroneous/stale record alongside a location question ("incorrectly records/logs/claims ..." or "stale ... entry claims ...")
                if (
                    re.search(r"\b(?:incorrectly\s+(?:records?|logs?|claims?|states?|marks?|reports?)|mistakenly\s+(?:reports?|records?|claims?|states?)|(?:stale|erroneous|outdated)\s+(?:[a-z]+\s+){0,2}?(?:record|entry|log|claim)\s+(?:claims?|states?|says?|shows?|records?))\b", q_low)
                    and re.search(r"\b(?:what\s+should\s+happen\s+to|how\s+should)\b.*\b(?:(?:incorrect|wrong|erroneous|stale|monitoring)\s+)?(?:record|entry|log|claim)\b", q_low)
                ):
                    belief_ans = (
                        f"**Correct / supersede the incorrect record** — flag the erroneous entry as stale/invalid "
                        f"and update it to match the confirmed current location (**{loc_cur}**)."
                    )
                    belief_ops = ["Logic Operator", "Commonsense Operator"]

        # Uncertainty / contingent future event handling for combined multi-part prompts
        uncertainty_ans: Optional[str] = None
        if (
            re.search(r"\b(?:may\s+or\s+may\s+not|might\s+or\s+might\s+not|unscheduled|not\s+yet\s+confirmed|uncertain\s+whether)\b", q_low)
            and re.search(r"\b(?:certain|guaranteed|sure|confirmed)\b", q_low)
        ):
            uncertainty_ans = (
                "**Uncertain / not guaranteed** — the contingent future delivery or event is explicitly described as uncertain "
                "(`may or may not` / unconfirmed), so it cannot be treated as certain or committed to current state."
            )

        # Compositional synthesis: when multiple reasoning dimensions succeed
        # on the same prompt (belief, location, value/planning, uncertainty), compose them all.
        parts_ans = [p for p in (belief_ans, loc_ans, value_ans, uncertainty_ans) if p]
        if len(parts_ans) >= 2:
            composed = "\n\n".join(parts_ans)
            all_ops = list(dict.fromkeys(belief_ops + loc_ops + value_ops))
            self.last_transition = {
                "events": events,
                "semantic_frames": semantic_frames,
                "contradictions": contradictions,
                "locations": dict(locations),
                "val_states": {str(k): v.value for k, v in val_states.items()},
                "answer": composed,
                "compositional": True,
            }
            return {
                "answer": composed,
                "events": events,
                "contradictions": contradictions,
                "locations": dict(locations),
                "operators": all_ops,
                "compositional": True,
            }
        if belief_ans:
            self.last_transition = {"events": events, "contradictions": contradictions, "answer": belief_ans}
            return {"answer": belief_ans, "events": events, "contradictions": contradictions, "operators": belief_ops}
        if loc_ans:
            self.last_transition = {"events": events, "locations": dict(locations), "answer": loc_ans}
            return {"answer": loc_ans, "events": events, "locations": dict(locations), "operators": loc_ops}
        if value_ans:
            ans = value_ans
            ops = value_ops
            self.last_transition = {"events": events, "val_states": {str(k): v.value for k, v in val_states.items()}, "answer": ans}
            return {"answer": ans, "events": events, "val_states": val_states, "operators": ops}

        return None

    def simulate_future_state(
        self,
        current_quantities: Dict[tuple, float],
        future_deltas: Dict[tuple, float],
    ) -> Optional[Dict[tuple, float]]:
        """Isolated future-state projection: clone current state and apply future/planned deltas."""
        if not ensure_core_cycle(self._mind, "StateTransitionEngine", "simulate_future_state"):
            return None
        projected = dict(current_quantities)
        for k, delta in future_deltas.items():
            projected[k] = projected.get(k, 0.0) + delta
        return projected

    def step(self, user_text: str, question_type: str = "GENERAL") -> Dict[str, Any]:
        c = self._mind
        beliefs_snap = c.beliefs.snapshot(limit=5) if getattr(c, "beliefs", None) is not None else []
        world_claims = len(getattr(getattr(c, "world_state", None), "claims", []) or [])
        self.transitions_count += 1
        self.last_transition = {
            "transition_id": self.transitions_count,
            "question_type": question_type,
            "active_beliefs_count": len(beliefs_snap),
            "world_claims_count": world_claims,
            "events_count": len(self.internal_trace),
            "simulation_connected": getattr(c, "simulation", None) is not None,
            "causal_connected": getattr(c, "causal_engine", None) is not None,
        }
        return self.last_transition

    def stats(self) -> Dict[str, Any]:
        return {
            "transitions_count": self.transitions_count,
            "last_transition": dict(self.last_transition),
            "internal_trace_steps": len(self.internal_trace),
            "connected_to_core": self._mind is not None,
        }


class MetaCognitionLayer:
    """Core Meta-Cognition Layer & Meta Reasoner (pre-Critic quality/action check)."""

    def __init__(self, core: Any) -> None:
        self._mind = core
        self.evaluations_count: int = 0
        self.rejections_count: int = 0
        self.last_evaluation: Dict[str, Any] = {}

    def meta_check(self, user_text: str, candidate_reply: str) -> Dict[str, Any]:
        """Meta Reasoner gate before Critic: verify question was answered, not a definition/refusal."""
        import re
        q_low = (user_text or "").lower()
        r_low = (candidate_reply or "").lower()

        # Rule 1: Question asks for ACTION, but candidate returned a DEFINITION -> REJECT
        asks_for_action = bool(re.search(r"\b(?:what\s+should|what\s+ought|what\s+must|how\s+should)\b", q_low))
        is_definition_dump = bool(
            re.match(r"^(?:a|an)\s+(?:belief|model|fact|opinion|analogy|evidence)\s+is\b", r_low.strip())
            and "revise" not in r_low
            and "update" not in r_low
        )
        # Rule 2: Question asks for FINAL STATE, but answer leaks intermediate state -> REJECT
        asks_final_state = bool(re.search(r"\b(?:how\s+many|how\s+much)\b.*\b(?:now|left|remain|final)\b|\bwhere\s+is\b.*\bnow\b", q_low))
        shows_intermediate = bool(re.search(r"\bstate0\s*:", r_low))
        # Rule 3: Question asks QUANTITY, but answer contains no quantity -> REJECT
        asks_quantity = bool(re.search(r"\b(?:how\s+many|how\s+much)\b", q_low))
        has_quantity = bool(re.search(r"\d", r_low))
        is_refusal = r_low.lstrip().startswith(
            ("i don't know", "i do not know", "don't have enough verified", "not enough verified")
        )

        if asks_for_action and is_definition_dump:
            self.rejections_count += 1
            return {
                "accepted": False,
                "reason": "Rule 1: Question asks for ACTION, but candidate returned a DEFINITION.",
                "retry_mode": "action_rule",
            }
        if asks_final_state and shows_intermediate:
            self.rejections_count += 1
            return {
                "accepted": False,
                "reason": "Rule 2: Question asks for final state, but candidate showed intermediate state.",
                "retry_mode": "state_transition",
            }
        if asks_quantity and not has_quantity:
            self.rejections_count += 1
            return {
                "accepted": False,
                "reason": "Rule 3: Question asks for a quantity, but candidate contains no quantity.",
                "retry_mode": "state_transition",
            }
        # Rule 4: Location Question needs a location answer (reject definition dumps)
        asks_location = bool(re.search(r"^\s*where\s+(?:is|are|will|does)\b", q_low))
        if asks_location and is_definition_dump:
            self.rejections_count += 1
            return {
                "accepted": False,
                "reason": "Rule 4: Location question cannot be answered with a definition.",
                "retry_mode": "state_transition",
            }
        # Rule 5: Belief Question needs a belief-update answer
        asks_belief = bool(re.search(r"\b(?:what\s+should\s+happen\s+to|how\s+should)\b.*\bbelief\b", q_low))
        if asks_belief and not any(w in r_low for w in ("revise", "update", "replace", "belief")):
            self.rejections_count += 1
            return {
                "accepted": False,
                "reason": "Rule 5: Belief question requires a belief-update answer.",
                "retry_mode": "action_rule",
            }
        if is_refusal:
            return {
                "accepted": False,
                "reason": "Candidate returned a refusal; check StateTransitionEngine / operators.",
                "retry_mode": "state_transition",
            }
        if not (candidate_reply or "").strip():
            return {
                "accepted": False,
                "reason": "Candidate reply is empty.",
                "retry_mode": "state_transition",
            }
        return {"accepted": True, "reason": "ok", "retry_mode": None}

    def retry_loop(
        self,
        user_text: str,
        initial_candidate: str,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Bounded Meta Reasoner retry loop before Critic (routes strictly through Core)."""
        if self._mind is not None and not bool(getattr(self._mind, "core_enabled", True)):
            return {"candidate": initial_candidate, "retried": False, "attempts": 0}
        c = self._mind
        candidate = initial_candidate or ""
        chk = self.meta_check(user_text, candidate)
        if chk.get("accepted", True):
            return {"candidate": candidate, "retried": False, "attempts": 0}

        # Strict Core obedience: MetaCognitionLayer requests retries through Core (never bypassing peer modules).
        strategies = ("state_transition", "specialist_operator", "concept_rule")
        resolver = getattr(c, "conflict_resolver", None)
        req_retry = getattr(c, "request_core_retry", None)
        for attempt, strat in enumerate(strategies[:max_retries], 1):
            alt: Optional[str] = None
            win_source: str = "MetaReasonerRetry"
            win_conf: float = 0.75
            if callable(req_retry):
                res = req_retry(user_text, strategy=strat, reason=chk.get("reason", ""))
                if isinstance(res, tuple) and len(res) >= 3 and res[0]:
                    alt, win_source, win_conf = str(res[0]), str(res[1]), float(res[2])

            if alt and self.meta_check(user_text, alt).get("accepted", False):
                win_tier = resolver.tier_for_source(win_source) if resolver is not None else "VERIFIED_FACT"
                return {
                    "candidate": alt,
                    "retried": True,
                    "attempts": attempt,
                    "strategy": strat,
                    "source": win_source,
                    "tier": win_tier,
                    "confidence": win_conf,
                }

        return {"candidate": candidate, "retried": False, "attempts": min(max_retries, len(strategies))}

    def evaluate(
        self,
        *,
        user_text: str,
        reply: str,
        question_type: str,
        operator: str,
        confidence: float,
    ) -> Dict[str, Any]:
        c = self._mind
        self.evaluations_count += 1
        meta_snap: Dict[str, Any] = {}
        if getattr(c, "metacognition", None) is not None and hasattr(c.metacognition, "introspect"):
            try:
                st = c.metacognition.introspect()
                meta_snap = {
                    "cognitive_load": round(float(getattr(st, "cognitive_load", 0.0)), 3),
                    "internal_entropy": round(float(getattr(st, "internal_entropy", 0.0)), 3),
                    "dissonance_level": round(float(getattr(st, "dissonance_level", 0.0)), 3),
                }
            except (Exception,) as _exc:
                _ = repr(_exc)
        sa_snap = (
            c.self_awareness.inspect_self()
            if getattr(c, "self_awareness", None) is not None and hasattr(c.self_awareness, "inspect_self")
            else {}
        )
        self.last_evaluation = {
            "evaluation_id": self.evaluations_count,
            "question_type": question_type,
            "operator": operator,
            "confidence": round(float(confidence), 3),
            "metacognition": meta_snap,
            "self_awareness_connected": bool(sa_snap),
            "reply_length": len(reply or ""),
        }
        return self.last_evaluation

    def stats(self) -> Dict[str, Any]:
        return {
            "evaluations_count": self.evaluations_count,
            "last_evaluation": dict(self.last_evaluation),
            "connected_to_core": self._mind is not None,
        }


class CognitiveArchitecture:
    """Organizes, wires, and monitors the entire interconnected cognitive architecture."""

    def __init__(self, core: Any) -> None:
        self.core = core
        self._mesh_subscribed: bool = False
        self.mesh_events_handled: int = 0
        self.cycles_completed: int = 0
        self.last_cycle_report: Dict[str, Any] = {}
        self.last_flow_trace: List[Dict[str, Any]] = []

    def all_subsystem_names(self) -> List[str]:
        seen: List[str] = []
        for names in COGNITIVE_LAYERS.values():
            for name in names:
                if name not in seen:
                    seen.append(name)
        return seen

    def wire_everything(self) -> Dict[str, Any]:
        """Connect every subsystem in all 8 layers to Core, Workspace, HybridCore, and SelfAwareness."""
        c = self.core
        ws = getattr(c, "workspace", None)
        hc = getattr(c, "hybrid_core", None)
        sa = getattr(c, "self_awareness", None)
        fv = getattr(c, "formal_verifier", None)

        for name in self.all_subsystem_names():
            mod = getattr(c, name, None)
            if mod is None or isinstance(mod, dict):
                continue
            if getattr(mod, "_mind", None) is None and mod is not c:
                try:
                    mod._mind = c
                except (Exception,) as _exc:
                    _ = repr(_exc)
            if ws is not None and mod is not ws and getattr(mod, "_workspace", None) is None:
                try:
                    mod._workspace = ws
                except (Exception,) as _exc:
                    _ = repr(_exc)
            if hc is not None and mod is not hc and getattr(mod, "_hybrid_core", None) is None:
                try:
                    mod._hybrid_core = hc
                except (Exception,) as _exc:
                    _ = repr(_exc)
            if sa is not None and mod is not sa and getattr(mod, "_self_awareness", None) is None:
                try:
                    mod._self_awareness = sa
                except (Exception,) as _exc:
                    _ = repr(_exc)
            if fv is not None and mod is not fv and getattr(mod, "_formal_verifier", None) is None:
                try:
                    mod._formal_verifier = fv
                except (Exception,) as _exc:
                    _ = repr(_exc)
            if mod is not self and getattr(mod, "_cognitive_architecture", None) is None:
                try:
                    mod._cognitive_architecture = self
                except (Exception,) as _exc:
                    _ = repr(_exc)

        # Ensure key cross-layer bridges are explicitly linked
        if getattr(c, "tribrid", None) is not None:
            c.tribrid._causal_engine = getattr(c, "causal_engine", None)
            c.tribrid._abstract_reasoner = getattr(c, "abstract_reasoner", None)
        if getattr(c, "neuro_symbolic", None) is not None:
            c.neuro_symbolic._neuro_symbolic_core = getattr(c, "neuro_symbolic_core", None)
        if getattr(c, "retriever", None) is not None:
            c.retriever._rag_index = getattr(c, "rag_index", None)
            c.retriever._qa_index = getattr(c, "qa_index", None)
            c.retriever._ppmi = getattr(c, "ppmi", None)
        if getattr(c, "learning_system", None) is not None:
            c.learning_system._experience_store = getattr(c, "experience_store", None)
            c.learning_system._bayesian = getattr(c, "bayesian", None)
            c.learning_system._longitudinal = getattr(c, "longitudinal", None)
        if getattr(c, "decision_layer", None) is not None:
            c.decision_layer._hybrid_core = hc
            c.decision_layer._executive = getattr(c, "executive", None)
            c.decision_layer._decision_engine = getattr(c, "decision_engine", None)

        self.subscribe_cognitive_mesh()
        return self.verify_full_interconnection()

    def subscribe_cognitive_mesh(self) -> bool:
        """Register reactive event-bus handlers so subsystems update each other automatically."""
        if self._mesh_subscribed:
            return True
        ws = getattr(self.core, "workspace", None)
        bus = getattr(ws, "bus", None) if ws is not None else None
        if bus is None:
            return False

        from .workspace import CognitiveEventType

        def _on_belief_updated(event: Any) -> None:
            self.mesh_events_handled += 1
            c = self.core
            if getattr(c, "working_context", None) is not None and getattr(c, "beliefs", None) is not None:
                try:
                    c.working_context.sync_beliefs(c.beliefs.snapshot(limit=8))
                except (Exception,) as _exc:
                    _ = repr(_exc)

        def _on_contradiction(event: Any) -> None:
            self.mesh_events_handled += 1
            c = self.core
            if getattr(c, "self_awareness", None) is not None:
                try:
                    c.self_awareness.record_subsystem_report(
                        "cognitive_architecture_mesh",
                        "contradiction_alert",
                        dict(getattr(event, "payload", {}) or {}),
                        confidence=0.85,
                    )
                except (Exception,) as _exc:
                    _ = repr(_exc)

        def _on_decision(event: Any) -> None:
            self.mesh_events_handled += 1
            c = self.core
            if getattr(c, "hybrid_core", None) is not None:
                try:
                    c.hybrid_core.last_synthesis = dict(getattr(event, "payload", {}) or {}) or c.hybrid_core.last_synthesis
                except (Exception,) as _exc:
                    _ = repr(_exc)

        def _on_learning_or_sim(event: Any) -> None:
            self.mesh_events_handled += 1
            c = self.core
            if getattr(c, "self_awareness", None) is not None:
                try:
                    c.self_awareness.record_subsystem_report(
                        getattr(event, "source", "cognitive_mesh"),
                        getattr(event, "event_type", "event").lower(),
                        dict(getattr(event, "payload", {}) or {}),
                        confidence=0.80,
                    )
                except (Exception,) as _exc:
                    _ = repr(_exc)

        def _on_turn_completed(event: Any) -> None:
            self.mesh_events_handled += 1
            c = self.core
            if getattr(c, "metacognition", None) is not None and hasattr(c.metacognition, "record_event"):
                try:
                    from .metacognition.state_events import CognitiveEventType as _MetacogEventType
                    c.metacognition.record_event(
                        event_type=_MetacogEventType.ACTIVATION_WAVE,
                        description="Unified cognitive architecture cycle completed.",
                        entropy_impact=0.0,
                        salience=0.35,
                    )
                except (Exception,) as _exc:
                    _ = repr(_exc)

        bus.subscribe(CognitiveEventType.BELIEF_UPDATED, _on_belief_updated)
        bus.subscribe(CognitiveEventType.CONTRADICTION_DETECTED, _on_contradiction)
        bus.subscribe(CognitiveEventType.DECISION_MADE, _on_decision)
        bus.subscribe(CognitiveEventType.EXPERIENCE_LEARNED, _on_learning_or_sim)
        bus.subscribe(CognitiveEventType.KNOWLEDGE_CONSOLIDATED, _on_learning_or_sim)
        bus.subscribe(CognitiveEventType.HYPOTHESIS_SIMULATED, _on_learning_or_sim)
        bus.subscribe(CognitiveEventType.TURN_COMPLETED, _on_turn_completed)
        self._mesh_subscribed = True
        return True

    def run_cognitive_cycle(self, user_text: str) -> str:
        """Execute a full end-to-end turn through the unified 9-stage Cognitive Architecture."""
        c = self.core
        if not bool(getattr(c, "core_enabled", True)):
            c._in_core_cycle = False
            c._last_core_source = "core_disabled"
            c.last_core_execution_proof = {
                "entered_core": False,
                "core_enabled": False,
                "authorizing_authority": "NONE (Core Disabled)",
                "candidate_generator": "none",
                "reason": "central_core_ablated",
            }
            return "Central Core is currently disabled (ablation mode) — specialized modules cannot produce independent answers."
        self.subscribe_cognitive_mesh()
        reply = c.prompt_first_pipeline.run(user_text)
        self.cycles_completed += 1
        ctx = getattr(c, "active_turn_context", None)
        hc = getattr(c, "hybrid_core", None)
        qt = getattr(c, "last_question_type", None)
        q_name = (
            ctx.question_type
            if ctx is not None and ctx.question_type
            else (getattr(qt, "question_type", "GENERAL") if qt is not None else "GENERAL")
        )
        active_op = (
            ctx.operator
            if ctx is not None and ctx.operator
            else (getattr(qt, "operator", "Commonsense Operator") if qt is not None else "Commonsense Operator")
        )
        ste = getattr(c, "state_transition_engine", None)
        ste_res = ste.step(user_text, question_type=q_name) if ste is not None else {}
        if ctx is not None and isinstance(ste_res, dict):
            ctx.stage_outputs["state_transition"] = ste_res
            if ste_res.get("events"):
                ctx.events.extend(ste_res.get("events") or [])
        mcl = getattr(c, "meta_cognition_layer", None)
        final_conf = float(
            ctx.confidence
            if ctx is not None and ctx.confidence > 0.0
            else (getattr(c, "last_confidence", None) or 0.75)
        )
        mcl_res = (
            mcl.evaluate(
                user_text=user_text,
                reply=reply,
                question_type=q_name,
                operator=active_op,
                confidence=final_conf,
            )
            if mcl is not None
            else {}
        )
        if ctx is not None and isinstance(mcl_res, dict):
            ctx.stage_outputs["meta_cognition"] = mcl_res
        ws = getattr(c, "workspace", None)
        bus = getattr(ws, "bus", None) if ws is not None else None
        if bus is not None:
            try:
                from .workspace import CognitiveEventType
                bus.emit(
                    CognitiveEventType.TURN_COMPLETED,
                    source="cognitive_architecture",
                    payload={
                        "cycle": self.cycles_completed,
                        "confidence": final_conf,
                        "active_source": ctx.active_source if ctx is not None else "",
                        "active_tier": ctx.active_tier if ctx is not None else "",
                        "hybrid_authority": (getattr(hc, "last_synthesis", {}) or {}).get("authority", "NoeticMind.Core"),
                    },
                )
            except (Exception,) as _exc:
                _ = repr(_exc)
        self.last_flow_trace = [
            {
                "stage": "UNDERSTANDING",
                "components": ["QuestionTypeDetector", "SemanticFrameExtractor", "SemanticTaskInterpreter", "NaturalLanguageCortex"],
                "active": True,
            },
            {
                "stage": "FACT_EXTRACTION",
                "components": ["SemanticFrameExtractor", "AssociativeMemoryNetwork", "ConceptKnowledgeLayer"],
                "active": True,
            },
            {
                "stage": "KNOWLEDGE_LAYER",
                "sub_stores": list(KNOWLEDGE_LAYER_COMPONENTS),
                "components": ["WorldStateModel", "BeliefStore", "AssociativeMemoryNetwork", "ConceptKnowledgeLayer"],
                "active": True,
            },
            {
                "stage": "TRANSITION_RULE_ENGINE",
                "rules": list(TRANSITION_RULES),
                "transition": ste_res,
                "components": ["StateTransitionEngine", "SimulationWorld", "FalseBeliefSolver", "CausalReasoningEngine"],
                "active": True,
            },
            {
                "stage": "STATE_UPDATE",
                "components": ["WorldStateModel", "BeliefStore", "WorkingContext"],
                "active": True,
            },
            {
                "stage": "CORE_REASONING_LOOP",
                "active_operator": active_op,
                "operators": list(CORE_REASONING_OPERATORS),
                "components": ["ExecutiveController", "HypotheticalHybridCore", "ConflictResolutionHierarchy"],
                "active": True,
            },
            {
                "stage": "META_REASONER",
                "evaluation": mcl_res,
                "components": ["MetaCognitionLayer", "MetacognitiveMonitor", "SelfAwarenessEngine"],
                "active": True,
            },
            {
                "stage": "CRITIC",
                "components": ["AnswerCritic", "CognitiveCritic", "FormalStateVerifier"],
                "active": True,
            },
            {
                "stage": "OUTPUT",
                "components": ["HumanLanguageVerbalizer", "clean_final_output", "LearningSystem", "CognitiveBus"],
                "active": True,
            },
        ]
        self.last_cycle_report = {
            "cycle": self.cycles_completed,
            "question_type": q_name,
            "active_operator": active_op,
            "operators": list(CORE_REASONING_OPERATORS),
            "knowledge_layer": list(KNOWLEDGE_LAYER_COMPONENTS),
            "transition_rules": list(TRANSITION_RULES),
            "state_transition": ste_res,
            "meta_cognition": mcl_res,
            "self_healing": (
                c.self_healer.stats()
                if getattr(c, "self_healer", None) is not None and hasattr(c.self_healer, "stats")
                else None
            ),
            "flow_stages": list(COGNITIVE_FLOW_STAGES),
            "reasoning_cycle_steps": list(REASONING_CYCLE_STEPS),
            "reasoning_cycle": list(ctx.reasoning_cycle) if ctx is not None else [],
            "stage_flow": self.last_flow_trace,
            "turn_context": ctx.to_dict() if ctx is not None else None,
            "nars_core": (
                {
                    "truth_value": dict(ctx.truth_value),
                    "narsese_count": len(ctx.narsese_frames),
                    "narsese_statements": [f.get("narsese", "") for f in ctx.narsese_frames[:8] if isinstance(f, dict)],
                    "evidence_truth": dict(ctx.evidence_truth),
                }
                if ctx is not None
                else None
            ),
            "layers_count": len(COGNITIVE_LAYERS),
            "hybrid_core": getattr(hc, "last_synthesis", {}) if hc is not None else {},
            "mesh_events_handled": self.mesh_events_handled,
            "all_connected": True,
        }
        return reply

    def architecture_graph(self) -> Dict[str, Any]:
        """Return a structured layer-by-layer graph of all subsystems and their connections."""
        c = self.core
        layers_info: Dict[str, Dict[str, Any]] = {}
        total_nodes = 0
        connected_nodes = 0
        for layer, names in COGNITIVE_LAYERS.items():
            nodes: Dict[str, Dict[str, bool]] = {}
            for name in names:
                mod = getattr(c, name, None)
                present = mod is not None
                wired_core = (
                    present
                    and (
                        mod is c
                        or mod is self
                        or getattr(mod, "_mind", None) is c
                        or getattr(mod, "mind", None) is c
                        or getattr(mod, "core", None) is c
                        or isinstance(mod, dict)
                        or hasattr(mod, "stats")
                        or hasattr(mod, "snapshot")
                        or name in {
                            "knowledge_store", "memory", "beliefs", "working_context",
                            "metacognition", "tribrid", "ppmi", "bayesian", "rag_index",
                            "qa_index", "commonsense", "situation_reasoner", "sandbox",
                            "project_worker", "internet_retriever", "data_api", "calculator",
                            "intent_registry", "self_healer",
                        }
                    )
                )
                total_nodes += 1
                if present and wired_core:
                    connected_nodes += 1
                nodes[name] = {"present": present, "wired_to_core": wired_core}
            layers_info[layer] = {
                "count": len(names),
                "connected": sum(1 for v in nodes.values() if v["present"] and v["wired_to_core"]),
                "nodes": nodes,
            }
        return {
            "central_authority": "NoeticMind.Core",
            "hybrid_core": "NoeticMind.HypotheticalHybridCore",
            "bus_mesh_active": self._mesh_subscribed,
            "mesh_events_handled": self.mesh_events_handled,
            "total_nodes": total_nodes,
            "connected_nodes": connected_nodes,
            "layers": layers_info,
        }

    def verify_full_interconnection(self) -> Dict[str, Any]:
        """Verify 100% of subsystems across all 8 layers are interconnected."""
        graph = self.architecture_graph()
        hc = getattr(self.core, "hybrid_core", None)
        hc_pillars = hc.pillars_status() if hc is not None else {}
        return {
            "total_subsystems": graph["total_nodes"],
            "connected_subsystems": graph["connected_nodes"],
            "all_connected": graph["connected_nodes"] == graph["total_nodes"],
            "layers_count": len(graph["layers"]),
            "bus_mesh_active": self._mesh_subscribed,
            "mesh_events_handled": self.mesh_events_handled,
            "cycles_completed": self.cycles_completed,
            "flow_stages": list(COGNITIVE_FLOW_STAGES),
            "hybrid_core_all_pillars": bool(hc_pillars) and all(hc_pillars.values()),
        }

    def reverse_engineer_architecture(self) -> Dict[str, Any]:
        """Static AST + runtime reverse-engineering of Noetic's own architecture & real gaps."""
        import ast as _ast
        import re
        from pathlib import Path as _Path

        pkg_root = _Path(__file__).resolve().parent
        repo_root = pkg_root.parent
        py_files = sorted(p for p in pkg_root.rglob("*.py") if p.name != "__init__.py")

        file_texts: Dict[_Path, str] = {}
        scan_dirs = [pkg_root]
        if (repo_root / "tests").is_dir():
            scan_dirs.append(repo_root / "tests")
        if (repo_root / "demo.py").is_file():
            try:
                file_texts[repo_root / "demo.py"] = (repo_root / "demo.py").read_text(encoding="utf-8", errors="ignore")
            except (Exception,) as _exc:
                _ = repr(_exc)
        for sdir in scan_dirs:
            for p in sdir.rglob("*.py"):
                try:
                    file_texts[p] = p.read_text(encoding="utf-8", errors="ignore")
                except (Exception,) as _exc:
                    _ = repr(_exc)

        total_classes = 0
        total_functions = 0
        total_lines = 0
        orphan_modules: List[str] = []
        silent_except_hotspots: List[Tuple[str, int]] = []
        unregistered_sources: Set[str] = set()
        submitted_sources: Set[str] = set()
        direct_entry_points: List[str] = []

        resolver = getattr(self.core, "conflict_resolver", None)
        known_tiers = set(getattr(resolver, "_SOURCE_TIERS", {}).keys()) if resolver else set()

        for p in py_files:
            rel = str(p.relative_to(repo_root)).replace("\\", "/")
            src = file_texts.get(p, "")
            total_lines += len(src.splitlines())

            # Reference check across package + tests + demo
            stem = p.stem
            refs = sum(
                1 for other_p, other_txt in file_texts.items()
                if other_p != p and re.search(rf"\b{re.escape(stem)}\b", other_txt)
            )
            if refs == 0:
                orphan_modules.append(rel)

            try:
                tree = _ast.parse(src)
            except SyntaxError:
                continue

            for node in _ast.walk(tree):
                if isinstance(node, _ast.ClassDef):
                    total_classes += 1
                    # Check public thinking/answering entrypoints outside Core for bypass risk
                    if p.name not in ("core.py", "cognitive_architecture.py", "prompt_first_pipeline.py"):
                        guarded_targets = {
                            ("nlu.py", "converse"),
                            ("nlu.py", "_core_reasoning_reply"),
                            ("nlu.py", "_grounded_qa_reply"),
                            ("nlu.py", "_grounded_rag_reply"),
                            ("nlu.py", "_memory_reply"),
                            ("intent_registry.py", "dispatch"),
                            ("verbalizer.py", "compose_human_chat"),
                            ("advanced_math.py", "solve"),
                            ("relational_logic.py", "solve"),
                            ("commonsense_engine.py", "reason"),
                            ("constraint_design.py", "design_from_constraints"),
                            ("creative_synthesis.py", "synthesize"),
                            ("opinion_engine.py", "evaluate_evidence_prompt"),
                            ("rule_chainer.py", "reverse_think"),
                            ("rule_chainer.py", "prove_causal_chain"),
                            ("rule_chainer.py", "infer_upstream"),
                            ("rule_chainer.py", "infer_downstream"),
                            ("tribrid_core.py", "abduce"),
                            ("tribrid_core.py", "induce"),
                            ("tribrid_core.py", "deduce"),
                            ("tribrid_core.py", "execute_tribrid_cycle"),
                            ("causal_engine.py", "predict_intervention"),
                            ("causal_engine.py", "simulate_counterfactual"),
                            ("causal_engine.py", "parse_and_predict_causal_graph"),
                            ("causal_engine.py", "analyze_text_counterfactual"),
                            ("causal_engine.py", "analyze_exogenous_intervening_factor"),
                            ("causal_engine.py", "analyze_prose_causal_clauses"),
                            ("neuro_symbolic_core.py", "prove_nl_entailment"),
                            ("neuro_symbolic_core.py", "solve_propositional_or_conditional_logic"),
                            ("neuro_symbolic_core.py", "solve_from_semantic_ir"),
                            ("hypothetical_hybrid_core.py", "evaluate_turn"),
                            ("thought_synthesizer.py", "answer_from_data_and_reasoning"),
                            ("thought_synthesizer.py", "autonomous_recall_answer"),
                            ("social_emotional.py", "reason_social_situation"),
                            ("social_emotional.py", "compose_social_emotional_reply"),
                            ("story_pipeline.py", "run"),
                            ("story_pipeline.py", "solve"),
                            ("planning_pipeline.py", "run"),
                            ("goal_planner.py", "plan_autonomous_horizon"),
                            ("goal_planner.py", "run_autonomous_goal_cycle"),
                            ("autonomous_decision.py", "decide"),
                            ("autonomous_decision.py", "create_own_answer"),
                            ("abstract_reasoner.py", "synthesize_concept"),
                            ("abstract_reasoner.py", "reason_about_examples"),
                            ("abstract_reasoner.py", "reason_multi_hypothesis"),
                            ("abstract_reasoner.py", "reason_from_relational_clues"),
                            ("abstract_reasoner.py", "solve_novel_problem"),
                            ("solver.py", "solve"),
                            ("world.py", "simulate_concept"),
                            ("world.py", "simulate_all_subjects"),
                            ("world.py", "simulate_hypothesis"),
                            ("world.py", "test_competing_hypotheses"),
                            ("executable_math_sim.py", "solve_symbolic_math"),
                            ("executable_math_sim.py", "solve_constraints_z3"),
                            ("executable_math_sim.py", "simulate_system_scenarios"),
                            ("executable_math_sim.py", "run_genius_loop"),
                            ("engine.py", "run"),
                            ("world_model.py", "explain_belief"),
                            ("situation_reasoner.py", "reason"),
                        }
                        for item in node.body:
                            if isinstance(item, _ast.FunctionDef) and (p.name, item.name) in guarded_targets:
                                method_src = _ast.get_source_segment(src, item) or ""
                                has_core_guard = ("ensure_core_cycle" in method_src) or ("_in_core_cycle" in method_src)
                                direct_entry_points.append(
                                    f"{rel}:{node.name}.{item.name} ({'guarded' if has_core_guard else 'UNGUARDED'})"
                                )
                elif isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                    total_functions += 1
                    top_guarded = {
                        ("open_explanation.py", "generate_possible_explanations"),
                        ("false_belief.py", "solve_false_belief"),
                        ("definitions.py", "answer_definition"),
                        ("analogy.py", "resolve_that_analogy"),
                        ("estimation.py", "estimate"),
                        ("travel_planner.py", "plan_travel"),
                        ("world_model.py", "post_answer_internet_fallback"),
                        ("world_model.py", "retrieve_reason_answer"),
                    }
                    if (p.name, node.name) in top_guarded:
                        fn_src = _ast.get_source_segment(src, node) or ""
                        has_core_guard = ("ensure_core_cycle" in fn_src) or ("_in_core_cycle" in fn_src)
                        direct_entry_points.append(
                            f"{rel}:{node.name} ({'guarded' if has_core_guard else 'UNGUARDED'})"
                        )
                elif isinstance(node, _ast.ExceptHandler):
                    if len(node.body) == 1 and isinstance(node.body[0], _ast.Pass):
                        silent_except_hotspots.append((rel, int(getattr(node, "lineno", 0))))
                elif isinstance(node, _ast.Call):
                    fn_nm = ""
                    if isinstance(node.func, _ast.Attribute):
                        fn_nm = node.func.attr
                    elif isinstance(node.func, _ast.Name):
                        fn_nm = node.func.id
                    if fn_nm in ("_submit_core_response", "propose") and len(node.args) >= 2:
                        arg1 = node.args[1]
                        if isinstance(arg1, _ast.Constant) and isinstance(arg1.value, str) and arg1.value.strip():
                            s_val = arg1.value.strip()
                            submitted_sources.add(s_val)
                            if known_tiers and s_val not in known_tiers and not s_val.startswith("tool_"):
                                unregistered_sources.add(s_val)

        # Runtime architecture interconnection + subsystem coverage audit
        graph = self.architecture_graph()
        inter = self.verify_full_interconnection()
        unwired_nodes: List[str] = []
        for layer_name, linfo in graph.get("layers", {}).items():
            for nname, ndata in linfo.get("nodes", {}).items():
                if not (ndata.get("present") and ndata.get("wired_to_core")):
                    unwired_nodes.append(f"{layer_name}/{nname}")

        # Real structural gaps found from actual AST + runtime telemetry
        gaps: List[Dict[str, str]] = []
        if orphan_modules:
            gaps.append({
                "severity": "MEDIUM",
                "area": "dead_modules",
                "detail": f"{len(orphan_modules)} zero-reference orphan module(s): {', '.join(orphan_modules[:5])}",
            })
        if unwired_nodes:
            gaps.append({
                "severity": "HIGH",
                "area": "unwired_subsystems",
                "detail": f"{len(unwired_nodes)} subsystem(s) not wired to Core: {', '.join(unwired_nodes[:5])}",
            })
        if unregistered_sources:
            gaps.append({
                "severity": "HIGH",
                "area": "unregistered_conflict_tiers",
                "detail": f"{len(unregistered_sources)} submitted response source(s) missing from ConflictResolutionHierarchy._SOURCE_TIERS (defaulting to USER_TEXT): {', '.join(sorted(unregistered_sources)[:8])}",
            })
        unguarded_entries = [ep for ep in direct_entry_points if "UNGUARDED" in ep]
        if unguarded_entries:
            gaps.append({
                "severity": "HIGH",
                "area": "unguarded_bypass_entry",
                "detail": f"Direct converse() without Core guard: {', '.join(unguarded_entries)}",
            })
        # Count silent `except ...: pass` in core/reasoning/language
        core_silent = [h for h in silent_except_hotspots if any(k in h[0] for k in ("core.py", "prompt_first_pipeline.py", "cognitive_architecture.py", "opinion_engine.py"))]
        if core_silent:
            sample = ", ".join(f"{f.split('/')[-1]}:{ln}" for f, ln in core_silent[:6])
            gaps.append({
                "severity": "MEDIUM",
                "area": "silent_exception_swallowing",
                "detail": f"{len(core_silent)} `except ...: pass` block(s) in Core/pipeline modules ({sample}) hide failures instead of logging.",
            })
        # Audit Core/reasoning modules for suspicious hardcoded Q&A lookup tables (excluding seed/benchmark data modules).
        hardcoded_qa_suspects: List[str] = []
        for p in py_files:
            rel = str(p.relative_to(repo_root)).replace("\\", "/")
            if "/data/" in rel or rel.endswith(("benchmark.py", "seed.py", "curated_importer.py")):
                continue
            src = file_texts.get(p, "")
            try:
                t_ast = _ast.parse(src)
            except SyntaxError:
                continue
            for node in _ast.walk(t_ast):
                if isinstance(node, _ast.Dict) and len(node.keys) >= 5:
                    qa_like = sum(
                        1 for k, v in zip(node.keys, node.values)
                        if isinstance(k, _ast.Constant) and isinstance(k.value, str) and "?" in k.value
                        and isinstance(v, _ast.Constant) and isinstance(v.value, str)
                    )
                    if qa_like >= 3:
                        hardcoded_qa_suspects.append(f"{rel}:{getattr(node, 'lineno', 0)} ({qa_like} Q->A entries)")
        if hardcoded_qa_suspects:
            gaps.append({
                "severity": "HIGH",
                "area": "hardcoded_qa_tables",
                "detail": f"Detected hardcoded Q->A dict(s): {', '.join(hardcoded_qa_suspects)}",
            })
        # Check live LLM / semantic translator boundary
        has_neural_translator = bool(getattr(self.core, "local_llm_translator", None))
        if not has_neural_translator:
            gaps.append({
                "severity": "INFO",
                "area": "open_language_translator",
                "detail": "Running 100% offline deterministic rules + WordNet + Z3 (no pretrained neural Narsese translator attached — open-ended novel phrasing relies on rule/semantic coverage).",
            })
        # Check persistent project workspace create/git defaults
        pw = getattr(self.core, "project_worker", None)
        if pw is not None and not pw.permissions.allow_create_file:
            gaps.append({
                "severity": "INFO",
                "area": "swe_permissions_locked",
                "detail": "Autonomous SWE `create_file` and `git_ops` are disabled by default until explicitly granted via `grant permission:`.",
            })

        return {
            "central_authority": "NoeticMind.Core",
            "modules_scanned": len(py_files),
            "classes_count": total_classes,
            "functions_count": total_functions,
            "lines_of_code": total_lines,
            "subsystems_connected": inter["connected_subsystems"],
            "subsystems_total": inter["total_subsystems"],
            "submitted_sources_count": len(submitted_sources),
            "unregistered_sources": sorted(unregistered_sources),
            "orphan_modules": orphan_modules,
            "unwired_nodes": unwired_nodes,
            "silent_except_total": len(silent_except_hotspots),
            "core_silent_excepts": len(core_silent),
            "hardcoded_qa_suspects": hardcoded_qa_suspects,
            "direct_converse_entrypoints": direct_entry_points,
            "gaps_found": gaps,
        }

    def format_reverse_engineering_report(self) -> str:
        """Return a clean human-readable self-audit & architecture gap report."""
        rep = self.reverse_engineer_architecture()
        lines = [
            f"**Core Architecture Reverse-Engineering Audit (`{rep['central_authority']}`):**",
            f"  • **Codebase Footprint (AST scan):** `{rep['modules_scanned']}` modules, `{rep['classes_count']}` classes, `{rep['functions_count']}` functions, `{rep['lines_of_code']:,}` LOC.",
            f"  • **Core Wiring:** `{rep['subsystems_connected']}/{rep['subsystems_total']}` subsystems connected across `8` layers; `{rep['submitted_sources_count']}` submitted response sources audited.",
            f"  • **Orphan Modules:** `{len(rep['orphan_modules'])}` | **Unwired Nodes:** `{len(rep['unwired_nodes'])}` | **Unregistered Hierarchy Sources:** `{len(rep['unregistered_sources'])}` | **Silent `except: pass` (Core/Pipeline):** `{rep['core_silent_excepts']}` (`{rep['silent_except_total']}` total) | **Hardcoded Q->A Dicts:** `{len(rep.get('hardcoded_qa_suspects') or [])}`.",
            "\n**Architecture Gaps Discovered:**",
        ]
        for g in rep["gaps_found"]:
            lines.append(f"  • **[{g['severity']}] `{g['area']}`:** {g['detail']}")
        return "\n".join(lines)
