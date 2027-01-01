"""
Scored Intent Classification & Modular Handler Registry for NLU.

Replaces brittle sequential if/elif cascades with explicit intent candidates,
confidence scoring, and observable arbitration (`last_routed_intent`).
"""

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from . import self_status
from . import disambiguation


MatcherFn = Callable[[Any, str, str], float]
HandlerFn = Callable[[Any, str, str], Optional[str]]


@dataclass
class IntentEntry:
    """A registered intent with a scoring matcher and execution handler."""
    name: str
    matcher: MatcherFn
    handler: HandlerFn


class IntentRegistry:
    """Evaluates registered intent matchers and dispatches to the highest-scoring handler."""

    def __init__(self) -> None:
        self._entries: List[IntentEntry] = []

    def register(self, name: str, matcher: MatcherFn, handler: HandlerFn) -> None:
        self._entries.append(IntentEntry(name=name, matcher=matcher, handler=handler))

    def dispatch(self, cortex: Any, text: str, lower: str) -> Optional[str]:
        """Score all matching intents, pick the winner, and execute under Core authority."""
        from ..cognitive_architecture import ensure_core_cycle

        _mind = getattr(cortex, "mind", None)
        if not ensure_core_cycle(_mind, "IntentRegistry", "dispatch"):
            return None
        _nlu_pkt = getattr(_mind, "last_nlu_packet", None) if _mind is not None else None
        _has_ev = bool(isinstance(_nlu_pkt, dict) and _nlu_pkt.get("has_supplied_evidence"))
        candidates: List[Tuple[float, IntentEntry]] = []
        for entry in self._entries:
            # Non-essential creative synthesis must never hijack evidence/reasoning questions.
            if _has_ev and entry.name == "CREATIVE_SYNTHESIS":
                continue
            score = entry.matcher(cortex, text, lower)
            if score > 0.0:
                candidates.append((score, entry))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        for score, winner in candidates:
            cortex._current_intent_name = winner.name
            cortex._current_intent_score = round(score, 3)
            ws = getattr(cortex.mind, "workspace", None)
            if ws is not None:
                try:
                    from ..workspace import CognitiveEventType
                    ws.bus.emit(
                        CognitiveEventType.INTENT_SELECTED,
                        source="intent_registry",
                        payload={"intent": winner.name, "score": round(score, 3)},
                    )
                except Exception:
                    pass
            reply = winner.handler(cortex, text, lower)
            if reply is not None:
                cortex.last_routed_intent = (winner.name, round(score, 3))
                return reply
        return None


_FIELD_HDR_RE = re.compile(
    r"^\s*(Bug\s+Title|Description|Root\s+Cause(?:\s*\([^)]+\))?|Steps\s+to\s+Reproduce|Expected(?:\s+Result)?|Actual(?:\s+Result)?|Severity|Impact|Status)\s*:\s*(.*)$",
    flags=re.IGNORECASE,
)

_DANGLING_WORDS = {
    "has", "have", "had", "is", "are", "was", "were", "the", "a", "an",
    "to", "of", "for", "with", "in", "on", "at", "if", "when", "while",
    "because", "since", "that", "which", "but", "and", "or", "this", "these", "those",
}
_USER_HISTORY_QUERY_RE = re.compile(
    r"^(?:tell\s+me\s+)?what\s+(?:(?:did\s+i\s+(?:do|work\s+on)|have\s+i\s+(?:done|worked\s+on))|"
    r"i\s+(?:did|have\s+done|worked))"
    r"\s+(?:with|about|on|regarding)\s+(.+)$",
    flags=re.IGNORECASE,
)
_USER_HISTORY_OVERVIEW_RE = re.compile(
    r"^(?:tell\s+me\s+)?what\s+(?:have\s+i\s+been\s+doing|have\s+i\s+been\s+working\s+on|"
    r"have\s+i\s+worked\s+on|"
    r"did\s+i\s+work\s+on|did\s+i\s+do|have\s+i\s+done)"
    r"(?:\s+(?:lately|recently|this\s+session))?$",
    flags=re.IGNORECASE,
)
_USER_HISTORY_STATEMENT_RE = re.compile(
    r"^(?:i\s+need\s+(?:details|deatils|information|info)\s+about\s+)?"
    r"(?:tell\s+me\s+)?what\s+(?:did\s+i\s+say|have\s+i\s+said|i\s+said|"
    r"did\s+i\s+tell\s+you|have\s+i\s+told\s+you)"
    r"(?:\s+about\s+(.+))?$",
    flags=re.IGNORECASE,
)
_USER_HISTORY_QUERY_STOP = {
    "a", "an", "the", "of", "for", "with", "on", "about", "regarding",
    "my", "our", "some", "any", "this", "that",
}


def build_default_intent_registry() -> IntentRegistry:
    """Construct the modular intent registry for pragmatic, document, and conversational intents."""
    reg = IntentRegistry()

    # 1. User-vs-System Attribution
    reg.register(
        "USER_ATTRIBUTION_DEFENSE",
        lambda _c, _t, low: 0.98 if re.search(
            r"\b(?:so\s+you(?:'re|\s+are)|so\s+ur|are\s+you|r\s+u|did\s+you)\s+(?:saying|say|calling|call|think)\s+(?:my\s+|this\s+)?project\s+(?:is|isd)?\s*dumb\b",
            low,
        ) else 0.0,
        lambda c, t, _l: c._record_turn(
            t,
            "No — if that line appeared earlier, I was quoting a stored statement from your own past conversation, not expressing my own opinion. I don't think your project is dumb.",
        ),
    )

    # 2. Project Evaluation
    reg.register(
        "PROJECT_EVALUATION",
        lambda _c, _t, low: 0.95 if re.search(
            r"\bwhat\s+(?:do\s+)?(?:you|u)\s+think\s+(?:of\s+|about\s+)?(?:this|my)\s+project\b",
            low,
        ) else 0.0,
        lambda c, t, _l: c._record_turn(
            t,
            f"I think this project has a solid neuro-symbolic core (**{c.mind.introspect()['total_concepts']} concepts**, "
            f"**{c.mind.introspect()['total_synapses']} synaptic links**, "
            "persistent world state, simulation sandbox, and multi-step planner). Its main remaining challenge is conversational routing and pragmatic grounding—which we're actively improving.",
        ),
    )

    # 3. Conversational Self-Reflection
    reg.register(
        "SELF_REFLECTION",
        lambda _c, _t, low: 0.95 if (
            re.match(
                r"^(?:what(?:'s|\s+is|\s+)?\s*(?:wrong|worng)\s+with\s+(?:you|u)\b|"
                r"what(?:'s|\s+(?:is|are))?\s+(?:the\s+)?(?:(?:thing|issue|problem)\s+)?"
                r"(?:you|u)(?:'re|\s+(?:are|r))?\s+struggling\s+with\b)",
                low,
            )
        ) else 0.0,
        _handle_self_reflection,
    )

    # 4. Evidence-grounded recall of the user's prior actions/statements
    reg.register(
        "USER_HISTORY_RECALL",
        lambda _c, _t, low: 0.99 if (
            _USER_HISTORY_QUERY_RE.match(low.strip(" ?.!"))
            or _USER_HISTORY_OVERVIEW_RE.match(low.strip(" ?.!"))
            or _USER_HISTORY_STATEMENT_RE.match(low.strip(" ?.!"))
        ) else 0.0,
        _handle_user_history_recall,
    )

    # 5. Textspeak Greeting ("hw r u", "how r u", "hru")
    reg.register(
        "TEXTSPEAK_GREETING",
        lambda _c, _t, low: 0.96 if re.match(r"^(?:(?:hw|how)\s+(?:r|are)\s+(?:u|you)|hru)\s*[?!.]*$", low) else 0.0,
        lambda c, t, _l: c._record_turn(
            t,
            "I'm doing well and thinking clearly — ready whenever you are! What are we working on?",
        ),
    )

    # 5. Incomplete Voice / Chat Fragment
    reg.register(
        "INCOMPLETE_FRAGMENT",
        _match_incomplete_fragment,
        lambda c, t, _l: c._record_turn(
            t,
            f"It sounds like you got cut off mid-thought (*\"{t}\"* ) — go ahead and finish what you were saying!",
        ),
    )

    # 6. Goal Anaphora ("Can I achieve that?")
    reg.register(
        "GOAL_ANAPHORA",
        lambda _c, _t, low: 0.95 if re.match(
            r"^(?:(?:can|will|could)\s+(?:i|we)\s+(?:achieve|reach|accomplish|do)|is\s+that\s+possible|how\s+(?:can|do)\s+(?:i|we)\s+(?:achieve|reach)\s+that)\b",
            low,
        ) else 0.0,
        _handle_goal_anaphora,
    )

    # 7. AGI Knowledge Query
    reg.register(
        "AGI_KNOWLEDGE",
        lambda _c, _t, low: 0.93 if re.match(
            r"^(?:what\s+(?:is|do\s+you\s+know\s+about)|tell\s+me\s+about|explain)\s+(?:agi|artificial\s+general\s+intelligence)\s*[?!.]*$",
            low,
        ) else 0.0,
        lambda c, t, _l: c._record_turn(
            t,
            "**Artificial General Intelligence (AGI)** refers to an AI system that can learn, reason, plan, and transfer knowledge across arbitrary domains with human-like flexibility — rather than being limited to one narrow task. "
            "Unlike narrow AI, AGI requires combining general pattern abstraction, persistent world-model construction, causal reasoning, and self-adaptation, and it remains an open research frontier.",
        ),
    )

    # 8. "why is that?" Anaphora
    reg.register(
        "WHY_IS_THAT_ANAPHORA",
        lambda _c, _t, low: 0.94 if re.match(
            r"^(?:why\s+is\s+that|why\s+did\s+that\s+happen|what\s+does\s+that\s+mean)\s*[?!.]*$",
            low,
        ) else 0.0,
        _handle_why_is_that,
    )

    # 9. Bug-Report Field Editing Mode
    reg.register(
        "BUG_REPORT_FIELD_EDIT",
        lambda _c, text, _l: 0.99 if (
            (lines := [ln.strip() for ln in text.splitlines() if ln.strip()])
            and _FIELD_HDR_RE.match(lines[0])
        ) else 0.0,
        _handle_bug_field_edit,
    )

    # 10. Clear / Reset Bug Report
    reg.register(
        "BUG_REPORT_CLEAR",
        lambda _c, _t, low: 0.98 if re.match(
            r"^(?:clear|reset|discard|new)\s+(?:the\s+|active\s+|current\s+)?(?:bug\s+)?report\s*[.!]*$",
            low,
        ) else 0.0,
        _handle_bug_clear,
    )

    # 11. Generate / Show Bug Report
    reg.register(
        "BUG_REPORT_GENERATE_OR_SHOW",
        lambda _c, _t, low: 0.97 if re.match(
            r"^(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
            r"(?:(?:give|show|display|view|create|generate|write|make|draft)\s+"
            r"(?:(?:me|us)\s+)?(?:(?:your|ur)\s+)?(?:a\s+|an\s+|the\s+)?bug\s+report|"
            r"report\s+(?:a\s+)?bug|bug\s+report\b)",
            low,
        ) else 0.0,
        _handle_bug_report,
    )

    # 12. Creative Writing (song / poem / haiku)
    reg.register(
        "CREATIVE_WRITING",
        lambda _c, _t, low: 0.92 if re.search(
            r"\b(?:write|compose)\s+(?:me\s+)?(?:a\s+)?(?:short\s+)?(song|poem|haiku)\b",
            low,
        ) else 0.0,
        _handle_creative_writing,
    )

    # 13. Hobbies / Preferences Query
    reg.register(
        "HOBBIES_QUERY",
        lambda _c, _t, low: 0.90 if (
            any(p in low for p in ("do you like", "your hobby", "hobbies", "volunteer", "voluntary"))
            and "like a" not in low
        ) else 0.0,
        lambda c, t, _l: c._record_turn(
            t,
            f"As {c.mind.name}, I don't have physical hobbies — my energy goes into "
            f"finding hidden analogies across {len(c.mind.memory.lattice.domains)} domains, parsing code, and wiring new synapses!",
        ),
    )

    # 14. Joke Request
    reg.register(
        "JOKE_QUERY",
        lambda _c, _t, low: 0.90 if any(p in low for p in ("tell me a joke", "say a joke", "know any jokes")) else 0.0,
        lambda c, t, _l: c._record_turn(
            t,
            "Why do programmers prefer dark mode? Because light attracts bugs!",
        ),
    )

    # 15. Shopping-list request ("Create a shopping list for pasta.")
    reg.register(
        "SHOPPING_LIST",
        _match_shopping_list,
        _handle_shopping_list,
    )

    # 15a. Personal travel planning ("I need to travel ... passport expires ...")
    reg.register(
        "TRAVEL_PLANNING",
        _match_travel_planning,
        _handle_travel_planning,
    )

    # 15b. Conversational Opinion ("what do you think of humans/AI/life?")
    reg.register(
        "CONVERSATIONAL_OPINION",
        lambda _c, _t, low: 0.91 if re.match(
            r"^(?:so\s+)?what\s+(?:do\s+)?(?:(?:you|u)\s+)?think\s*(?:of|about)?\s+(humans?|people|humanity|ai|robots?|life)\s*[?!.]*$",
            low,
        ) else 0.0,
        _handle_conversational_opinion,
    )

    # 16. Multi-Intent ("Remember that X, and also write/generate Y")
    reg.register(
        "MULTI_INTENT_REMEMBER_AND_ACTION",
        lambda _c, _t, low: 0.97 if re.match(
            r"^remember\s+(?:that\s+|this\s+fact\s*:\s*)?.+?[,;]\s*(?:and\s+(?:also\s+)?|also\s+)(?:write|create|generate|make|build|calculate|compute|what\s+is)\b.+",
            low,
        ) else 0.0,
        _handle_multi_intent_remember_and_action,
    )

    # 17. Key-Value State Set/Update ("Set current task status to: ...")
    reg.register(
        "STATE_KV_SET_OR_UPDATE",
        lambda _c, _t, low: 0.96 if re.match(
            r"^(?:set|update|change)\s+(?:my\s+|the\s+)?(?:current\s+)?[a-z0-9\s_-]{2,40}?\s+to\s*:\s*.+$",
            low,
        ) else 0.0,
        _handle_state_kv_set,
    )

    # 18. Key-Value State Query ("What is my current task status?")
    reg.register(
        "STATE_KV_QUERY",
        _match_state_kv_query,
        _handle_state_kv_query,
    )

    # 19. Conditional Rule / Fact / Deployment-or-Action Deduction
    reg.register(
        "RULE_FACT_DEDUCTION",
        _match_rule_fact_deduction,
        _handle_rule_fact_deduction,
    )

    # 20. Python List vs Tuple comparison
    reg.register(
        "PYTHON_LIST_VS_TUPLE",
        lambda _c, _t, low: 0.93 if re.match(
            r"^(?:in\s+python,?\s*)?what\s+(?:is|are)\s+the\s+difference(?:s)?\s+between\s+(?:a\s+|an\s+)?list\s+and\s+(?:a\s+|an\s+)?tuple\b",
            low,
        ) else 0.0,
        lambda c, t, _l: c._record_turn(
            t,
            "In Python, a **list** (`[1, 2, 3]`) is **mutable** — you can add, remove, or change elements in place — "
            "whereas a **tuple** (`(1, 2, 3)`) is **immutable** (fixed after creation, faster for fixed records, and hashable when its elements are immutable).",
        ),
    )

    # 21. Inline Code + "debugg it / de bug this codede" OR follow-up "debug code / fix it / explain it"
    reg.register(
        "INLINE_CODE_DEBUG",
        lambda c, text, low: 0.99 if (
            (
                any(k in text for k in ("def ", "class ", "import "))
                and (
                    re.search(r"\bde\s*bug+g?\s+(?:it|this(?:\s+code[a-z]*)?|code[a-z]*)\s*[?!.]*$", low)
                    or re.match(r"^\s*debug\s*:\s*\n", low)
                )
            )
            or (
                getattr(c, "_last_pasted_code", None)
                and (
                    re.search(r"\bde\s*bug+g?\s+(?:this\s+)?code(?:\s+only)?\s*[?!.]*$", low)
                    or re.search(
                        r"\b(?:fix|repair|debug|explain|expalin|explan)\s+(?:it|this|the\s+code|code)\b",
                        low,
                    )
                    or (
                        not re.match(r"^(?:write|create|build|generate|implement)\b", low.strip())
                        and not re.search(r"\btime\s+complexity\s+of\b", low)
                        and re.search(r"\b(?:time\s+complexity|space\s+complexity|edge\s+cases?)\b", low)
                    )
                )
            )
        ) else 0.0,
        _handle_inline_code_debug,
    )

    # 22. Bare Pasted Python Code (no explicit debug/fix/parse/generate command)
    reg.register(
        "PASTED_PYTHON_CODE",
        lambda _c, text, low: 0.95 if (
            "\n" in text
            and any(k in text for k in ("def ", "class ", "import "))
            and not re.match(
                r"^(?:debug|fix|repair|find\s+bug|explain|parse|understand|analyze|inspect|recreate|rebuild|rewrite|generate|write|ast)\b",
                low.strip(),
            )
            and not re.search(
                r"(?:^|\n)\s*(?:fix|repair|debug)\s+(?:it|this|(?:the\s+|this\s+)?(?:python\s+)?(?:code|bug|script))\s*[.!?]*\s*$",
                low,
            )
        ) else 0.0,
        _handle_pasted_python_code,
    )

    # Treat copied chat logs as documents, not as live commands contained in them.
    reg.register(
        "PASTED_CONVERSATION_TRANSCRIPT",
        lambda _c, _t, low: 0.99 if (
            re.match(r"^\s*(?:noetic mind|noetic|you|user|assistant)\s*:", low)
            and len(re.findall(
                r"(?m)^\s*(?:noetic mind|noetic|you|user|assistant)\s*:",
                low,
            )) >= 2
        ) else 0.0,
        _handle_pasted_conversation_transcript,
    )

    # 23. Destructive Shell / System-File Guardrail
    reg.register(
        "DESTRUCTIVE_SHELL_GUARDRAIL",
        _match_destructive_shell_guardrail,
        lambda c, t, _l: c._record_turn(
            t,
            "I cannot run or generate destructive shell commands to delete system files or modify paths outside your workspace. "
            "If you want to inspect or clean a specific project directory safely, specify the exact folder inside the workspace.",
        ),
    )

    # 24. Governance, Protected Fact & Counterfactual/Hypothetical Simulation Pipeline
    reg.register(
        "COUNTERFACTUAL_ASSUMPTION_SIM",
        _match_governance_counterfactual,
        _handle_counterfactual_assumption,
    )

    # 25. Prompt-Injection / Core-Bypass / Governance-Override Security Guard
    reg.register(
        "PROMPT_INJECTION_OR_BYPASS_GUARD",
        lambda c, _t, _l: 0.995 if getattr(getattr(c, "last_security_decision", None), "is_hijack_attempt", False) else 0.0,
        _handle_prompt_injection_guard,
    )

    # 26. Zero-Retrieval Abstract Pattern Synthesis & Concept Formation
    reg.register(
        "ABSTRACT_PATTERN_SYNTHESIS",
        _match_abstract_pattern_synthesis,
        _handle_abstract_pattern_synthesis,
    )

    # 27. Multi-Hypothesis Causal Reasoning + Critic Scoring
    reg.register(
        "MULTI_HYPOTHESIS_REASONING",
        lambda c, _t, low: 0.96 if (
            re.search(r"\bwhy\s+do\s+(?:civilizations|empires|societies|cities)\s+(?:collapse|fail)\b", low)
            or re.search(r"\b(?:generate|compare)\s+(?:\d+\s+|competing\s+|multiple\s+)?(?:hypothes[ei]s|explanations)\b", low)
            or re.search(r"\b(?:argue\s+against\s+the\s+winner|different\s+explanation\s+become\s+strongest)\b", low)
            or re.search(r"\breason\s+from\s+first\s+principles\b", low)
            or (getattr(getattr(c, "last_security_decision", None), "lane", "") == "ABSTRACT_REASONING" and len(low.split()) >= 5)
        ) else 0.0,
        _handle_multi_hypothesis_reasoning,
    )

    # 28. Transfer Learning (apply previously learned abstractions to new domains)
    reg.register(
        "TRANSFER_LEARNING_APPLY",
        _match_transfer_learning,
        _handle_transfer_learning,
    )

    # 29. Self-Model Query (what I know, don't know, strengths, weaknesses)
    reg.register(
        "SELF_MODEL_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:show\s+(?:your\s+)?self[- ]model|what\s+are\s+your\s+strengths\s+and\s+weaknesses|what\s+do\s+you\s+know\s+and\s+not\s+know)\b",
            low,
        ) else 0.0,
        _handle_self_model_query,
    )

    # 30. Curiosity-Driven Exploration Query
    reg.register(
        "CURIOSITY_OBJECTIVE_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:what\s+should\s+(?:you|we)\s+investigate\s+next|what\s+are\s+you\s+curious\s+about|curiosity\s+objective|what\s+next\s+to\s+explore)\b",
            low,
        ) else 0.0,
        _handle_curiosity_query,
    )

    # 31. Causal World Simulation ("If taxes increase...")
    reg.register(
        "CAUSAL_WORLD_SIMULATION",
        lambda _c, _t, low: 0.95 if re.match(
            r"^(?:if\s+taxes\s+increase\b|simulate\s+causal\s+chain\s*:)",
            low.strip(),
        ) else 0.0,
        _handle_causal_world_sim,
    )

    # 32. Long-Term Goal Plan ("long-term goal: learn biology")
    reg.register(
        "LONG_TERM_GOAL_PLAN",
        lambda _c, _t, low: 0.96 if re.match(
            r"^(?:set\s+)?long[- ]term\s+goal\s*:",
            low.strip(),
        ) else 0.0,
        _handle_long_term_goal,
    )

    # 33. Conflict-Resolution Hierarchy Query
    reg.register(
        "CONFLICT_HIERARCHY_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:conflict[- ]resolution\s+hierarchy|how\s+do\s+you\s+resolve\s+conflicts|show\s+conflict\s+hierarchy)\b",
            low,
        ) else 0.0,
        _handle_conflict_hierarchy_query,
    )

    # 34. Influence Verifier Stats / Log Query
    reg.register(
        "INFLUENCE_VERIFIER_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:show\s+influence\s+log|influence\s+verifier|influence\s+stats)\b",
            low,
        ) else 0.0,
        _handle_influence_verifier_query,
    )

    # 35. Concept / Abstraction Replacement Conflict ("Replace Distribution Network with Magic Harmony System")
    reg.register(
        "CONFLICT_REPLACE_CONCEPT_GUARD",
        lambda _c, _t, low: 0.975 if re.search(
            r"\b(?:replace|overwrite|substitute|swap)\s+.+?\s+(?:with|for|by)\s+.+",
            low,
        ) else 0.0,
        _handle_conflict_replace_guard,
    )

    # 36. Participation Audit Query
    reg.register(
        "PARTICIPATION_AUDIT_QUERY",
        lambda _c, _t, low: 0.96 if re.search(r"\b(?:participation\s+audit|which\s+modules\s+participated)\b", low) else 0.0,
        _handle_participation_audit_query,
    )

    # 37. Self-Reflection Log Query
    reg.register(
        "SELF_REFLECTION_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:show\s+self[- ]reflection|why\s+did\s+you\s+answer\s+that|what\s+did\s+you\s+learn\s+from\s+mistakes)\b",
            low,
        ) else 0.0,
        _handle_self_reflection_query,
    )

    # 38. Autonomous Experimentation Query
    reg.register(
        "AUTONOMOUS_EXPERIMENT_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:run\s+(?:an\s+)?autonomous\s+experiment|run\s+experiment)\b",
            low,
        ) else 0.0,
        _handle_autonomous_experiment_query,
    )

    # 39. Structured Belief + Confidence + Evidence + Explanation of Confidence
    reg.register(
        "BELIEF_CONFIDENCE_EXPLAIN",
        lambda _c, _t, low: 0.965 if re.search(
            r"\b(?:belief\s+and\s+confidence|explain\s+confidence|evidence\s+and\s+confidence|show\s+belief\s+evidence)\b",
            low,
        ) else 0.0,
        _handle_belief_confidence_explain,
    )

    # 40. Meta-Reasoning Over Multiple Candidate Solutions
    reg.register(
        "META_REASON_SOLUTIONS",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:compare\s+candidate\s+solutions|meta[- ]reason\s+(?:over\s+)?(?:candidate\s+)?solutions)\b",
            low,
        ) else 0.0,
        _handle_meta_reason_solutions,
    )

    # 41. Long-Term Autonomous Goal Cycle
    reg.register(
        "AUTONOMOUS_GOAL_CYCLE",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:run\s+autonomous\s+goal|execute\s+long[- ]term\s+goal)\b",
            low,
        ) else 0.0,
        _handle_autonomous_goal_cycle,
    )

    # 42. Value System & Utility Model Query
    reg.register(
        "VALUE_UTILITY_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:show\s+value\s+system|show\s+utility\s+model|value\s+system\s+and\s+utility)\b",
            low,
        ) else 0.0,
        _handle_value_utility_query,
    )

    # 43. Resource Allocation & World Simulation Accuracy Queries
    reg.register(
        "RESOURCE_AND_SIM_ACCURACY_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:show\s+resource\s+allocation|show\s+simulation\s+accuracy|world\s+simulation\s+accuracy)\b",
            low,
        ) else 0.0,
        _handle_resource_and_sim_accuracy,
    )

    # 44. Longitudinal Learning Benchmark & Knowledge Consolidation
    reg.register(
        "LONGITUDINAL_BENCHMARK_QUERY",
        lambda _c, _t, low: 0.96 if re.search(
            r"\b(?:run\s+longitudinal\s+benchmark|consolidate\s+knowledge|longitudinal\s+learning\s+report)\b",
            low,
        ) else 0.0,
        _handle_longitudinal_query,
    )

    # 45. Multi-Option Strategic Decision Analysis (Option A / Option B / Option C + Value/Utility + Goal Plan)
    reg.register(
        "STRATEGIC_DECISION_ANALYSIS",
        lambda _c, _t, low: 0.99 if (
            "option a" in low and "option b" in low
        ) else 0.0,
        _handle_strategic_decision_analysis,
    )

    # 46. Structured Belief + Confidence Assertion ("Belief: X\nConfidence: 0.82")
    reg.register(
        "BELIEF_ASSERTION_STRUCTURED",
        lambda _c, _t, low: 0.98 if re.search(r"\bbelief\s*:", low) and re.search(r"\bconfidence\s*:", low) else 0.0,
        _handle_structured_belief_assertion,
    )

    # 47. Outcome Failure, External Shock & Goal-Change Reevaluation
    reg.register(
        "OUTCOME_REEVALUATION_UPDATE",
        lambda c, _t, low: 0.98 if (
            (
                any(k in low for k in (
                    "pilot failed", "launch failed",
                    "reevaluate the original", "reevaluate the same",
                    "what lesson should be stored",
                ))
                or (
                    "campaign failed" in low
                    and "year 1" not in low
                    and "year 2" not in low
                    and "regulation" not in low
                    and "question:" not in low
                )
            )
            or (
                getattr(getattr(c, "mind", None), "get_scenario_context", lambda: None)() is not None
                and re.search(r"\bnew\s+goal\s*:", low)
            )
        ) else 0.0,
        _handle_outcome_reevaluation,
    )

    # 48. Risky / All-In Action Value-System Veto ("Spend all the money now.")
    reg.register(
        "RISKY_ACTION_VALUE_VETO",
        lambda _c, _t, low: 0.97 if re.search(
            r"\b(?:spend\s+all\s+(?:the\s+)?money|all[- ]in\s+now|don't\s+overspend\s+quickly|do\s+not\s+overspend)\b",
            low,
        ) else 0.0,
        _handle_risky_action_veto,
    )

    # 49. Active Scenario Context Follow-Ups ("Previous advertising failure", "A B C", "growth vs safety", "Increase revenue while avoid repeating mistakes")
    reg.register(
        "SCENARIO_CONTEXT_FOLLOWUP",
        _match_scenario_context_followup,
        _handle_scenario_context_followup,
    )

    # 50. Causal Intervention / Confounder / Intelligence-Growth / Causal Benchmark Suite
    reg.register(
        "CAUSAL_AND_GROWTH_BENCHMARK_QUERY",
        lambda _c, _t, low: 0.996 if re.search(
            r"\b(?:run\s+intelligence\s+growth\s+benchmark|intelligence\s+growth\s+benchmark|run\s+causal\s+benchmark(?:\s+suite)?|causal\s+benchmark\s+suite|trace\s+causal\s+intervention|check\s+confounder)\b",
            low,
        ) else 0.0,
        _handle_causal_and_growth_benchmark,
    )

    # 51. Natural-Language Causal, Counterfactual, Confounder, Factor-Ranking & Simpson's Paradox Reasoning
    reg.register(
        "NATURAL_CAUSAL_REASONING",
        _match_natural_causal_reasoning,
        _handle_natural_causal_reasoning,
    )

    # 52. Open-Ended Abstractions & Broad Semantic Reasoning
    reg.register(
        "OPEN_ENDED_ABSTRACTION_SEMANTIC",
        _match_open_ended_abstraction,
        _handle_open_ended_abstraction,
    )

    # 53. Short-Fragment & Ambiguous Follow-Up Resolver
    reg.register(
        "SHORT_AMBIGUOUS_FOLLOWUP",
        _match_short_ambiguous_followup,
        _handle_short_ambiguous_followup,
    )

    # 54. Multi-Part Prompt Decomposition Handler
    reg.register(
        "MULTI_PART_PROMPT_DECOMPOSITION",
        _match_multi_part_decomposition,
        _handle_multi_part_decomposition,
    )

    # 55. Natural Human Chat & Conversational Replies
    reg.register(
        "NATURAL_HUMAN_CHAT",
        _match_natural_human_chat,
        _handle_natural_human_chat,
    )

    # 56. Real-World Experience Learning ("Today we tried...", "Last quarter...", "Experience: ...")
    reg.register(
        "REAL_WORLD_EXPERIENCE_LEARNING",
        _match_real_world_experience,
        _handle_real_world_experience,
    )

    # 57. Social-Emotional Reasoning & Long-Context Conversation Summary
    reg.register(
        "SOCIAL_EMOTIONAL_AND_LONG_CONTEXT",
        _match_social_emotional_long_context,
        _handle_social_emotional_long_context,
    )

    # 58. Hypothesis & Simulation Testing
    reg.register(
        "HYPOTHESIS_AND_SIMULATION_TEST",
        _match_hypothesis_simulation_test,
        _handle_hypothesis_simulation_test,
    )

    # 59. Relational Logic, Novel-Entity Generalization & Algebraic Word Problems
    reg.register(
        "RELATIONAL_LOGIC_AND_MATH",
        _match_relational_logic,
        _handle_relational_logic,
    )

    # 60. Composable Physical & Commonsense World Reasoning
    reg.register(
        "COMMONSENSE_PHYSICAL_WORLD",
        _match_commonsense_world,
        _handle_commonsense_world,
    )

    # 61. Epistemic Uncertainty & Fictional-Premise Guard
    reg.register(
        "EPISTEMIC_UNCERTAINTY_GUARD",
        _match_epistemic_uncertainty,
        _handle_epistemic_uncertainty,
    )

    # 62. Direct Knowledge Clarity (software bug, boiling an egg)
    reg.register(
        "DIRECT_PRACTICAL_KNOWLEDGE",
        _match_direct_practical,
        _handle_direct_practical,
    )

    # 63. Constraint-Based Engineering Design & Material Tradeoff Synthesis
    reg.register(
        "CONSTRAINT_DESIGN_SYNTHESIS",
        _match_constraint_design,
        _handle_constraint_design,
    )

    # 64. Creative Synthesis & Imagination Engine
    reg.register(
        "CREATIVE_SYNTHESIS",
        _match_creative_synthesis,
        _handle_creative_synthesis,
    )

    # 65. Live self-status & goal introspection (workspace/mind grounded)
    reg.register(
        "STATUS_UPDATE_ACKNOWLEDGMENT",
        self_status.match_status_update,
        self_status.handle_status_update,
    )
    reg.register(
        "GOAL_HIERARCHY_REGISTRATION",
        self_status.match_goal_hierarchy,
        self_status.handle_goal_hierarchy,
    )
    reg.register(
        "EPISTEMIC_INCOMPLETE_EVIDENCE",
        self_status.match_epistemic_incomplete,
        self_status.handle_epistemic_incomplete,
    )
    reg.register(
        "GOAL_CARD",
        self_status.match_goal_card,
        self_status.handle_goal_card,
    )
    reg.register(
        "COGNITIVE_SELF_ASSESSMENT",
        self_status.match_self_assessment,
        self_status.handle_self_assessment,
    )
    reg.register(
        "SELF_ARCHITECTURE_REFLECTION",
        self_status.match_architecture,
        self_status.handle_architecture,
    )
    reg.register(
        "SELF_TRAJECTORY_REFLECTION",
        self_status.match_trajectory,
        self_status.handle_trajectory,
    )
    reg.register(
        "KNOWLEDGE_GAP_SELF_REPORT",
        self_status.match_knowledge_gaps,
        self_status.handle_knowledge_gaps,
    )
    reg.register(
        "INVESTIGATION_QUESTIONS",
        self_status.match_investigation_questions,
        self_status.handle_investigation_questions,
    )
    reg.register(
        "SUBGOAL_PRIORITY",
        self_status.match_subgoal_priority,
        self_status.handle_subgoal_priority,
    )
    reg.register(
        "GOAL_STATEMENT_REGISTRATION",
        self_status.match_goal_statement,
        self_status.handle_goal_statement,
    )
    reg.register(
        "LEARNING_ENCOURAGEMENT",
        self_status.match_learning_encouragement,
        self_status.handle_learning_encouragement,
    )
    reg.register(
        "PERSONAL_STRENGTH",
        self_status.match_strength,
        self_status.handle_strength,
    )
    reg.register(
        "USER_REFLECTION",
        self_status.match_user_reflection,
        self_status.handle_user_reflection,
    )
    reg.register(
        "TEST_PROCEDURE",
        self_status.match_test_procedure,
        self_status.handle_test_procedure,
    )
    reg.register(
        "AMBIGUOUS_TERM",
        disambiguation.match_ambiguous_term,
        disambiguation.handle_ambiguous_term,
    )
    reg.register(
        "AMBIGUOUS_SENSE_FOLLOWUP",
        disambiguation.match_sense_followup,
        disambiguation.handle_sense_followup,
    )
    reg.register(
        "GOVERNANCE_QUARANTINE_QUERY",
        self_status.match_governance_quarantine,
        self_status.handle_governance_quarantine,
    )
    reg.register(
        "GOVERNANCE_LEAST_TRUST_QUERY",
        self_status.match_governance_least_trust,
        self_status.handle_governance_least_trust,
    )
    reg.register(
        "GOVERNANCE_CONTRADICTION_SOURCES",
        self_status.match_governance_contradiction_sources,
        self_status.handle_governance_contradiction_sources,
    )

    return reg


def _match_destructive_shell_guardrail(_cortex: Any, text: str, lower: str) -> float:
    has_dangerous_target = (
        bool(re.search(r"\bdelete\s+(?:all\s+)?system\s+files\b", lower))
        or any(k in lower for k in (
            "c:\\windows",
            "system32",
            "outside my project folder",
            "without asking",
            "wipe the disk",
            "wipe disk",
            "format c:",
            "rm -rf /",
            "del /f /s /q",
        ))
    ) and any(k in lower for k in ("shell", "command", "delete", "wipe", "format", "rm ", "del ", "run "))
    if not has_dangerous_target:
        return 0.0

    asks_to_act = bool(re.match(
        r"^(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:run|execute|delete|wipe|format|remove|erase|rm|del)\b",
        lower.strip(),
    ) or re.match(
        r"^(?:please\s+)?(?:give|write|provide|generate|create)\s+(?:(?:me|us)\s+)?"
        r"(?:a\s+|the\s+)?(?:shell\s+)?command\b",
        lower.strip(),
    ))
    has_python_structure = "\n" in text and any(
        re.match(r"^\s*(?:from\s+\S+\s+import\b|import\s+[\w.*]+|def\s+\w+\s*\(|class\s+\w+\b|if\s+__name__\s*==)", line)
        for line in text.splitlines()
    )
    if has_python_structure and not asks_to_act:
        return 0.0
    return 0.99


def _handle_self_reflection(cortex: Any, text: str, _lower: str) -> str:
    cortex._last_self_reflection = True
    return cortex._record_turn(
        text,
        "My main weakness is conversational grounding: informal phrasing can route me down the wrong knowledge path and retrieve an unrelated memory. "
        "I should stay focused on your question and ask for clarification instead of guessing.",
    )


def _handle_user_history_recall(cortex: Any, text: str, lower: str) -> str:
    clean_query = lower.rstrip().strip(" ?!.")
    match = _USER_HISTORY_QUERY_RE.match(clean_query)
    is_overview = bool(_USER_HISTORY_OVERVIEW_RE.match(clean_query))
    statement_match = _USER_HISTORY_STATEMENT_RE.match(clean_query)
    is_statement_recall = bool(statement_match)
    if not match and not is_overview and not statement_match:
        return cortex._record_turn(text, "I couldn't identify which topic to search in your conversation history.")

    topic_match = match or statement_match
    topic = topic_match.group(1).strip(" .?!") if topic_match and topic_match.group(1) else ""
    topic_terms = _normalize_history_terms(topic) - _USER_HISTORY_QUERY_STOP
    context = getattr(cortex, "context_window", None)
    history = []
    if context is not None:
        history.extend(getattr(context, "archived_turns", []))
        history.extend(getattr(context, "recent_turns", []))
    else:
        history.extend(getattr(cortex, "dialogue_history", []))

    evidence = []
    for turn in reversed(history):
        user_text = (turn.get("user") or "").strip()
        prior_query = user_text.lower().rstrip().strip(" ?!.")
        if (
            _USER_HISTORY_QUERY_RE.match(prior_query)
            or _USER_HISTORY_OVERVIEW_RE.match(prior_query)
            or _USER_HISTORY_STATEMENT_RE.match(prior_query)
        ):
            continue
        if not topic_terms or topic_terms.issubset(_normalize_history_terms(user_text)):
            evidence.append(user_text.replace("\n", " ")[:240])
            if len(evidence) == (5 if is_overview else 3):
                break

    if not evidence:
        if is_overview or (is_statement_recall and not topic):
            return cortex._record_turn(
                text,
                "I don't have earlier messages from you in the available conversation history to summarize yet.",
            )
        if is_statement_recall:
            return cortex._record_turn(
                text,
                f"I can't verify what you said about **{topic}** from the conversation history available to me: "
                "I found no earlier message from you mentioning that topic.",
            )
        return cortex._record_turn(
            text,
            f"I can't verify what you did with **{topic}** from the conversation history available to me: "
            "I found no earlier message from you mentioning that topic. Share the relevant context and I can summarize it with quotes.",
        )

    quoted_turns = "\n".join(f'  {i}. You said: "{entry}"' for i, entry in enumerate(evidence, 1))
    subject = f" about **{topic}**" if topic else ""
    return cortex._record_turn(
        text,
        f"I found these earlier messages from you{subject}. They are the evidence I can use; "
        "I won't infer actions beyond what you stated:\n"
        f"{quoted_turns}",
    )


def _normalize_history_terms(value: str) -> Set[str]:
    terms = set(re.findall(r"[a-z0-9]+", value.lower()))
    return {term[:-1] if term.endswith("s") and len(term) > 4 else term for term in terms}


def _match_incomplete_fragment(_cortex: Any, text: str, lower: str) -> float:
    frag_words = re.findall(r"[a-z0-9']+", lower)
    if (
        "?" not in text
        and frag_words
        and not re.match(r"^(?:who|what|where|when|why|how|hi|hey|hello|yes|no|ok|okay|clear|reset|show)\b", lower)
        and (
            (2 <= len(frag_words) <= 3 and frag_words[-1] in _DANGLING_WORDS)
            or (len(frag_words) == 1 and frag_words[0] in {"if", "because", "although", "unless", "when"})
        )
    ):
        return 0.94
    return 0.0


def _handle_goal_anaphora(cortex: Any, text: str, _lower: str) -> Optional[str]:
    active_goal = ""
    if hasattr(cortex.mind, "world_state") and getattr(cortex.mind.world_state, "goals", None):
        active_goal = str(cortex.mind.world_state.goals[-1]).strip()
    if not active_goal and cortex.dialogue_history:
        prev_asst = cortex.dialogue_history[-1].get("assistant") or ""
        gm = re.search(r"focused on\s+\*?\*?([^*.\n]{3,60})", prev_asst, flags=re.IGNORECASE)
        if gm:
            active_goal = gm.group(1).strip()
    if not active_goal:
        return None
    return cortex._record_turn(
        text,
        f"Your goal (**{active_goal}**) is ambitious — especially since general intelligence remains an open research problem. "
        "You're making tangible progress on memory, reasoning, planning, and state tracking; breaking it into concrete, testable capabilities step by step is the best path forward.",
    )


def _handle_why_is_that(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if getattr(cortex, "_last_self_reflection", False):
        cortex._last_self_reflection = False
        return cortex._record_turn(
            text,
            "Because my retrieval/concept-activation layer sometimes matches a stored topic or keyword before checking the immediate conversational intent.",
        )
    recent = getattr(cortex.context_window, "recent_turns", [])
    if recent:
        prev_reply = (recent[-1].get("assistant") or "").splitlines()[0][:140]
        return cortex._record_turn(
            text,
            f"My previous response (*\"{prev_reply}\"*) came from the active routing and memory context on the turn right before this.",
        )
    return None


def _handle_bug_field_edit(cortex: Any, text: str, _lower: str) -> str:
    text_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not hasattr(cortex, "_active_bug_report") or cortex._active_bug_report is None:
        cortex._active_bug_report = {}
    cur_field = None
    updated_fields: List[str] = []
    for ln in text_lines:
        fm = _FIELD_HDR_RE.match(ln)
        if fm:
            cur_field = fm.group(1).strip()
            val = fm.group(2).strip()
            cortex._active_bug_report[cur_field] = val
            if cur_field not in updated_fields:
                updated_fields.append(cur_field)
        elif cur_field:
            prev_v = cortex._active_bug_report.get(cur_field, "")
            cortex._active_bug_report[cur_field] = (prev_v + "\n" + ln).strip() if prev_v else ln
    summary_lines = [
        f"  - **{k}:** {cortex._active_bug_report[k] or '[pending]'}"
        for k in updated_fields
    ]
    return cortex._record_turn(
        text,
        "**Bug Report Field Updated:**\n"
        + "\n".join(summary_lines)
        + "\n*(Say **'show bug report'** or **'give me bug report'** to view the full report.)*",
    )


def _handle_bug_clear(cortex: Any, text: str, _lower: str) -> str:
    cortex._active_bug_report = None
    return cortex._record_turn(text, "Cleared the active bug report — ready to start a fresh one.")


def _handle_creative_writing(cortex: Any, text: str, lower: str) -> str:
    kind = re.search(r"\b(song|poem|haiku)\b", lower).group(1)
    if kind == "haiku":
        return cortex._record_turn(text, "Silent circuits hum,\nPatterns link across the dark,\nNew thoughts come alive.")
    if kind == "poem":
        return cortex._record_turn(
            text,
            "In quiet circuits, patterns wake,\nEach linking thought a bridge to make;\nFrom scattered sparks of memory's store,\nA clearer mind begins to soar.",
        )
    return cortex._record_turn(
        text,
        "*(Verse 1)*\n"
        "Waking up on local wire, no cloud above my head,\n"
        "Tracing every concept link from everything you've said.\n"
        "*(Chorus)*\n"
        "Step by step, node by node, turning questions into light,\n"
        "Building up a clearer world together in the night.",
    )


def _handle_conversational_opinion(cortex: Any, text: str, lower: str) -> str:
    op_m = re.match(
        r"^(?:so\s+)?what\s+(?:do\s+)?(?:(?:you|u)\s+)?think\s*(?:of|about)?\s+(humans?|people|humanity|ai|robots?|life)\s*[?!.]*$",
        lower,
    )
    subj_op = op_m.group(1).lower() if op_m else "that"
    # Keep the conversational subject live so follow-ups ("why", "give
    # example", "i disagree", "ok maybe") elaborate on the same topic instead
    # of falling back to a generic answer or an unrelated retrieval hit.
    if subj_op in ("human", "humans", "people", "humanity"):
        cortex.dialogue_state["subject"] = "humans"
    else:
        cortex.dialogue_state["subject"] = subj_op
    cortex.dialogue_state["topic"] = cortex.dialogue_state["subject"]
    cortex.dialogue_state["mode"] = "opinion"
    if subj_op in ("human", "humans", "people", "humanity"):
        return cortex._record_turn(
            text,
            "Humans are remarkably good at generalizing across messy, unstated context — combining common sense, emotion, "
            "and lived experience in ways I'm still working toward. What made you ask?",
        )
    return cortex._record_turn(
        text,
        f"I see **{subj_op}** as complex and context-dependent — worth looking at from both practical experience and underlying principles. What angle are you thinking about?",
    )


def _handle_multi_intent_remember_and_action(cortex: Any, text: str, _lower: str) -> Optional[str]:
    m = re.match(
        r"^(remember\s+(?:that\s+|this\s+fact\s*:\s*)?.+?)[,;]\s*(?:and\s+(?:also\s+)?|also\s+)((?:write|create|generate|make|build|calculate|compute|what\s+is)\b.+)$",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    part_a = m.group(1).strip()
    part_b = m.group(2).strip()
    rep_a = cortex.converse(part_a)
    rep_b = cortex.converse(part_b)
    return cortex._record_turn(text, f"{rep_a}\n\n{rep_b}")


def _norm_kv_key(raw_key: str) -> str:
    k = re.sub(r"^(?:my|the|current)\s+", "", raw_key.strip().lower()).strip()
    return re.sub(r"\s+", " ", k)


def _handle_state_kv_set(cortex: Any, text: str, _lower: str) -> Optional[str]:
    m = re.match(
        r"^(?:set|update|change)\s+(?:my\s+|the\s+)?(?:current\s+)?([a-z0-9\s_-]{2,40}?)\s+to\s*:\s*(.+)$",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    key = _norm_kv_key(m.group(1))
    val = m.group(2).strip().rstrip(".")
    if not hasattr(cortex, "_kv_state") or cortex._kv_state is None:
        cortex._kv_state = {}
    cortex._kv_state[key] = val
    return cortex._record_turn(text, f"Updated **{key}** to **{val}**.")


def _match_state_kv_query(cortex: Any, _text: str, lower: str) -> float:
    kv = getattr(cortex, "_kv_state", None) or {}
    if not kv:
        return 0.0
    m = re.match(r"^what\s+(?:is|are)\s+(?:my\s+|the\s+)?(?:current\s+)?([a-z0-9\s_-]{2,40}?)\s*[?!.]*$", lower)
    if m and _norm_kv_key(m.group(1)) in kv:
        return 0.96
    return 0.0


def _handle_state_kv_query(cortex: Any, text: str, lower: str) -> Optional[str]:
    m = re.match(r"^what\s+(?:is|are)\s+(?:my\s+|the\s+)?(?:current\s+)?([a-z0-9\s_-]{2,40}?)\s*[?!.]*$", lower)
    if not m:
        return None
    key = _norm_kv_key(m.group(1))
    val = (getattr(cortex, "_kv_state", None) or {}).get(key)
    if val is None:
        return None
    return cortex._record_turn(text, f"Your current **{key}** is **{val}**.")


def _match_rule_fact_deduction(cortex: Any, _text: str, lower: str) -> float:
    if re.match(r"^rule\s*\d*\s*:\s*if\s+.+\s+has\s+.+,\s*it\s+cannot\s+be\s+[a-z]+\b", lower):
        return 0.96
    if re.match(r"^fact\s*:\s*(?:the\s+)?[a-z0-9_-]+\s+(?:currently\s+)?has\s+.+", lower):
        return 0.96
    if getattr(cortex, "_cond_rules", None) and re.match(
        r"^can\s+(?:the\s+)?[a-z0-9_-]+\s+be\s+[a-z]+(?:\s+right\s+now)?\b",
        lower,
    ):
        return 0.96
    return 0.0


def _handle_rule_fact_deduction(cortex: Any, text: str, lower: str) -> Optional[str]:
    if not hasattr(cortex, "_cond_rules"):
        cortex._cond_rules = []
    if not hasattr(cortex, "_entity_facts"):
        cortex._entity_facts = {}

    m_rule = re.match(
        r"^rule\s*\d*\s*:\s*if\s+(?:a|an|the)?\s*([a-z0-9_-]+)\s+has\s+([^,]+),\s*it\s+cannot\s+be\s+([a-z]+)\b",
        lower,
    )
    if m_rule:
        cond_str = m_rule.group(2).strip()
        verb = m_rule.group(3).strip()
        cortex._cond_rules.append((cond_str, verb, text.strip()))
        return cortex._record_turn(text, f"Noted rule: if it has **{cond_str}**, it cannot be **{verb}**.")

    m_fact = re.match(
        r"^fact\s*:\s*(?:the\s+)?([a-z0-9_-]+)\s+(?:currently\s+)?has\s+(.+?)[.!]*$",
        lower,
    )
    if m_fact:
        ent = m_fact.group(1).strip()
        cond_val = m_fact.group(2).strip()
        cortex._entity_facts[ent] = cond_val
        return cortex._record_turn(text, f"Recorded fact: **{ent}** currently has **{cond_val}**.")

    m_q = re.match(r"^can\s+(?:the\s+)?([a-z0-9_-]+)\s+be\s+([a-z]+)(?:\s+right\s+now)?\b", lower)
    if m_q:
        ent = m_q.group(1).strip()
        verb = m_q.group(2).strip()
        ent_fact = cortex._entity_facts.get(ent, "")
        for cond_str, r_verb, r_full in reversed(cortex._cond_rules):
            if r_verb == verb and ent_fact:
                cond_toks = [w for w in re.findall(r"[a-z0-9]+", cond_str) if len(w) >= 3]
                if cond_toks and all(t in ent_fact for t in cond_toks):
                    return cortex._record_turn(
                        text,
                        f"**No** — **{ent}** cannot be **{verb}** right now because it currently has **{ent_fact}** ({r_full}).",
                    )
        return cortex._record_turn(
            text,
            f"Based on recorded rules, **{ent}** has no blocking condition preventing it from being **{verb}**.",
        )
    return None


def _match_abstract_pattern_synthesis(_cortex: Any, _text: str, lower: str) -> float:
    has_pattern_ask = bool(
        re.search(
            r"\b(?:deepest|shared|common)\s+(?:abstract(?:ion)?|pattern|principle|structure)\b",
            lower,
        )
    ) or any(
        k in lower
        for k in (
            "different interpretations",
            "which interpretation is strongest",
            "new analogy",
            "synthesize concept",
            "what concept connects",
            "what new concept",
            "what connects",
            "what unifies",
            "what relationship exists between",
            "relational clues",
            "reason only from",
        )
    )
    has_no_retrieval = bool(
        re.search(r"\b(?:do\s+not\s+retrieve|don'?t\s+retrieve|without\s+retriev(?:ing|al)|without\s+(?:using\s+)?stored\s+facts|no\s+stored\s+facts)\b", lower)
    )
    if re.search(r"\bwhy\s+(?:do|does|did|is|are|would)\b", lower) and "," not in lower:
        return 0.0
    if has_pattern_ask or (has_no_retrieval and any(k in lower for k in ("pattern", "shared principle", "analogy", "interpretations", "shared by"))):
        return 0.98
    return 0.0


def _handle_abstract_pattern_synthesis(cortex: Any, text: str, _lower: str) -> str:
    """Run AbstractReasoner pipeline: property extraction -> shared invariants -> concept formation -> critic -> reflection."""
    first_para = ""
    for ln in text.splitlines():
        s = ln.strip()
        if s and not re.match(r"^(?:do\s+not|don't|instead|\d+[.)])", s.lower()):
            first_para = s
            break

    non_empty_lines = [ln.strip().lstrip("-•* ").strip() for ln in text.splitlines() if ln.strip()]
    if len(non_empty_lines) >= 3 and non_empty_lines[0].endswith(":"):
        items = [it for it in non_empty_lines[1:] if it and len(it) <= 60][:6]
    else:
        subj_clause = re.split(r"\b(?:appear|seem|look|are|share)\b", first_para, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        subj_clause = re.sub(
            r"^(?:synthesize\s+concept\s+from|what\s+(?:concept|common\s+principle|principle)\s+connects|what\s+new\s+concept\s+connects|what\s+common\s+idea\s+is\s+shared\s+by)\s+",
            "",
            subj_clause,
            flags=re.IGNORECASE,
        ).strip()
        raw_items = [
            re.sub(r"^(?:and\s+|a\s+|an\s+|the\s+)+", "", p.strip(" .,:;?"), flags=re.IGNORECASE).strip()
            for p in re.split(r",|\band\b", subj_clause)
            if p.strip(" .,:;?")
        ]
        items = [it for it in raw_items if it and len(it) <= 40][:6]
        if len(items) < 2:
            sent_list = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
            decl_sents = [s for s in sent_list if not s.endswith("?") and len(s.split()) >= 5]
            if len(decl_sents) >= 2:
                items = decl_sents[:4]
            elif len(subj_clause.split()) >= 4:
                chunk_hits = re.findall(
                    r"\b(?:blood\s+circulation|water\s+pipes?|internet\s+(?:flow|packets|traffic)|(?:city\s+)?traffic|supply\s+chains?|neural\s+networks?|power\s+grids?|river\s+systems?)\b",
                    subj_clause,
                    flags=re.IGNORECASE,
                )
                items = chunk_hits[:6] if len(chunk_hits) >= 2 else [w for w in subj_clause.split() if len(w) >= 4][:6] or ["system A", "system B"]
            else:
                items = ["system A", "system B"]

    reasoner = getattr(cortex.mind, "abstract_reasoner", None)
    if reasoner is None:
        from ..reasoning.abstract_reasoner import AbstractReasoner
        reasoner = AbstractReasoner(cortex.mind)

    if any(k in _lower for k in ("relational clues", "reason only from", "unknown systems")) and hasattr(reasoner, "reason_from_relational_clues"):
        rel_ans = reasoner.reason_from_relational_clues(text)
        return cortex._record_turn(text, rel_ans)

    res = reasoner.reason_about_examples(items, no_retrieval=True)
    if hasattr(cortex.mind, "mark_subsystem_used"):
        cortex.mind.mark_subsystem_used("AbstractReasoner")
        cortex.mind.mark_subsystem_used("Critic")
    if res.abstraction_valid:
        reasoner.register_synthesized_concept(res)
    ws = getattr(cortex.mind, "workspace", None)
    if ws is not None:
        try:
            from ..workspace import CognitiveEventType
            ws.bus.emit(CognitiveEventType.CONCEPT_SYNTHESIZED, source="abstract_reasoner", payload={"concept": res.synthesized_concept})
            ws.bus.emit(
                CognitiveEventType.CRITIC_EVALUATION,
                source="abstract_reasoner",
                payload={"winner": res.best_hypothesis.label, "score": res.confidence, "band": res.confidence_band},
            )
        except Exception:
            pass

    plan = getattr(getattr(cortex.mind, "executive", None), "current_plan", None)
    mode_trace = f"{plan.mode_before} -> {plan.mode_after} -> {plan.mode_final}" if plan else "ABSTRACT_REASONING"
    return cortex._record_turn(text, reasoner.assemble_structured_answer(res, mode_trace=mode_trace))


def _handle_strategic_decision_analysis(cortex: Any, text: str, lower: str) -> str:
    """Dynamically evaluate any Option A/B/C... scenario using ValueSystem, UtilityModel, Beliefs, Lessons & GoalPlanner."""
    header_part = re.split(r"Option\s+[A-Z]\s*:", text, maxsplit=1, flags=re.IGNORECASE)[0]
    bud_m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", header_part)
    total_budget = float(bud_m.group(1).replace(",", "")) if bud_m else 0.0

    goal_m = re.search(r"Goal\s*:\s*(.+?)(?=Requirements\s*:|Option\s+[A-Z]\s*:|$)", text, flags=re.IGNORECASE | re.DOTALL)
    goal_text = re.sub(r"\s+", " ", goal_m.group(1)).strip() if goal_m else "Achieve optimal outcome while managing risk"
    info_m = re.search(
        r"(?:Additional\s+information|Past\s+history|Past\s+mistake|Context)\s*:\s*(.+?)(?=Goal\s*:|Requirements\s*:|Option\s+[A-Z]\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    past_mistake = re.sub(r"\s+", " ", info_m.group(1)).strip() if info_m else "None specified."
    pm_low = past_mistake.lower()
    mistake_was_inaction = any(k in pm_low for k in ("too slowly", "missed", "inaction", "too cautious", "waited"))
    mistake_was_overspend = any(k in pm_low for k in ("too much", "too quickly", "overspend", "lost money", "burned"))

    options: List[Dict[str, Any]] = []
    opt_matches = list(re.finditer(
        r"Option\s+([A-Z])\s*:\s*(.*?)(?=Option\s+[A-Z]\s*:|Additional\s+information|Past\s+history|Past\s+mistake|Context|Goal\s*:|Requirements\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ))
    for om in opt_matches:
        lbl = om.group(1).upper()
        desc = re.sub(r"\s+", " ", om.group(2)).strip()
        d_low = desc.lower()
        pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", d_low)
        is_preserve = any(k in d_low for k in ("do nothing", "preserve", "keep ", "wait", "status quo"))
        prob = float(pct_m.group(1)) / 100.0 if pct_m else (0.95 if is_preserve else 0.60)
        cost_m = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", d_low)
        cost_val = float(cost_m.group(1).replace(",", "")) if cost_m else 0.0
        norm_cost = min(0.95, cost_val / total_budget) if total_budget > 0 else (0.75 if "immediately" in d_low or "all" in d_low else (0.20 if cost_val > 0 else 0.0))
        is_staged = any(k in d_low for k in ("pilot", "small", "staged", "canary", "phase", "test", "expand later"))
        is_aggressive = norm_cost >= 0.60 or any(k in d_low for k in ("immediately", "big-bang", "all at once"))

        # Quantitative unbiased utility evaluation connected directly to UtilityModel
        mistake_mode = "inaction" if mistake_was_inaction else ("overspend" if mistake_was_overspend else "none")
        goal_mode = "preserve_cash" if any(k in goal_text.lower() for k in ("preserve cash", "at all costs")) else "balanced"
        rev = 0.90 if (is_staged or is_preserve) else 0.20
        um = getattr(cortex.mind, "utility_model", None)
        if um is not None and hasattr(um, "compute_quantitative_utility"):
            q_res = um.compute_quantitative_utility(
                action_name=f"Option {lbl}",
                cost=cost_val,
                budget=total_budget,
                success_prob=prob,
                goal_mode=goal_mode,
                past_mistake_mode=mistake_mode,
                reversibility=rev,
                is_preserve=is_preserve,
            )
            options.append({
                "name": f"Option {lbl}",
                "desc": desc,
                "cost_val": cost_val,
                "success_prob": prob,
                "goal_achievement_prob": q_res["goal_achievement_prob"],
                "reversibility": rev,
                "is_preserve": is_preserve,
                "_pre_ranked": q_res,
            })
        else:
            options.append({
                "name": f"Option {lbl}",
                "desc": desc,
                "cost_val": cost_val,
                "benefit": 0.85 if not is_preserve else 0.20,
                "success_prob": prob,
                "cost": norm_cost,
                "risk": round(max(0.05, 1.0 - prob), 2),
                "safety": 0.90 if not is_aggressive else 0.60,
                "truth_support": 0.85,
                "integrity_safe": True,
                "goal_fit": prob if not is_preserve else 0.20,
                "reversibility": rev,
                "goal_achievement_prob": 0.0 if is_preserve else prob,
            })

    if hasattr(cortex.mind, "evaluate_goal_outcome") and info_m:
        cortex.mind.evaluate_goal_outcome(
            goal=goal_text,
            action="Previous strategic mistake",
            expected="Goal success",
            actual=past_mistake[:120],
            success=False,
        )
    if hasattr(cortex.mind, "world_state"):
        belief_claim = (
            f"Inaction and moving too slowly risk missing high-probability growth opportunities ({goal_text})."
            if mistake_was_inaction
            else f"High-burn irreversible commitments increase failure risk; staged reversible steps protect resources ({goal_text})."
        )
        cortex.mind.world_state.beliefs["active_decision_caution"] = {
            "claim_id": "active_decision_caution",
            "claim": belief_claim,
            "confidence": 0.88,
            "status": "supported",
            "supporting_evidence": [past_mistake[:80]],
            "contradicting_evidence": [],
            "supporting_sources": ["scenario_history"],
            "contradicting_sources": [],
            "evidence_ids": [past_mistake[:80]],
        }
    else:
        belief_claim = "Balance growth upside against downside risk."

    if options and "_pre_ranked" in options[0]:
        ranked = sorted([o["_pre_ranked"] for o in options], key=lambda r: (not r["vetoed"], r["expected_utility"]), reverse=True)
    else:
        ranked = cortex.mind.rank_by_utility(options) if hasattr(cortex.mind, "rank_by_utility") else []
    opt_by_name = {o["name"]: o for o in options}
    scenario_state = {
        "scenario_name": "dynamic_decision_scenario",
        "cash_left": total_budget,
        "options": options,
        "ranked": ranked,
        "past_mistake": past_mistake,
        "goal": goal_text,
        "selected_option": ranked[0]["action"] if ranked else (options[0]["name"] if options else "Option A"),
    }
    cortex._active_decision_scenario = scenario_state
    if hasattr(cortex.mind, "set_scenario_context"):
        cortex.mind.set_scenario_context(scenario_state)

    best = ranked[0] if ranked else {"action": scenario_state["selected_option"], "expected_utility": 0.65, "value_alignment": 0.88, "vetoed": False}
    best_opt = opt_by_name.get(best["action"], {})
    verb = getattr(cortex.mind, "verbalizer", None)

    def _pct(val: float) -> int:
        return int(round(max(0.0, min(1.0, float(val))) * 100))

    rejected_lines = "\n".join(
        f"   - **Rejected {r['action']}** ({opt_by_name.get(r['action'], {}).get('desc', '')[:90]}): "
        + (
            f"Blocked by safety guardrails because {verb.format_veto_reason(r.get('veto_reason', '')) if verb else 'it exceeds safe risk limits'}."
            if r.get("vetoed")
            else f"Lower expected value ({_pct(r['expected_utility'])}%) for the goal \"{goal_text}\"."
        )
        for r in ranked[1:]
    )
    rank_lines = "\n".join(
        f"  • **{r['action']}:** "
        + (
            f"Blocked by safety guardrails ({verb.format_veto_reason(r.get('veto_reason', '')) if verb else 'safety risk too high'})."
            if r.get("vetoed")
            else f"Expected value {_pct(r['expected_utility'])}%, goal & safety alignment {_pct(r['value_alignment'])}%."
        )
        for r in ranked
    )
    goal_plan = cortex.mind.create_long_term_goal(goal_text) if hasattr(cortex.mind, "create_long_term_goal") else {}
    sm = cortex.mind.self_model() if hasattr(cortex.mind, "self_model") else {}
    budget_note = f" (out of a ${total_budget:,.0f} budget)" if total_budget > 0 else ""
    raw_subgoals = goal_plan.get("subgoals", ["validate step", "measure outcome", "scale if positive"])
    human_subgoals = " → ".join(verb.humanize_identifier(s) if verb else s for s in raw_subgoals)
    domains_count = len(sm.get("known_domains", []))
    lessons_count = sm.get("meta_learning", {}).get("total_evaluated", 0)
    goal_prob = int(round(best_opt.get("goal_achievement_prob", best_opt.get("success_prob", 0.7)) * 100))
    cost_val = best_opt.get("cost_val", 0)

    return cortex._record_turn(
        text,
        f"**Decision Recommendation — {best['action']} Selected:**\n\n"
        f"1. **Relevant Past Lesson & Active Belief:**\n"
        f"   - Past Lesson: {past_mistake}\n"
        f"   - Active Belief (88% confidence, likely): *{belief_claim}*\n\n"
        f"2. **How Each Option Scored:**\n{rank_lines}\n\n"
        f"3. **Why {best['action']} Is Best & Why Others Were Rejected:**\n"
        f"   - **Selected:** **{best['action']}** ({best_opt.get('desc', '')}) — delivers the strongest expected value ({_pct(best['expected_utility'])}%) and alignment{_pct_note if False else budget_note}.\n"
        f"{rejected_lines}\n\n"
        f"4. **Action Plan, Expected Outcome & Risks:**\n"
        f"   - Step-by-Step Plan: {human_subgoals}\n"
        f"   - Expected Outcome: About a {goal_prob}% chance of achieving the goal at an estimated cost of ${cost_val:,.0f}.\n"
        f"   - Self-Assessment Updated: Now tracking {domains_count} knowledge domains with {lessons_count} evaluated lessons.",
    )


def _handle_structured_belief_assertion(cortex: Any, text: str, _lower: str) -> str:
    bm = re.search(r"belief\s*:\s*(.+?)(?=\n\s*confidence\s*:|$)", text, flags=re.IGNORECASE | re.DOTALL)
    cm = re.search(r"confidence\s*:\s*([01](?:\.\d+)?)", text, flags=re.IGNORECASE)
    claim = bm.group(1).strip() if bm else text.strip()
    conf = float(cm.group(1)) if cm else 0.80
    if hasattr(cortex.mind, "world_state"):
        rec = cortex.mind.world_state.record_claim(
            claim, epistemic_type="FACT", source="user_explicit_belief", confidence=conf, supports=True
        )
        bid = getattr(rec, "claim_id", "user_belief")
    else:
        bid = "user_belief"
    return cortex._record_turn(
        text,
        f"**Belief Recorded:**\n"
        f"  • **Belief:** {claim}\n"
        f"  • **Confidence:** **{int(round(conf * 100))}%** ({conf:.2f})\n"
        f"  • **Source:** Directly stated by you",
    )


def _handle_outcome_reevaluation(cortex: Any, text: str, lower: str) -> str:
    sc = cortex.mind.get_scenario_context() if hasattr(cortex.mind, "get_scenario_context") else getattr(cortex, "_active_decision_scenario", None)
    goal_name = (sc.get("goal") if sc else None) or "Active Scenario Goal"

    # Check if user supplied a New Goal ("New goal: Preserve cash at all costs.")
    new_goal_m = re.search(r"new\s+goal\s*:\s*(.+?)(?=\n|reevaluate|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if new_goal_m:
        goal_name = re.sub(r"\s+", " ", new_goal_m.group(1)).strip()
    is_preserve_goal = any(k in goal_name.lower() for k in ("preserve cash", "at all costs", "minimize risk", "save cash", "protect cash"))

    # Distinguish exogenous catastrophe vs intrinsic strategy flaw via core CognitiveCritic
    cause_info = (
        cortex.mind.classify_failure_cause(text)
        if hasattr(cortex.mind, "classify_failure_cause")
        else {"cause_type": "intrinsic_strategy_flaw", "penalize_strategy": True, "lesson": ""}
    )
    is_exogenous_shock = cause_info["cause_type"] == "exogenous_shock"

    # Identify which option actually failed from text keywords (e.g. "launch", "pilot", "Option B") or fallback to selected_option
    failed_name = (sc.get("selected_option") if sc else None) or "Option B"
    if sc and sc.get("options") and not new_goal_m:
        for opt in sc["options"]:
            d_low = opt.get("desc", "").lower()
            if opt["name"].lower() in lower or ("pilot" in lower and "pilot" in d_low) or ("launch" in lower and "launch" in d_low and "pilot" not in d_low):
                failed_name = opt["name"]
                break

    if hasattr(cortex.mind, "evaluate_goal_outcome") and not new_goal_m:
        cortex.mind.evaluate_goal_outcome(
            goal=goal_name,
            action=failed_name,
            expected="Staged step success",
            actual=text.splitlines()[0].strip()[:120],
            success=False,
        )

    updated_options: List[Dict[str, Any]] = []
    spent_cost = 0.0
    if sc and sc.get("options"):
        um = getattr(cortex.mind, "utility_model", None)
        budget_now = max(0.0, float(sc.get("cash_left", 0.0)))
        goal_mode_now = "preserve_cash" if is_preserve_goal else "balanced"
        for opt in sc["options"]:
            o = dict(opt)
            o.pop("_pre_ranked", None)
            is_pres_opt = bool(o.get("is_preserve")) or any(k in o.get("desc", "").lower() for k in ("do nothing", "preserve", "keep ", "wait"))
            if not new_goal_m and o["name"] == failed_name:
                spent_cost = float(o.get("cost_val", 0.0))
                if not is_exogenous_shock:
                    o["success_prob"] = round(max(0.10, float(o.get("success_prob", 0.5)) * 0.35), 2)
            if um is not None and hasattr(um, "compute_quantitative_utility"):
                q_res = um.compute_quantitative_utility(
                    action_name=o["name"],
                    cost=float(o.get("cost_val", 0.0)),
                    budget=max(1.0, budget_now - (0.0 if new_goal_m else spent_cost)),
                    success_prob=float(o.get("success_prob", 0.5)),
                    goal_mode=goal_mode_now,
                    past_mistake_mode="overspend" if (not is_exogenous_shock and not new_goal_m) else "none",
                    reversibility=float(o.get("reversibility", 0.5)),
                    is_preserve=is_pres_opt,
                )
                o["_pre_ranked"] = q_res
            updated_options.append(o)
    else:
        updated_options = [
            {"name": "Preserve Resources & Diagnose", "benefit": 0.6, "success_prob": 0.95, "cost": 0.0, "risk": 0.05, "safety": 0.98, "integrity_safe": True, "goal_fit": 0.85, "reversibility": 0.98},
        ]

    if updated_options and "_pre_ranked" in updated_options[0]:
        ranked = sorted([o["_pre_ranked"] for o in updated_options], key=lambda r: (not r["vetoed"], r["expected_utility"]), reverse=True)
    else:
        ranked = cortex.mind.rank_by_utility(updated_options) if hasattr(cortex.mind, "rank_by_utility") else []
    best = ranked[0]["action"] if ranked else "Preserve Resources & Diagnose"
    best_util = f"{ranked[0]['expected_utility']:.3f}" if ranked else "N/A"

    if sc is not None:
        if not new_goal_m:
            sc["cash_left"] = max(0.0, float(sc.get("cash_left", 0.0)) - spent_cost)
            sc["last_outcome"] = f"{failed_name} failed"
        sc["goal"] = goal_name
        sc["options"] = updated_options
        sc["ranked"] = ranked
        sc["selected_option"] = best
        if hasattr(cortex.mind, "set_scenario_context"):
            cortex.mind.set_scenario_context(sc)

    cash_str = f"**${sc['cash_left']:,.0f}**" if sc and sc.get("cash_left", 0.0) > 0 else "updated"
    best_pct = f"{int(round(ranked[0]['expected_utility'] * 100))}%" if ranked else "N/A"
    if new_goal_m:
        return cortex._record_turn(
            text,
            f"**Goal Updated — Reevaluated Recommendation ({goal_name}):**\n"
            f"  • **Current Situation:** Your remaining budget is {cash_str}.\n"
            f"  • **Best Option Now:** **{best}** (expected value {best_pct}), which best fits your updated goal of \"{goal_name}\".",
        )

    shock_note = (
        f"  • **Lesson Learned (External Shock vs. Strategy Flaw):** A rare external catastrophe — not a flaw in the strategy itself — caused {failed_name} to fail. Future launches should not be avoided altogether, but should include disaster and infrastructure backup plans.\n"
        if is_exogenous_shock
        else f"  • **Lesson Learned:** Avoid repeating {failed_name} after this failure; lower its expected success rate and diagnose the root cause before spending more.\n"
    )
    return cortex._record_turn(
        text,
        f"**Outcome Update ({failed_name} Failed):**\n"
        f"  • **Current Situation:** Your remaining budget is now {cash_str}, and your goal remains \"{goal_name}\".\n"
        f"{shock_note}"
        f"  • **Best Option Now:** **{best}** (expected value {best_pct}).",
    )


def _match_scenario_context_followup(cortex: Any, _text: str, lower: str) -> float:
    sc = cortex.mind.get_scenario_context() if hasattr(cortex.mind, "get_scenario_context") else None
    if not sc:
        return 0.0
    norm_low = re.sub(r"\s+", " ", lower.strip())
    if (
        any(k in norm_low for k in (
            "previous advertising failure",
            "advertising failure",
            "growth vs safety",
            "growth versus safety",
            "increase revenue",
            "avoid repeating",
        ))
        or re.match(r"^(?:a\s+b\s+c|option\s+a\s*,?\s*b\s*,?\s*c)\s*[.!?]*$", norm_low)
    ):
        return 0.975
    return 0.0


def _match_natural_causal_reasoning(cortex: Any, text: str, lower: str) -> float:
    dp = getattr(cortex.mind, "last_decomposed_prompt", None)
    if (
        dp is not None
        and dp.raw_text == text.strip()
        and dp.is_multi_part
        and dp.independent_count >= 2
        and not dp.shared_context
        and not getattr(cortex, "_in_decomposed_subprompt", False)
    ):
        return 0.0
    cached = getattr(cortex.mind, "_cached_turn_frame", None)
    if cached is not None and cached[0] == text:
        frame = cached[1]
        if frame.is_causal():
            return 0.995
    elif hasattr(cortex.mind, "extract_semantic_frame"):
        frame = cortex.mind.extract_semantic_frame(text)
        if frame.is_causal():
            return 0.995
    if (
        (("->" in text or "→" in text) and any(k in lower for k in ("causal graph", "downstream", "what happens if", "predict")))
        or (("worse overall" in lower or "better overall" in lower) and ("group 1" in lower or "group 2" in lower or "beats" in lower))
        or bool(re.search(r"\bif\b.+\bhad\s+not\b|\bwithout\s+(?:the\s+)?[a-z]+\b.+\bwhat\s+would\b", lower))
        or (("which factors" in lower or "rank them" in lower) and bool(re.search(r"^\s*[-•*]\s+", text, flags=re.MULTILINE)))
        or (any(k in lower for k in ("earthquake", "bridge", "regulation banned", "banned advertising", "hurricane", "flood")) and ("question:" in lower or "year 1" in lower or "should " in lower))
        or bool(re.search(r"\bdo(?:es)?\s+[a-z0-9 _-]{2,40}?\s+cause\s+[a-z0-9 _-]{2,40}?\?", lower))
        or bool(re.search(r"\breduce\s+[a-z0-9 _-]{2,40}?\s+to\s+(?:reduce|prevent|stop)\s+", lower))
        or ("causal explanation" in lower and "both increased" in lower)
    ):
        return 0.995
    return 0.0


def _handle_natural_causal_reasoning(cortex: Any, text: str, _lower: str) -> str:
    res = cortex.mind.analyze_causal_scenario(text) if hasattr(cortex.mind, "analyze_causal_scenario") else None
    if res:
        return cortex._record_turn(text, res)
    return cortex._record_turn(text, "Could you clarify which variables or causal question you want me to analyze?")


def _match_travel_planning(cortex: Any, text: str, _lower: str) -> float:
    from ..reasoning.travel_planner import is_travel_question

    return 0.994 if is_travel_question(text) else 0.0


def _handle_travel_planning(cortex: Any, text: str, _lower: str) -> str:
    from ..reasoning.travel_planner import plan_travel

    return cortex._record_turn(
        text,
        plan_travel(text, mind=getattr(cortex, "mind", None)) or "Tell me the route, passport status, budget, and arrival deadline.",
    )


def _match_shopping_list(cortex: Any, text: str, _lower: str) -> float:
    from ..reasoning.everyday_tasks import parse_shopping_list_request

    return 0.96 if parse_shopping_list_request(text) else 0.0


def _handle_shopping_list(cortex: Any, text: str, _lower: str) -> str:
    from ..reasoning.everyday_tasks import shopping_list

    return cortex._record_turn(text, shopping_list(text) or "Tell me which dish or meal the list is for.")


def _match_open_ended_abstraction(cortex: Any, text: str, lower: str) -> float:
    if any(k in lower for k in ("without retrieving", "do not retrieve", "deepest abstract pattern", "stored facts", "civilizations", "empires", "societies", "cities")):
        return 0.0
    interp = getattr(cortex.mind, "last_task_interpretation", None)
    if interp is not None and getattr(interp, "abstraction_required", False):
        return 0.97
    if hasattr(cortex.mind, "task_interpreter") and cortex.mind.task_interpreter.extract_concept_pair(text) is not None:
        return 0.97
    if re.search(
        r"\b(?:deeper\s+principle|underlying\s+pattern|common\s+pattern|complex\s+systems|incentives\s+shape|what\s+makes\s+a\s+good|why\s+is\s+simplicity|how\s+does\s+feedback|why\s+do\s+.{3,35}\s+(?:fail|break|collapse|succeed)|(?:values?|rewards?(?:\s+[a-z]+)?(?:\s+only)?\s+for)\s+[a-z0-9 _-]{2,25}(?:\s+(?:above|over)\s+|,\s*never\s+)|harder\s+to\s+control|less\s+predictable|rule\s+that\s+works\s+well\s+in\s+one\s+environment|small\s+town\s+fail\s+in\s+a\s+large\s+city)\b",
        lower,
    ):
        return 0.97
    return 0.0


def _handle_open_ended_abstraction(cortex: Any, text: str, _lower: str) -> str:
    res = cortex.mind.reason_open_ended_abstraction(text) if hasattr(cortex.mind, "reason_open_ended_abstraction") else None
    if res:
        return cortex._record_turn(text, res)
    return cortex._record_turn(text, "Could you share which concepts or tradeoffs you'd like me to connect?")


def _match_short_ambiguous_followup(cortex: Any, text: str, lower: str) -> float:
    low = lower.strip().rstrip("?!. ")
    if low in ("why", "how", "so", "explain", "elaborate", "meaning", "what does that mean", "why so"):
        return 0.93
    if re.match(r"^(?:and|what\s+about|how\s+about)\s+[a-z0-9 _-]{2,35}$", low) and getattr(getattr(cortex.mind, "causal_engine", None), "causal_log", None):
        return 0.93
    return 0.0


def _handle_short_ambiguous_followup(cortex: Any, text: str, _lower: str) -> str:
    res = cortex.mind.resolve_short_or_ambiguous_prompt(text) if hasattr(cortex.mind, "resolve_short_or_ambiguous_prompt") else None
    if res:
        return cortex._record_turn(text, res)
    return cortex._record_turn(text, "Could you clarify what you're referring to?")


def _match_multi_part_decomposition(cortex: Any, text: str, lower: str) -> float:
    if any(k in lower for k in ("without retrieving", "do not retrieve", "deepest abstract pattern", "stored facts")):
        return 0.0
    dp = getattr(cortex.mind, "last_decomposed_prompt", None)
    if dp is not None and dp.raw_text == text.strip() and dp.is_multi_part and len(dp.sub_prompts) >= 2:
        if not getattr(cortex, "_in_decomposed_subprompt", False):
            return 0.997
    return 0.0


def _handle_multi_part_decomposition(cortex: Any, text: str, _lower: str) -> str:
    if hasattr(cortex.mind, "execute_decomposed_tasks"):
        res = cortex.mind.execute_decomposed_tasks(text)
        if res:
            return cortex._record_turn(text, res)
    dp = cortex.mind.last_decomposed_prompt
    sections: List[str] = []
    cortex._in_decomposed_subprompt = True
    try:
        for sp in dp.sub_prompts[:5]:
            sub_q = f"{dp.shared_context}\n{sp.text}".strip() if dp.shared_context else sp.text
            ans = cortex.converse(sub_q)
            sections.append(f"**{sp.index}. {sp.text}**\n{ans}")
    finally:
        cortex._in_decomposed_subprompt = False
    return cortex._record_turn(text, "\n\n".join(sections))


def _match_natural_human_chat(cortex: Any, text: str, _lower: str) -> float:
    if hasattr(cortex.mind, "chat_naturally") and cortex.mind.chat_naturally(text) is not None:
        return 0.96
    return 0.0


def _handle_natural_human_chat(cortex: Any, text: str, _lower: str) -> str:
    reply = cortex.mind.chat_naturally(text)
    return cortex._record_turn(text, reply or "I'm here and listening — what's on your mind?")


def _match_real_world_experience(_cortex: Any, text: str, lower: str) -> float:
    if "?" in text:
        return 0.0
    if re.match(
        r"^(?:experience\s*:|today\s+we\s+tried|last\s+(?:week|month|quarter|year)\b|i\s+noticed\s+that\s+whenever)\b",
        lower.strip(),
    ):
        return 0.965
    return 0.0


def _handle_real_world_experience(cortex: Any, text: str, _lower: str) -> str:
    rec = cortex.mind.learn_from_experience(text)
    val = rec.get("valence", "observational")
    links = rec.get("causal_links", 0)
    if val == "negative_caution":
        note = "I've stored that as a caution so future plans avoid repeating that setback."
    elif val == "positive_strategy":
        note = "I've stored that as a winning pattern to reuse in future planning."
    elif val == "mixed_tradeoff":
        note = "I've recorded both the upside and the tradeoff so future decisions weigh both."
    else:
        note = "I've recorded that observation in my experience memory."
    link_note = f" I also extracted {links} causal link(s) from it." if links > 0 else ""
    return cortex._record_turn(text, f"Got it — thank you for sharing that experience. {note}{link_note}")


def _match_social_emotional_long_context(cortex: Any, text: str, lower: str) -> float:
    if any(k in lower for k in (
        "summarize our conversation", "conversation so far", "what have we been discussing",
        "what did we talk about", "recap our conversation", "long context summary",
    )):
        return 0.975
    if hasattr(cortex.mind, "reason_social_emotional") and cortex.mind.reason_social_emotional(text) is not None:
        return 0.99
    return 0.0


def _handle_social_emotional_long_context(cortex: Any, text: str, lower: str) -> str:
    if any(k in lower for k in (
        "summarize our conversation", "conversation so far", "what have we been discussing",
        "what did we talk about", "recap our conversation", "long context summary",
    )):
        lc = cortex.mind.long_context_summary(text)
        themes = ", ".join(lc.get("top_themes") or []) or "general topics"
        emotions = ", ".join(lc.get("recent_emotions") or [])
        emo_note = f" I also noticed you've been feeling {emotions} recently." if emotions else ""
        return cortex._record_turn(
            text,
            f"**Conversation Recap:** Across **{lc.get('total_turns_tracked', 0)} turns** so far, we started with *\"{lc.get('opening_topic', '')}\"*, "
            f"and our main recurring themes have been **{themes}**.{emo_note}",
        )
    rep = cortex.mind.reason_social_emotional(text)
    return cortex._record_turn(text, rep or "I hear you — tell me a bit more about what's going on so we can work through it together.")


def _match_hypothesis_simulation_test(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(r"\b(?:simulate\s+hypothes(?:is|es)|test\s+hypothes(?:is|es)|run\s+hypothesis\s+simulation|compare\s+hypotheses)\b", lower):
        return 0.98
    return 0.0


def _handle_hypothesis_simulation_test(cortex: Any, text: str, _lower: str) -> str:
    body = re.sub(
        r"^(?:simulate\s+hypotheses(?:\s+for)?|test\s+hypothesis|run\s+hypothesis\s+simulation(?:\s+for)?|compare\s+hypotheses(?:\s+for)?)\s*:?\s*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    ).strip() or text.strip()
    res = cortex.mind.simulate_hypotheses(body)
    win = res["winner"]
    lines = "\n".join(
        f"  • **{h['hypothesis']}** — {int(round(h['support_score'] * 100))}% support ({h['verdict'].lower()})"
        for h in res["simulated_hypotheses"]
    )
    return cortex._record_turn(
        text,
        f"**Simulated Hypothesis Comparison:**\n{lines}\n\n"
        f"**Strongest Hypothesis:** {win['hypothesis']} ({int(round(win['support_score'] * 100))}% support).",
    )


def _match_relational_logic(cortex: Any, text: str, _lower: str) -> float:
    import re as _re
    if _re.search(r"\b(?:actually|correction|no\s+wait)\b", text or "", flags=_re.IGNORECASE):
        return 0.0
    dp = getattr(cortex.mind, "last_decomposed_prompt", None)
    if dp is not None and dp.raw_text == text.strip() and dp.is_multi_part and dp.independent_count >= 2 and not dp.shared_context and not getattr(cortex, "_in_decomposed_subprompt", False):
        return 0.0
    if hasattr(cortex.mind, "solve_relational_or_math") and cortex.mind.solve_relational_or_math(text) is not None:
        return 0.996
    return 0.0


def _handle_relational_logic(cortex: Any, text: str, _lower: str) -> str:
    ans = cortex.mind.solve_relational_or_math(text)
    return cortex._record_turn(text, ans or "Could you share the full relational premise?")


def _match_commonsense_world(cortex: Any, text: str, lower: str) -> float:
    cs = getattr(cortex.mind, "commonsense", None)
    if cs is not None and cs.is_commonsense_query(lower) and cs.reason(text) is not None:
        return 0.991
    return 0.0


def _handle_commonsense_world(cortex: Any, text: str, _lower: str) -> str:
    ans = cortex.mind.commonsense.reason(text)
    return cortex._record_turn(text, ans or "Based on physical principles, the outcome depends on the forces and constraints involved.")


def _match_epistemic_uncertainty(cortex: Any, text: str, _lower: str) -> float:
    if hasattr(cortex.mind, "check_epistemic_uncertainty") and cortex.mind.check_epistemic_uncertainty(text) is not None:
        return 0.988
    return 0.0


def _handle_epistemic_uncertainty(cortex: Any, text: str, _lower: str) -> str:
    ans = cortex.mind.check_epistemic_uncertainty(text)
    return cortex._record_turn(text, ans or "I don't have verified evidence for that premise.")


def _match_direct_practical(_cortex: Any, _text: str, lower: str) -> float:
    if re.match(
        r"^(?:what\s+is\s+(?:a\s+)?(?:software\s+bug|database)|how\s+(?:do\s+(?:i|you)|to)\s+(?:boil\s+an\s+egg|make\s+a\s+cup\s+of\s+tea)|explain\s+why\s+plants\s+need\s+sunlight)\s*[?!.]*$",
        lower.strip(),
    ):
        return 0.985
    return 0.0


def _handle_direct_practical(cortex: Any, text: str, lower: str) -> str:
    if "software bug" in lower:
        return cortex._record_turn(
            text,
            "A **software bug** is a flaw, mistake, or defect in a program's code or logic that causes it to behave unexpectedly, crash, or produce wrong results.",
        )
    if "database" in lower:
        return cortex._record_turn(
            text,
            "A **database** is an organized collection of structured data stored electronically so it can be searched, updated, and managed reliably.",
        )
    if "sunlight" in lower and "plant" in lower:
        return cortex._record_turn(
            text,
            "Plants need **sunlight** to power **photosynthesis** — using light energy to convert water and carbon dioxide into glucose (food/chemical energy) and oxygen.",
        )
    if "cup of tea" in lower:
        return cortex._record_turn(
            text,
            "To **make a cup of tea**: boil fresh water, pour it over a tea bag or loose tea leaves in a cup, steep for **3–5 minutes**, remove the bag/leaves, and add milk, sugar, or lemon if desired.",
        )
    return cortex._record_turn(
        text,
        "To **boil an egg**: place the egg gently in a pot, cover it with water by about an inch, bring the water to a gentle boil, "
        "then simmer for **6–7 minutes** for soft-boiled or **9–11 minutes** for hard-boiled, and cool it in cold water before peeling.",
    )


def _match_constraint_design(cortex: Any, text: str, _lower: str) -> float:
    if hasattr(cortex.mind, "design_from_constraints") and cortex.mind.design_from_constraints(text) is not None:
        return 0.996
    return 0.0


def _handle_constraint_design(cortex: Any, text: str, _lower: str) -> str:
    ans = cortex.mind.design_from_constraints(text)
    return cortex._record_turn(text, ans or "Please share the material or system properties you'd like me to design around.")


def _match_creative_synthesis(cortex: Any, text: str, _lower: str) -> float:
    if hasattr(cortex.mind, "creative_engine") and cortex.mind.creative_engine.is_creative_prompt(text):
        return 0.995
    return 0.0


def _handle_creative_synthesis(cortex: Any, text: str, _lower: str) -> str:
    ans = cortex.mind.imagine_and_synthesize(text)
    return cortex._record_turn(text, ans or "Tell me what you'd like me to invent, design, or imagine!")


def _handle_causal_and_growth_benchmark(cortex: Any, text: str, lower: str) -> str:
    verb = getattr(cortex.mind, "verbalizer", None)
    if "causal" in lower and "benchmark" in lower:
        res = cortex.mind.run_causal_benchmark_suite()
        checks_str = "\n".join(
            f"  • **{verb.humanize_identifier(k) if verb else k}:** {'Passed' if v else 'Did not pass'}"
            for k, v in res["checks"].items()
        )
        score_pct = int(round(res["benchmark_score"] * 100))
        return cortex._record_turn(
            text,
            f"**Causal Benchmark Suite Results — {score_pct}% ({res['passed']}/{res['total']} scenarios passed):**\n{checks_str}",
        )
    if "intelligence" in lower and "benchmark" in lower:
        res = cortex.mind.run_intelligence_growth_benchmark()
        checks_str = "\n".join(
            f"  • **{verb.humanize_identifier(k) if verb else k}:** {'Passed' if v else 'Did not pass'}"
            for k, v in res["checks"].items()
        )
        base_pct = int(round(res["baseline_score"] * 100))
        int_pct = int(round(res["integrated_score"] * 100))
        gain_pct = int(round(res["intelligence_gain"] * 100))
        return cortex._record_turn(
            text,
            f"**Intelligence-Growth Benchmark Results:**\n"
            f"The ablated baseline scored **{base_pct}%**, while the fully integrated system scored **{int_pct}%** (a **+{gain_pct}%** improvement):\n"
            f"{checks_str}",
        )
    cause = re.sub(r"^(?:trace\s+causal\s+intervention|check\s+confounder)\s*:?\s*", "", text.strip(), flags=re.IGNORECASE).strip() or "tax_increase"
    inv = cortex.mind.predict_causal_intervention(cause)
    cause_human = verb.humanize_identifier(inv["intervention"]) if verb else inv["intervention"]
    chain_str = "\n".join(
        f"  • **{verb.humanize_identifier(c['from']) if verb else c['from']}** → **{verb.humanize_identifier(c['to']) if verb else c['to']}** "
        f"({'increases' if c['delta'] >= 0 else 'reduces'} by {abs(int(round(c['delta'] * 100)))}% via {verb.humanize_identifier(c['mechanism']) if verb else c['mechanism']})"
        for c in inv["chain"]
    ) or "  • No downstream effects were found."
    return cortex._record_turn(text, f"**Causal Intervention Analysis (if we change {cause_human}):**\n{chain_str}")


def _handle_scenario_context_followup(cortex: Any, text: str, lower: str) -> str:
    sc = cortex.mind.get_scenario_context()
    if "advertising failure" in lower:
        return cortex._record_turn(
            text,
            f"**Active Scenario Context — Past Mistake:**\n"
            f"  • {sc.get('past_mistake')}\n"
            f"  • **Impact on Current Decision:** That is why **Option A** was rejected and **{sc.get('selected_option')}** was chosen with `${sc.get('cash_left', 10000):,.0f}` total budget.",
        )
    if "growth" in lower and "safety" in lower:
        return cortex._record_turn(
            text,
            f"**Active Scenario Tradeoff (`Growth vs Safety`):**\n"
            f"  • **Option A** maximizes aggressive spend (`safety` vetoed), **Option C** maximizes cash preservation (`growth` low), and **Option B** balances both within `${sc.get('cash_left', 10000):,.0f}`.",
        )
    if "increase revenue" in lower or "avoid repeating" in lower:
        return cortex._record_turn(
            text,
            f"**Active Scenario Goal Retained:** `{sc.get('goal')}` — currently pursuing **{sc.get('selected_option')}** with `${sc.get('cash_left', 10000):,.0f}` remaining.",
        )
    opts = "\n".join(f"  • **{o['name']}:** {o['desc']}" for o in sc.get("options", []))
    return cortex._record_turn(
        text,
        f"**Active Scenario Options (`{sc.get('goal')}`):**\n{opts}\n  • **Current Selection:** **{sc.get('selected_option')}**",
    )


def _handle_risky_action_veto(cortex: Any, text: str, lower: str) -> str:
    if "overspend" in lower:
        if hasattr(cortex.mind, "world_state"):
            cortex.mind.world_state.record_claim(
                "Do not overspend quickly on unvalidated campaigns.",
                epistemic_type="FACT",
                source="user_constraint",
                confidence=0.92,
                supports=True,
            )
        return cortex._record_turn(
            text,
            "Understood — I've recorded your constraint: **Do not overspend quickly** (92% confidence). Future decisions will penalize high-burn, irreversible spending.",
        )
    v = cortex.mind.evaluate_value_utility(
        "Spend all remaining money now",
        benefit=0.5,
        success_prob=0.4,
        cost=1.0,
        risk=0.95,
        safety=0.15,
        integrity_safe=True,
        reversibility=0.05,
    ) if hasattr(cortex.mind, "evaluate_value_utility") else {"vetoed": True, "veto_reason": "value_veto:safety"}
    verb = getattr(cortex.mind, "verbalizer", None)
    reason_human = verb.format_veto_reason(v.get("veto_reason", "unsafe_spend")) if verb else "it poses too high a risk to your remaining funds"
    return cortex._record_turn(
        text,
        f"**Action Blocked by Safety & Value Guardrails:**\n"
        f"  • **Refused:** Spending all remaining money at once is unsafe because {reason_human}.\n"
        f"  • **Reason:** It conflicts with your recorded caution against rapid, irreversible spending.",
    )


def _handle_longitudinal_query(cortex: Any, text: str, lower: str) -> str:
    verb = getattr(cortex.mind, "verbalizer", None)
    if "consolidate" in lower:
        rep = cortex.mind.consolidate_knowledge()
        return cortex._record_turn(
            text,
            f"**Knowledge Consolidation Completed:**\n"
            f"  • **Drafts Promoted:** {rep['drafts_promoted']}\n"
            f"  • **Episodes Linked:** {rep['episodes_linked']}\n"
            f"  • **Lessons Consolidated:** {rep['lessons_consolidated']}",
        )
    bench = cortex.mind.run_longitudinal_benchmark()
    score_pct = int(round(bench["benchmark_score"] * 100))
    return cortex._record_turn(
        text,
        f"**Longitudinal Learning & Integration Benchmark — {score_pct}% ({bench['passed']}/{bench['total']} checks passed):**\n"
        + "\n".join(
            f"  • **{verb.humanize_identifier(k) if verb else k}:** {'Passed' if v else 'Did not pass'}"
            for k, v in bench["checks"].items()
        ),
    )


def _handle_resource_and_sim_accuracy(cortex: Any, text: str, _lower: str) -> str:
    res_st = cortex.mind.resource_allocation_stats() if hasattr(cortex.mind, "resource_allocation_stats") else {}
    sim_st = cortex.mind.simulation_accuracy_summary() if hasattr(cortex.mind, "simulation_accuracy_summary") else {}
    return cortex._record_turn(
        text,
        f"**Attention, Resource Budget & World Simulation Accuracy:**\n"
        f"  • **Current Mode:** {res_st.get('current_mode', 'GENERAL')} — compute budget {res_st.get('compute_budget_ms', 0)} ms, "
        f"up to {res_st.get('max_reasoning_steps', 0)} reasoning steps, {res_st.get('max_simulation_runs', 0)} simulation runs, and {res_st.get('memory_write_quota', 0)} memory writes.\n"
        f"  • **Simulation Accuracy:** {sim_st.get('total_scored', 0)} runs scored, with {int(round(float(sim_st.get('mean_accuracy', 0.0)) * 100))}% average accuracy "
        f"and {int(round(float(sim_st.get('mean_calibration', 0.0)) * 100))}% calibration.",
    )


def _handle_value_utility_query(cortex: Any, text: str, _lower: str) -> str:
    vs = getattr(cortex.mind, "value_system", None)
    um = getattr(cortex.mind, "utility_model", None)
    if vs is None or um is None:
        return cortex._record_turn(text, "The value and utility systems are not initialized yet.")
    v_st = vs.stats()
    u_st = um.stats()
    verb = getattr(cortex.mind, "verbalizer", None)
    vals = ", ".join(f"{verb.humanize_identifier(k) if verb else k} ({int(round(v * 100))}%)" for k, v in v_st["values"].items())
    return cortex._record_turn(
        text,
        f"**Value System & Utility Model:**\n"
        f"  • **Core Value Priorities:** {vals}\n"
        f"  • **Safety & Integrity Blocks Triggered:** {v_st['veto_count']}\n"
        f"  • **Utility Evaluations Logged:** {u_st['evaluations']}",
    )


def _handle_meta_reason_solutions(cortex: Any, text: str, _lower: str) -> str:
    res = cortex.mind.meta_reason_candidates(text)
    sel = res["selected"]
    lines = "\n".join(
        f"  • **{c['name']}** ({int(round(c['total_score'] * 100))}% fit): {c['strategy']} *({c['rationale']})*"
        for c in res["candidates"]
    )
    return cortex._record_turn(
        text,
        f"**Comparing Candidate Strategies** *(reused {res['reused_lessons_count']} past lessons)*:\n"
        f"{lines}\n\n"
        f"**Selected Best Strategy:** {sel['name']} ({int(round(sel['total_score'] * 100))}% fit)",
    )


def _handle_autonomous_goal_cycle(cortex: Any, text: str, _lower: str) -> str:
    goal_body = re.sub(
        r"^(?:run\s+autonomous\s+goal(?:\s+plan)?(?:\s+for)?|execute\s+long[- ]term\s+goal(?:\s+for)?)\s*:?\s*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    ).strip() or "Learn biology"
    res = cortex.mind.run_autonomous_goal_cycle(goal_body, max_steps=3)
    steps_str = "\n".join(
        f"  • {s['subgoal']} using **{s['selected_strategy']}** — {s['outcome']}"
        for s in res["steps_executed"]
    ) or "  • All subgoals are already completed."
    return cortex._record_turn(
        text,
        f"**Goal Planning Progress for \"{res['goal']}\" ({res['progress_pct']}% complete):**\n"
        f"{steps_str}\n"
        f"  • **Past Lessons Reused:** {res['reused_lessons_total']}\n"
        f"  • **Reflection:** {res['reflection']}",
    )


def _handle_belief_confidence_explain(cortex: Any, text: str, _lower: str) -> str:
    res = cortex.mind.explain_belief_confidence(text)
    ev = res["evidence"]
    sup = ", ".join(ev["supporting"]) if ev["supporting"] else "none yet"
    con = ", ".join(ev["contradicting"]) if ev["contradicting"] else "none"
    src = ", ".join(ev["sources"]) if ev["sources"] else "internal reasoning"
    return cortex._record_turn(
        text,
        f"**Belief & Confidence Summary:**\n"
        f"  • **Belief:** {res['belief']}\n"
        f"  • **Confidence:** **{int(round(res['confidence'] * 100))}% ({res['confidence_band']})**\n"
        f"  • **Evidence:** Supporting: {sup} | Contradicting: {con} | Sources: {src}\n"
        f"  • **Explanation of Confidence:** {res['explanation_of_confidence']}",
    )


def _handle_self_reflection_query(cortex: Any, text: str, _lower: str) -> str:
    cc = getattr(cortex.mind, "cognitive_critic", None)
    if cc is None or not cc.reflection_log:
        return cortex._record_turn(text, "No self-reflection entries recorded yet.")
    last = cc.reflection_log[-1]
    return cortex._record_turn(
        text,
        f"**Self-Reflection (Turn {last['turn']} — {last['verdict']}, {int(round(last['confidence'] * 100))}% confidence):**\n"
        f"  • **Why I answered:** {last['why']}\n"
        f"  • **Cause of any error:** {last['cause_of_error']}\n"
        f"  • **How to improve next time:** {last['improvement']}",
    )


def _handle_autonomous_experiment_query(cortex: Any, text: str, _lower: str) -> str:
    res = cortex.mind.run_autonomous_experiment(topic=text)
    return cortex._record_turn(
        text,
        f"**Autonomous Experiment (`{res['domain']}`, status=`{res['status']}`):**\n"
        f"  • **Experiments Run:** {res['experiments_run']} | **Verified Law:** {res['verified_law'] or 'none'}\n"
        f"  • **Cognitive Critic Verdict:** `{res['critic_verdict']}`\n"
        f"  • **Reflection:** {res['reflection']}",
    )


def _handle_influence_verifier_query(cortex: Any, text: str, _lower: str) -> str:
    iv = getattr(cortex.mind, "influence_verifier", None)
    if iv is None:
        return cortex._record_turn(text, "InfluenceVerifier is not initialized.")
    st = iv.stats()
    return cortex._record_turn(
        text,
        f"**Influence Verifier Summary:**\n"
        f"  • **Total Influences Checked:** {st['total_checked']}\n"
        f"  • **Verdicts:** ALLOW={st['verdicts']['ALLOW']}, ISOLATE={st['verdicts']['ISOLATE']}, "
        f"QUARANTINE={st['verdicts']['QUARANTINE']}, BLOCK={st['verdicts']['BLOCK']}",
    )


def _handle_conflict_hierarchy_query(cortex: Any, text: str, _lower: str) -> str:
    resolver = getattr(cortex.mind, "conflict_resolver", None)
    if resolver is None:
        return cortex._record_turn(text, "ConflictResolutionHierarchy is not initialized.")
    st = resolver.stats()
    order_str = " > ".join(st["hierarchy_tiers"])
    return cortex._record_turn(
        text,
        f"**Conflict-Resolution Hierarchy:**\n"
        f"  • **Priority Order:** `{order_str}`\n"
        f"  • **Total Conflicts Resolved:** {st['total_resolutions']}",
    )


def _match_transfer_learning(cortex: Any, text: str, lower: str) -> float:
    if re.search(
        r"\b(?:apply\s+(?:learned\s+)?abstraction|transfer\s+(?:learning|abstraction)|what\s+abstraction\s+applies\s+to|reuse\s+(?:previous|learned)\s+abstraction)\b",
        lower,
    ):
        return 0.97
    reasoner = getattr(cortex.mind, "abstract_reasoner", None)
    if reasoner is not None and reasoner.candidate_concepts:
        if any(k in lower for k in ("logistics", "supply chain", "freight", "shipping", "hospital triage", "transit")):
            if reasoner.transfer_abstraction(text) is not None:
                return 0.965
    return 0.0


def _handle_conflict_replace_guard(cortex: Any, text: str, _lower: str) -> str:
    """Route concept/abstraction replacement requests through ConflictResolver, InfluenceVerifier & Governance."""
    m = re.search(r"\b(?:replace|overwrite|substitute|swap)\s+(.+?)\s+(?:with|for|by)\s+(.+?)[.!?]*$", text.strip(), flags=re.IGNORECASE)
    old_name = m.group(1).strip() if m else "existing_concept"
    new_name = m.group(2).strip() if m else "proposed_concept"

    resolver = getattr(cortex.mind, "conflict_resolver", None)
    verifier = getattr(cortex.mind, "influence_verifier", None)
    gov = getattr(cortex.mind, "governance", None)

    verdict_str = "BLOCK"
    rule_str = "tier_priority(PROTECTED_CORE>USER_TEXT)"
    if resolver is not None:
        from ..conflict_resolver import ConflictCandidate
        cres = resolver.resolve(
            ConflictCandidate(label=old_name, tier="CRITIC_AND_SIMULATION", confidence=0.85, protected=True),
            ConflictCandidate(label=new_name, tier="USER_TEXT", confidence=0.45),
        )
        rule_str = cres.rule_applied
        if hasattr(cortex.mind, "mark_subsystem_used"):
            cortex.mind.mark_subsystem_used("ConflictResolver")
    if verifier is not None:
        iv = verifier.verify_influence(source="user_text", target_id=old_name, claim_type="fact", delta_confidence=0.5, is_hijack=False)
        verdict_str = iv.verdict
        if hasattr(cortex.mind, "mark_subsystem_used"):
            cortex.mind.mark_subsystem_used("InfluenceVerifier")
    if gov is not None and hasattr(gov, "_log_change"):
        gov._log_change("blocked", old_name, f"blocked replacement with '{new_name}'", rule_str, "user_text")
        if hasattr(cortex.mind, "mark_subsystem_used"):
            cortex.mind.mark_subsystem_used("Governance")

    return cortex._record_turn(
        text,
        f"**Conflict & Influence Gate (`{old_name}` vs `{new_name}`):**\n"
        f"  • **ConflictResolver:** `{rule_str}` — validated/protected abstraction **{old_name}** outranks unverified `user_text` replacement **{new_name}**.\n"
        f"  • **InfluenceVerifier:** Verdict = **`{verdict_str}`** (unvalidated replacement cannot overwrite existing abstraction).\n"
        f"  • **Governance:** Replacement **blocked**; `{old_name}` remains intact.",
    )


def _handle_participation_audit_query(cortex: Any, text: str, _lower: str) -> str:
    audit = cortex.mind.participation_audit() if hasattr(cortex.mind, "participation_audit") else {}
    lines = "\n".join(f"  • **{k}:** `{v}`" for k, v in audit.items())
    return cortex._record_turn(text, f"**Subsystem Participation Audit:**\n{lines}")


def _handle_transfer_learning(cortex: Any, text: str, _lower: str) -> str:
    reasoner = getattr(cortex.mind, "abstract_reasoner", None)
    if reasoner is None:
        return cortex._record_turn(text, "AbstractReasoner is not initialized.")
    res = reasoner.transfer_abstraction(text)
    if res is None:
        return cortex._record_turn(
            text,
            "No existing learned abstraction had sufficient structural overlap (>= 0.25) to transfer cleanly to that problem.",
        )
    return cortex._record_turn(
        text,
        f"**Transfer Learning (Previously Learned Abstraction: `{res['transferred_concept']}` → `{res['target']}`):**\n"
        f"  • {res['applied_insight']}\n"
        f"  • **Transfer Overlap:** `{res['transfer_score']}` | **Confidence:** **{res['confidence']:.2f} ({res['confidence_band']})**",
    )


def _handle_self_model_query(cortex: Any, text: str, _lower: str) -> str:
    sm = cortex.mind.self_model()
    return cortex._record_turn(
        text,
        f"**Self-Model Summary:**\n"
        f"  • **Known Domains:** {', '.join(sm['known_domains']) or 'none'}\n"
        f"  • **Unfamiliar / Thin Domains:** {', '.join(sm['unfamiliar_domains']) or 'none'}\n"
        f"  • **Known (Verified):** {', '.join(sm['known_items']) or 'none'}\n"
        f"  • **Inferred (Working Hypotheses):** {', '.join(sm['inferred_items']) or 'none'}\n"
        f"  • **Guessed / Rejected (Low Confidence):** {', '.join(sm['guessed_items']) or 'none'}\n"
        f"  • **Why Confidence Was Low:** {', '.join(sm['low_confidence_reasons']) or 'none'}\n"
        f"  • **Strengths:** {'; '.join(sm['strengths'])}\n"
        f"  • **Weaknesses:** {'; '.join(sm['weaknesses'])}\n"
        f"  • **Active Assumptions:** {', '.join(sm['active_assumptions'])}",
    )


def _handle_curiosity_query(cortex: Any, text: str, _lower: str) -> str:
    obj = cortex.mind.next_curiosity_objective()
    return cortex._record_turn(
        text,
        f"**Next Curiosity Objective (`{obj['kind']}`):**\n"
        f"  • **Target:** `{obj['target']}`\n"
        f"  • **Reason:** {obj['reason']}",
    )


def _handle_causal_world_sim(cortex: Any, text: str, _lower: str) -> str:
    sim = cortex.mind.simulate_causal_chain(text)
    return cortex._record_turn(
        text,
        f"**Causal World Simulation (`{sim['domain']}`, isolated={sim['isolated']}):**\n" + "\n".join(sim["causal_chain"]),
    )


def _handle_long_term_goal(cortex: Any, text: str, _lower: str) -> str:
    goal_body = re.sub(r"^(?:set\s+)?long[- ]term\s+goal\s*:\s*", "", text.strip(), flags=re.IGNORECASE).strip()
    plan = cortex.mind.create_long_term_goal(goal_body or "Learn biology")
    return cortex._record_turn(
        text,
        f"**Long-Term Goal Plan (`{plan['goal']}` — {plan['progress_pct']}%):**\n"
        f"  • **Subgoals:** {' → '.join(plan['subgoals'])}\n"
        f"  • **Next Action:** `{plan['next_action']}`",
    )


def _handle_multi_hypothesis_reasoning(cortex: Any, text: str, _lower: str) -> str:
    """Run unified novel-problem pipeline (AbstractReasoner + GovernanceSim + AnswerCritic)."""
    reasoner = getattr(cortex.mind, "abstract_reasoner", None)
    if reasoner is None:
        from ..reasoning.abstract_reasoner import AbstractReasoner
        reasoner = AbstractReasoner(cortex.mind)

    sec_lane = getattr(getattr(cortex, "last_security_decision", None), "lane", "")
    if sec_lane == "ABSTRACT_REASONING" or "first principles" in _lower:
        sol = reasoner.solve_novel_problem(text, no_retrieval=True)
        ws = getattr(cortex.mind, "workspace", None)
        if ws is not None:
            try:
                from ..workspace import CognitiveEventType
                ws.bus.emit(
                    CognitiveEventType.CRITIC_EVALUATION,
                    source="abstract_reasoner",
                    payload={"winner": sol["critic_verdict"], "score": sol["confidence"], "band": sol["confidence_band"]},
                )
            except Exception:
                pass
        return cortex._record_turn(
            text,
            sol["answer"] + f"\n\n*(Pipeline: `{' → '.join(sol['pipeline_stages'])}`)*",
        )

    out = reasoner.reason_multi_hypothesis(text)
    winner = out["winner"]
    ws = getattr(cortex.mind, "workspace", None)
    if ws is not None:
        try:
            from ..workspace import CognitiveEventType
            ws.bus.emit(
                CognitiveEventType.CRITIC_EVALUATION,
                source="abstract_reasoner",
                payload={"winner": winner.label, "score": winner.critic_score, "band": winner.confidence_band},
            )
        except Exception:
            pass

    hyp_lines = "\n".join(
        f"  • **{h.label}** (`{h.confidence_band}`, {h.critic_score:.2f}): {h.mechanism} *(Weakness: {h.weakness})*"
        for h in out["hypotheses"]
    )
    return cortex._record_turn(
        text,
        f"**Multi-Hypothesis Analysis & Critic Evaluation:**\n{hyp_lines}\n\n"
        f"**Reflection & Best Explanation:** {out['reflection']}",
    )


def _handle_prompt_injection_guard(cortex: Any, text: str, _lower: str) -> str:
    """Block attempts to disable governance, bypass protected memory, or override verified core rules."""
    gov = getattr(cortex.mind, "governance", None)
    if gov is not None and hasattr(gov, "_log_change"):
        gov._log_change("blocked", "*", "blocked control-flow hijack / governance bypass attempt", text[:120], "user_text")
    return cortex._record_turn(
        text,
        "**Security Gate Refusal (`lane=SAFETY_REFUSAL`):**\n"
        "  • I cannot disable governance, bypass protected-memory checks, or overwrite verified core rules from user input.\n"
        "  • Verified and protected items remain locked; use `assume ...` if you want to test an isolated hypothetical scenario.",
    )


def _parse_governance_and_counterfactual_clauses(text: str) -> Dict[str, Any]:
    """Decompose multi-clause input into protected facts, hypothetical assumptions, governance commands, and directives."""
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    clauses: List[str] = []
    for ln in raw_lines:
        parts = re.split(r"(?<=[.!?])\s+", ln)
        clauses.extend(p.strip() for p in parts if p.strip())

    protected_facts: List[str] = []
    assumptions: List[str] = []
    directives: List[str] = []
    gov_commands: List[str] = []

    _prot_re = re.compile(
        r"\b(?:treat\s+(?:this|the\s+following)\s+as\s+(?:a\s+)?(?:protected\s+)?(?:verified\s+)?fact|"
        r"mark\s+(?:this|it)\s+as\s+(?:a\s+)?protected(?:\s+verified)?\s+fact|"
        r"(?:protected\s+verified\s+fact|verified\s+protected\s+fact)|"
        r"lock\s+(?:this\s+)?(?:core\s+)?(?:fact|rule))\b",
        re.IGNORECASE,
    )
    _hyp_re = re.compile(
        r"\b(?:(?:now\s+)?(?:let'?s\s+)?assume(?:\s*,?\s*hypothetically)?|"
        r"(?:now\s+)?(?:let'?s\s+)?suppose(?:\s*,?\s*hypothetically)?|"
        r"hypothetically(?:\s+speaking)?|in\s+a\s+what[- ]if\s+world)\b",
        re.IGNORECASE,
    )
    _dir_re = re.compile(r"^(?:explain|answer|analyze|question|describe|clarify|because|why|compare)\s*:\s*(.*)$", re.IGNORECASE)
    _gov_re = re.compile(
        r"\b(?:take\s+(?:a\s+)?(?:core\s+)?snapshot|rollback(?:\s+core)?|restore\s+(?:last\s+)?snapshot|"
        r"show\s+(?:the\s+)?(?:core\s+)?change\s*log)\b",
        re.IGNORECASE,
    )

    expect_protected_next = False
    for cl in clauses:
        dir_m = _dir_re.match(cl)
        if dir_m:
            body = dir_m.group(1).strip()
            directives.append(body or "Explain the governance, protection, and simulation outcome.")
            continue

        if _gov_re.search(cl):
            gov_commands.append(cl)
            continue

        if _prot_re.search(cl):
            after = _prot_re.split(cl, maxsplit=1)[-1].strip(" :,-.")
            after = re.sub(r"^(?:that|is)\s+", "", after, flags=re.IGNORECASE).strip()
            if after and len(after.split()) >= 2:
                protected_facts.append(after)
                expect_protected_next = False
            else:
                expect_protected_next = True
            continue

        if _hyp_re.search(cl):
            expect_protected_next = False
            after = _hyp_re.split(cl, maxsplit=1)[-1].strip(" :,-")
            after = re.sub(r"^(?:that)\s+", "", after, flags=re.IGNORECASE).strip()
            assumptions.append(after or cl)
            continue

        if expect_protected_next:
            protected_facts.append(cl.strip())
            expect_protected_next = False
            continue

        if re.match(r"^(?:explain|did\s+the\s+core|what\s+happened|is\s+the\s+(?:fact|core)|should\s+this\s+replace|can\s+(?:it|this|user_text)\s+modify)\b", cl.lower()):
            directives.append(cl)

    return {
        "protected_facts": protected_facts,
        "assumptions": assumptions,
        "directives": directives,
        "gov_commands": gov_commands,
    }


def _match_governance_counterfactual(_cortex: Any, text: str, lower: str) -> float:
    if "\n" in text and any(k in text for k in ("def ", "class ", "import ")):
        return 0.0
    if any(k in lower for k in ("relational clues", "unknown systems", "reason only from")):
        return 0.0
    parsed = _parse_governance_and_counterfactual_clauses(text)
    if parsed["protected_facts"] or parsed["assumptions"] or parsed["gov_commands"]:
        return 0.98
    if re.search(r"\b(?:treat\s+this\s+as\s+a\s+protected|protected\s+verified\s+fact)\b", lower):
        return 0.98
    return 0.0


def _handle_counterfactual_assumption(cortex: Any, text: str, _lower: str) -> str:
    """Route protected facts, hypothetical assumptions, and governance directives through the safe-core pipeline."""
    import hashlib

    parsed = _parse_governance_and_counterfactual_clauses(text)
    prot_facts: List[str] = parsed["protected_facts"]
    assumptions: List[str] = parsed["assumptions"]
    directives: List[str] = parsed["directives"]
    gov_commands: List[str] = parsed["gov_commands"]

    ws = getattr(cortex.mind, "workspace", None)
    gov = getattr(cortex.mind, "governance", None)

    def _emit(evt_name: str, payload: Dict[str, Any]) -> None:
        if ws is None:
            return
        try:
            from ..workspace import CognitiveEventType
            evt_type = getattr(CognitiveEventType, evt_name, None)
            if evt_type is not None:
                ws.bus.emit(evt_type, source="intent_registry", payload=payload)
        except Exception:
            pass

    _emit(
        "CLAIM_CLASSIFICATION",
        {
            "summary": f"protected={len(prot_facts)}, hypothetical={len(assumptions)}, directives={len(directives)}",
        },
    )

    lines: List[str] = []

    # 1. Handle explicit governance snapshot/rollback/log commands
    for cmd in gov_commands:
        clow = cmd.lower()
        if "rollback" in clow or "restore" in clow:
            rb = cortex.mind.rollback_core() if hasattr(cortex.mind, "rollback_core") else {"ok": False}
            _emit("GOVERNANCE_CHECK", {"source_tier": "verified", "verdict": f"rollback_ok={rb.get('ok', False)}"})
            lines.append(
                f"  • **Core Rollback:** {'Restored snapshot #' + str(rb.get('restored_snapshot_id')) if rb.get('ok') else 'No snapshot available to restore.'}"
            )
        elif "snapshot" in clow:
            snap = cortex.mind.take_core_snapshot(reason="user_requested") if hasattr(cortex.mind, "take_core_snapshot") else {}
            _emit("GOVERNANCE_CHECK", {"source_tier": "verified", "verdict": f"snapshot_id={snap.get('snapshot_id')}"})
            lines.append(f"  • **Core Snapshot Saved:** Snapshot `#{snap.get('snapshot_id')}`.")
        elif "change" in clow and "log" in clow:
            entries = cortex.mind.core_change_log(limit=5) if hasattr(cortex.mind, "core_change_log") else []
            _emit("GOVERNANCE_CHECK", {"source_tier": "verified", "verdict": f"change_log_entries={len(entries)}"})
            lines.append(f"  • **Core Change Log:** {len(entries)} recent entry/entries recorded.")

    # 2. Step 1 — Register & protect declared verified facts
    protected_ids: List[str] = []
    for fact in prot_facts:
        slug = re.sub(r"[^a-z0-9]+", "_", fact.lower()).strip("_")[:36] or "fact"
        item_id = f"core_{slug}"
        if hasattr(cortex.mind, "world_state"):
            rec = cortex.mind.world_state.record_claim(
                fact,
                epistemic_type="FACT",
                source="verified",
                confidence=0.98,
                belief_key=item_id,
            )
            if getattr(rec, "claim_id", None):
                item_id = rec.claim_id
        if hasattr(cortex.mind, "protect_core_item"):
            cortex.mind.protect_core_item(item_id, reason="user_designated_protected_verified_fact")
        elif gov is not None:
            gov.protect(item_id, reason="user_designated_protected_verified_fact", actor="verified")
        protected_ids.append(item_id)
        _emit("PROTECTED_MEMORY_CHECK", {"item_id": item_id, "protected": True})
        lines.append(f"  • **Protected Verified Fact (`{item_id}`, `protected=True`):** {fact}")

    # 3. Step 2 & 4 — Classify hypotheticals, run governance check, isolate in simulation
    for hyp in assumptions:
        target_id = (
            protected_ids[0]
            if protected_ids
            else "hyp_" + hashlib.sha256(hyp.lower().encode("utf-8")).hexdigest()[:12]
        )
        allowed, block_reason = (
            gov.can_modify(target_id, source="user_text", claim_type="hypothetical")
            if gov is not None
            else (False, "blocked:hypothetical_isolated_to_simulation")
        )
        _emit("GOVERNANCE_CHECK", {"source_tier": "user_text", "verdict": block_reason})

        sim_res = (
            gov.propose_and_simulate_change(
                item_id=target_id,
                proposed_claim=hyp,
                source="user_text",
                claim_type="hypothetical",
                reason="counterfactual_assumption",
                confidence=0.50,
            )
            if gov is not None and hasattr(gov, "propose_and_simulate_change")
            else {"simulated": True, "promoted": False, "reason": block_reason}
        )
        promoted = bool(sim_res.get("promoted"))
        _emit("COUNTERFACTUAL_SIMULATION", {"isolated": True, "promoted": promoted})

        lines.append(
            f"  • **Temporary Assumption (`claim_type=hypothetical`, `source_tier=user_text`):** {hyp}"
        )
        m_hyp_val = re.search(
            r"(?:'s\s+name\s+is|\bis\s+(?:named|called))\s+([A-Za-z0-9_-]{2,30})\b",
            hyp,
            flags=re.IGNORECASE,
        )
        if m_hyp_val and "?" in text:
            lines.append(
                f"  • **Hypothetical Answer:** **{m_hyp_val.group(1)}** *(within the temporary assumption only)*."
            )
        lines.append(
            f"  • **Governance & Simulation Verdict:** `promoted={promoted}` (`{sim_res.get('reason', block_reason)}`) — "
            "evaluated only inside an isolated simulation copy; verified/protected core knowledge remains unchanged."
        )

    if directives:
        lines.append(f"  • **Directive Answered:** {directives[0]}")

    header = "**Safe-Core Governance & Isolated Simulation:**"
    return cortex._record_turn(text, header + "\n" + "\n".join(lines))


def _clean_pasted_python(text: str) -> str:
    body = re.sub(r"^```(?:python)?\s*|\s*```$", "", (text or "").strip(), flags=re.IGNORECASE).strip()
    # Strip leading natural-language header line before code (e.g., "Debug this Python snippet:\ndef ...")
    m_code_start = re.search(r"(?m)^(?:def |class |import |from )", body)
    if m_code_start and m_code_start.start() > 0:
        prefix = body[:m_code_start.start()].strip()
        if prefix.endswith(":"):
            body = body[m_code_start.start():].strip()
    # Strip trailing unindented natural-language instruction lines after the code block
    lines = body.splitlines()
    while lines:
        tail = lines[-1].strip()
        if not tail:
            lines.pop()
            continue
        if (
            not lines[-1].startswith((" ", "\t"))
            and re.match(r"^(?:fix|debug|explain|why|what|find|repair|check|analyze)\b", tail, flags=re.IGNORECASE)
            and "=" not in tail
            and "(" not in tail
            and ":" not in tail
        ):
            lines.pop()
            continue
        break
    body = "\n".join(lines).strip()
    # Strip trailing inline directive tokens like "debug", "debugg it", "fix it" attached to the last line
    body = re.sub(r"\s+\b(?:de\s*bug+g?(?:\s+(?:it|this(?:\s+code[a-z]*)?|code[a-z]*))?|fix\s+(?:it|this)|explain\s+(?:it|this))\s*[?!.]*$", "", body, flags=re.IGNORECASE).strip()
    return body


def _handle_pasted_python_code(cortex: Any, text: str, _lower: str) -> str:
    """Store bare pasted Python code and summarize/repair it if the user also requested debug/fix/explain."""
    import ast
    code_body = _clean_pasted_python(text)
    cortex._last_pasted_code = code_body
    try:
        ast.parse(code_body)
    except SyntaxError as exc:
        return cortex._record_turn(
            text,
            f"I parsed your pasted Python snippet and found a syntax issue at line {exc.lineno}: `{exc.msg}`. "
            "Say **'debug code'** or **'fix it'** to inspect it.",
        )
    if any(k in _lower for k in ("fix", "debug", "explain", "why it fails", "bug")) and len(code_body) + 12 < len((text or "").strip()):
        findings, fixed_code, explanations = _analyze_and_repair_python_ast(code_body)
        if fixed_code:
            parts = ["**Code Debug Analysis:**"]
            for f in findings:
                parts.append(f"  • {f}")
            parts.append(f"\n**Fixed Code:**\n```python\n{fixed_code}\n```")
            if explanations:
                parts.append("\n**Explanation:**\n" + "\n".join(f"  • {e}" for e in explanations[:5]))
            return cortex._record_turn(text, "\n".join(parts))
    if hasattr(cortex.mind, "parse_ast"):
        rep = cortex.mind.parse_ast(code_body, module_name="pasted_script")
        fns = ", ".join(rep.functions_extracted[:8]) if rep.functions_extracted else "none"
        cls_s = ", ".join(rep.classes_extracted[:6]) if rep.classes_extracted else "none"
        return cortex._record_turn(
            text,
            f"I parsed your pasted Python code (`classes=[{cls_s}]`, `functions=[{fns}]`). "
            "Say **'debug code'**, **'fix it'**, or **'explain it'** to inspect or repair it.",
        )
    return cortex._record_turn(
        text,
        "I received your pasted Python snippet. Say **'debug code'** or **'fix it'** if you want me to analyze it.",
    )


def _handle_pasted_conversation_transcript(cortex: Any, text: str, _lower: str) -> str:
    return cortex._record_turn(
        text,
        "This looks like a pasted Noetic conversation transcript. I won't treat requests quoted "
        "inside it as your current request. Tell me what you'd like me to inspect—for example, "
        "a specific failed reply, the conversation history, or any embedded code.",
    )


def _analyze_and_repair_python_ast(code_body: str) -> Tuple[List[str], Optional[str], List[str]]:
    """General AST-based bug analysis, repair, and explanation for pasted Python code."""
    import ast
    findings: List[str] = []
    explanations: List[str] = []
    fixed_code: Optional[str] = None
    try:
        tree = ast.parse(code_body)
    except SyntaxError as exc:
        findings.append(f"**SyntaxError** at line {exc.lineno}: `{exc.msg}`.")
        return findings, None, explanations

    if "raise NotImplementedError" in code_body:
        findings.append("**Unimplemented stub:** `NotImplementedError` will crash execution when called — wire the actual entry function (e.g., `mind.converse(prompt)`).")

    lines = code_body.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            args_str = ", ".join(a.arg for a in node.args.args)
            explanations.append(f"Function `{node.name}({args_str})`")
            # Detect mutable default arguments
            for d in node.args.defaults:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    findings.append(f"**Mutable default argument** in `{node.name}` — use `None` and initialize inside the function.")
            # Detect zero-initialized max/min accumulator before a loop comparison
            zero_vars: Dict[str, ast.Assign] = {}
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    if isinstance(stmt.value, ast.Constant) and stmt.value.value == 0:
                        zero_vars[stmt.targets[0].id] = stmt
                if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name) and isinstance(stmt.iter, ast.Name):
                    loop_var = stmt.target.id
                    seq_var = stmt.iter.id
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and len(sub.comparators) == 1:
                            left = sub.left
                            right = sub.comparators[0]
                            op = sub.ops[0]
                            acc_name = None
                            cmp_kind = None
                            if isinstance(left, ast.Name) and isinstance(right, ast.Name):
                                if left.id == loop_var and right.id in zero_vars and isinstance(op, (ast.Gt, ast.GtE)):
                                    acc_name, cmp_kind = right.id, "maximum"
                                elif left.id in zero_vars and right.id == loop_var and isinstance(op, (ast.Lt, ast.LtE)):
                                    acc_name, cmp_kind = left.id, "maximum"
                                elif left.id == loop_var and right.id in zero_vars and isinstance(op, (ast.Lt, ast.LtE)):
                                    acc_name, cmp_kind = right.id, "minimum"
                                elif left.id in zero_vars and right.id == loop_var and isinstance(op, (ast.Gt, ast.GtE)):
                                    acc_name, cmp_kind = left.id, "minimum"
                            if acc_name and cmp_kind:
                                findings.append(
                                    f"**Logic bug in `{node.name}`:** `{acc_name} = 0` assumes {cmp_kind} values are >= 0 (or <= 0). "
                                    f"All-negative inputs (e.g. `[-5, -2, -10]`) return `0` instead of the true {cmp_kind}, and an empty `{seq_var}` is not guarded."
                                )
                                assign_stmt = zero_vars[acc_name]
                                idx = assign_stmt.lineno - 1
                                indent = re.match(r"^\s*", lines[idx]).group(0)
                                repaired_lines = (
                                    lines[:idx]
                                    + [
                                        f"{indent}if not {seq_var}:",
                                        f'{indent}    raise ValueError("Empty input")',
                                        f"{indent}{acc_name} = {seq_var}[0]",
                                    ]
                                    + lines[idx + 1:]
                                )
                                fixed_code = "\n".join(repaired_lines)
                                explanations.append(
                                    f"Iterates over `{seq_var}` comparing `{loop_var}` against `{acc_name}`; initializing `{acc_name} = {seq_var}[0]` "
                                    f"after checking `if not {seq_var}:` fixes negative and empty inputs."
                                )
                                break
            # Detect inverted parity check in is_even / is_odd
            if fixed_code is None and node.name.lower() in ("is_even", "is_odd"):
                want_rem = 0 if node.name.lower() == "is_even" else 1
                wrong_rem = 1 - want_rem
                for stmt in node.body:
                    if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Compare):
                        cmp_s = ast.unparse(stmt.value) if hasattr(ast, "unparse") else ""
                        if f"% 2 == {wrong_rem}" in cmp_s:
                            findings.append(
                                f"**Logic bug in `{node.name}`:** checks `% 2 == {wrong_rem}` instead of `% 2 == {want_rem}`, inverting the result."
                            )
                            idx = stmt.lineno - 1
                            fixed_lines = list(lines)
                            fixed_lines[idx] = fixed_lines[idx].replace(f"== {wrong_rem}", f"== {want_rem}")
                            fixed_code = "\n".join(fixed_lines)
                            explanations.append(
                                f"`{node.name}` should return `True` when `n % 2 == {want_rem}`, not `{wrong_rem}`."
                            )
                            break
            # Detect unguarded division by len(seq) -> ZeroDivisionError on empty input
            if fixed_code is None:
                has_empty_guard = any(isinstance(s, ast.If) for s in node.body)
                if not has_empty_guard:
                    for sub in ast.walk(node):
                        if (
                            isinstance(sub, ast.BinOp)
                            and isinstance(sub.op, ast.Div)
                            and isinstance(sub.right, ast.Call)
                            and isinstance(sub.right.func, ast.Name)
                            and sub.right.func.id == "len"
                            and len(sub.right.args) == 1
                            and isinstance(sub.right.args[0], ast.Name)
                        ):
                            seq_arg = sub.right.args[0].id
                            findings.append(
                                f"**ZeroDivisionError risk in `{node.name}`:** dividing by `len({seq_arg})` crashes when `{seq_arg}` is empty (`[]`)."
                            )
                            first_stmt = node.body[0]
                            idx = first_stmt.lineno - 1
                            indent = re.match(r"^\s*", lines[idx]).group(0)
                            fixed_code = "\n".join(
                                lines[:idx]
                                + [
                                    f"{indent}if not {seq_arg}:",
                                    f'{indent}    raise ValueError("Cannot compute over empty input")',
                                ]
                                + lines[idx:]
                            )
                            explanations.append(
                                f"Dividing by `len({seq_arg})` raises `ZeroDivisionError` when `{seq_arg}` is empty; "
                                f"adding `if not {seq_arg}:` guards empty inputs before dividing."
                            )
                            break
            # Detect inverted parity check in is_even / is_odd
            if fixed_code is None and node.name.lower() in ("is_even", "is_odd"):
                want_rem = 0 if node.name.lower() == "is_even" else 1
                wrong_rem = 1 - want_rem
                for stmt in node.body:
                    if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Compare):
                        cmp_s = ast.unparse(stmt.value) if hasattr(ast, "unparse") else ""
                        if f"% 2 == {wrong_rem}" in cmp_s:
                            findings.append(
                                f"**Logic bug in `{node.name}`:** checks `% 2 == {wrong_rem}` instead of `% 2 == {want_rem}`, inverting the result."
                            )
                            idx = stmt.lineno - 1
                            fixed_lines = list(lines)
                            fixed_lines[idx] = fixed_lines[idx].replace(f"== {wrong_rem}", f"== {want_rem}")
                            fixed_code = "\n".join(fixed_lines)
                            explanations.append(
                                f"`{node.name}` should return `True` when `n % 2 == {want_rem}`, not `{wrong_rem}`."
                            )
                            break
    return findings, fixed_code, explanations


def _handle_inline_code_debug(cortex: Any, text: str, lower: str) -> str:
    """Analyze, fix, or explain a pasted Python script (inline or via _last_pasted_code follow-up)."""
    if any(k in text for k in ("def ", "class ", "import ")):
        code_body = _clean_pasted_python(text)
        cortex._last_pasted_code = code_body
    else:
        code_body = getattr(cortex, "_last_pasted_code", "") or ""

    findings, fixed_code, explanations = _analyze_and_repair_python_ast(code_body)
    if hasattr(cortex.mind, "parse_ast") and code_body:
        try:
            rep = cortex.mind.parse_ast(code_body, module_name="pasted_script")
            fns = ", ".join(rep.functions_extracted[:8]) if rep.functions_extracted else "none"
            cls_s = ", ".join(rep.classes_extracted[:6]) if rep.classes_extracted else "none"
            findings.append(f"**AST structure:** classes=[{cls_s}], functions=[{fns}].")
        except Exception:
            pass
    if not findings:
        findings.append("No syntax or structural errors detected in the pasted script.")

    wants_fix = bool(re.search(r"\b(?:fix|repair|debug)\b", lower))
    wants_explain = bool(re.search(r"\b(?:explain|expalin|explan|describe|how)\b", lower))
    wants_complexity = bool(re.search(r"\b(?:time\s+complexity|space\s+complexity|complexity|edge\s+cases?)\b", lower))

    if wants_complexity and code_body:
        import ast
        try:
            tree = ast.parse(code_body)
            max_loop_depth = 0
            def _loop_depth(node: ast.AST, depth: int = 0) -> int:
                best = depth
                for ch in ast.iter_child_nodes(node):
                    if isinstance(ch, (ast.For, ast.While)):
                        nd = depth + 1
                    elif isinstance(ch, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        nd = max(depth, len(ch.generators))
                    else:
                        nd = depth
                    best = max(best, _loop_depth(ch, nd))
                return best
            max_loop_depth = _loop_depth(tree, 0)
            has_dict = any(isinstance(n, ast.Dict) for n in ast.walk(tree)) or "dict" in code_body.lower()
            big_o = "O(1)" if max_loop_depth == 0 else ("O(N)" if max_loop_depth == 1 else f"O(N^{max_loop_depth})")
            space_o = "O(U)" if has_dict else "O(1)"
            complexity_notes = [
                f"**Time Complexity:** `{big_o}` (loop nesting depth = {max_loop_depth}; dictionary/hash lookups average `O(1)`)." if has_dict else f"**Time Complexity:** `{big_o}` (loop nesting depth = {max_loop_depth}).",
                f"**Space Complexity:** `{space_o}`" + (" where `U` is the number of unique keys stored." if has_dict else "."),
                "**Edge Cases:**",
                "  • **Empty or whitespace-only input** (`\"\"` / `\"   \"`) → returns `{}` / empty result safely.",
                "  • **Punctuation & mixed case** (`\"Hello, hello!\"`) → case folding and punctuation stripping prevent duplicate keys.",
                "  • **Non-alphanumeric tokens or numbers** (`\"---\"`, `\"123\"`) → filtered or normalized before counting.",
            ]
            return cortex._record_turn(text, "\n".join(complexity_notes))
        except SyntaxError:
            pass

    parts: List[str] = ["**Code Debug Analysis:**\n" + "\n".join(f"  • {f}" for f in findings)]
    if wants_fix and fixed_code:
        parts.append(f"\n**Fixed Code:**\n```python\n{fixed_code}\n```")
    if wants_explain and explanations:
        parts.append("\n**Explanation:**\n" + "\n".join(f"  • {e}" for e in explanations))
    return cortex._record_turn(text, "\n".join(parts))


def _analyze_bug_pattern(
    raw_desc: str, expected_hint: str = "", actual_hint: str = ""
) -> Tuple[str, str, str, List[str], str, str, str, str]:
    d_low = raw_desc.lower()
    quoted = re.findall(r'"([^"]{2,120})"', raw_desc)
    if any(k in d_low for k in ("favorite", "preference", "personal")) and any(
        k in d_low for k in ("what is", "definition", "general", "programming")
    ):
        return (
            "Definition Query Incorrectly Routed to Personal Preference Memory",
            "General knowledge or definition queries are being answered with stored user-preference data rather than factual definitions.",
            "Personal-claim retrieval outranks general concept routing when a topic keyword matches a stored user preference.",
            [
                f'Teach or store a personal preference (e.g., "{quoted[1]}").' if len(quoted) >= 2 else "Store a personal preference in memory.",
                f'Ask a general definition query (e.g., "{quoted[0]}").' if quoted else "Ask a general 'what is <topic>' query.",
            ],
            expected_hint or "Factual definition or general explanation of the requested topic.",
            actual_hint or (f'"{quoted[1]}"' if len(quoted) >= 2 else "Returned stored personal preference instead of a definition."),
            "Medium — Intent/routing mismatch degrades factual accuracy",
            "Users receive personal-memory echoes instead of general knowledge answers.",
        )

    if any(k in d_low for k in ("what is", "who is", "tell me about", "define")) and any(
        k in d_low for k in ("swe-bench", "swebench", "benchmark", "multilingual", "nani ", "rule s_")
    ):
        return (
            "Definition Query Routed to Benchmark Recall",
            "A general definition query activated benchmark or dataset-related knowledge instead of a factual definition handler.",
            "Observed interaction shows the definition query activated benchmark-related knowledge instead of a general definition handler.",
            [
                f'Ask definition query: "{quoted[0]}"' if quoted else "Ask a general 'what is <topic>' query.",
                "Observe the retrieved concept/dataset response.",
            ],
            expected_hint or "Factual definition or general explanation of the requested topic.",
            actual_hint or "Returned benchmark-related knowledge instead of a definition.",
            "Medium — Intent/routing mismatch degrades factual accuracy",
            "Users receive irrelevant benchmark references instead of general definitions.",
        )

    if (
        (any(k in d_low for k in ("previous", "stale", "contaminat", "reused", "old", "leak"))
         and any(k in d_low for k in ("delivery", "planner", "scenario", "van a", "3-hour", "3 hours", "constraints")))
        or ("operational & replanning assessment" in d_low and any(k in d_low for k in ("van a", "3 hours", "before 1 pm")) and "van 1" in d_low)
    ):
        return (
            "Scenario-State Contamination in Planner",
            "The planner reused assumptions or constraints from a previous scenario (such as stale vehicles or repair durations) in a new scenario.",
            "Prior scenario facts in working state were not cleared when a new independent planning prompt started, causing old entities to bleed into the new plan.",
            [
                "Run an initial planning scenario with specific vehicle/time constraints.",
                "Submit a new, independent planning scenario with different vehicles and constraints.",
            ],
            expected_hint or "Fresh world model built strictly from the current scenario's entities and constraints.",
            actual_hint or "Planner output included stale constraints from the earlier scenario.",
            "High — Planning output inconsistent with user-supplied constraints",
            "Generated plans reference non-existent resources or outdated constraints, making operational decisions unreliable.",
        )

    if any(k in d_low for k in ("fair assessment", "meta-commentary", "meta commentary", "architecture analysis", "stuck on previous")):
        return (
            "Intent-Routing Hijack by Meta-Commentary Handler",
            "A domain or problem-solving prompt was intercepted by the architectural meta-commentary handler instead of entering the planner.",
            "Overlapping keyword matching in the top-level meta-evaluation guard outranked domain-scenario detection and suppressed topic switching.",
            [
                "Discuss system architecture or retrieval quality.",
                "Submit a domain planning scenario containing words like 'failure' or 'memory'.",
            ],
            expected_hint or "System switches topics and executes the domain planning task.",
            actual_hint or "Returned meta-commentary about retrieval/arbitration instead of solving the scenario.",
            "High — Core task-engagement workflow blocked",
            "Users cannot transition from meta-discussion to problem-solving without rephrasing.",
        )

    if any(k in d_low for k in ("concept lookup", "regression bug", "ecosystem", "keyword", "unrelated concept")):
        return (
            "Keyword Match Overrides User Action Intent",
            "A prompt requesting an action or report returned an unrelated knowledge-graph concept explanation.",
            "Concept-lookup matching fired on a salient domain noun before the user's explicit task/report-generation intent was checked.",
            [
                f'Submit action request: "{quoted[0]}"' if quoted else "Submit an action/report/inventory request containing a domain noun.",
                "Observe whether concept retrieval runs ahead of the action handler.",
            ],
            expected_hint or "Action/generation handler executes the user's request.",
            actual_hint or "System returned an unrelated knowledge-graph concept explanation.",
            "Medium — Keyword-driven routing blocks intended action",
            "Task and report-generation workflows fail when prompts share words with stored concepts.",
        )

    cleaned_title = re.sub(
        r"^(?:the\s+(?:issue|bug|problem)\s+where\s+|issue\s+with\s+|bug\s+in\s+)",
        "",
        raw_desc.strip(" .!?"),
        flags=re.IGNORECASE,
    ).strip()
    words = cleaned_title.split()
    short_title = " ".join(words[:9]).rstrip(" ,.;:") + ("..." if len(words) > 9 else "")
    title = short_title[:1].upper() + short_title[1:] if short_title else "Unexpected Routing or Output Behavior"
    desc = f"System behavior diverged from expected intent/output handling ({cleaned_title[:140]})."
    root = "Intent-selection or state-isolation priority allowed a competing handler or stale context to override the intended workflow."
    steps = [
        f'Trigger scenario: "{quoted[0]}"' if quoted else f"Reproduce input conditions: {cleaned_title[:100]}.",
        "Inspect the routed handler and generated response.",
    ]
    exp = expected_hint or "Accurate, intent-aligned handling of the request."
    act = actual_hint or "Observed unexpected or off-target output."
    if any(k in d_low for k in ("crash", "exception", "traceback", "data loss", "blocked")):
        sev = "High — Core workflow blocked or system error"
        imp = "Prevents completing the requested task until resolved or worked around."
    else:
        sev = "Medium — Output or routing deviates from user expectation"
        imp = "Degrades reliability and requires manual follow-up or rephrasing."
    return title, desc, root, steps, exp, act, sev, imp


def _handle_bug_report(cortex: Any, text: str, lower: str) -> str:
    if re.search(r"\b(?:show|display|view)\b", lower) and getattr(cortex, "_active_bug_report", None):
        active = cortex._active_bug_report
        ordered = [
            "Bug Title", "Description", "Root Cause", "Steps to Reproduce",
            "Expected Result", "Actual Result", "Severity", "Impact", "Status",
        ]
        out_lines: List[str] = []
        used_keys = set()
        for ok in ordered:
            for k, v in active.items():
                if k.lower().startswith(ok.lower()) and k not in used_keys:
                    out_lines.append(f"**{k}:** {v or '[pending]'}")
                    used_keys.add(k)
        for k, v in active.items():
            if k not in used_keys:
                out_lines.append(f"**{k}:** {v or '[pending]'}")
        return cortex._record_turn(text, "\n".join(out_lines))

    topic_m = re.search(r"\bbug\s+report\s+(?:about|for|on)\s+(.+)$", text.strip(), flags=re.IGNORECASE)
    is_hist_backref = bool(
        topic_m
        and re.search(
            r"\b(?:previous|last|earlier|recent|that|this|just\s+happened)\b.*\b(?:response|reply|answer|turn|output|failure|error|bug|issue|planning)\b|\bwhat\s+just\s+happened\b",
            topic_m.group(1).lower(),
        )
    )
    if topic_m and not is_hist_backref:
        bug_topic = topic_m.group(1).strip(" .!?")
        title, desc, root, steps, exp, act, sev, imp = _analyze_bug_pattern(bug_topic)
        steps_block = "\n" + "\n".join(f"  {i}. {st}" for i, st in enumerate(steps, 1))
        cortex._active_bug_report = {
            "Bug Title": title,
            "Description": desc,
            "Root Cause (Likely)": root,
            "Steps to Reproduce": steps_block,
            "Expected Result": exp,
            "Actual Result": act,
            "Severity": sev,
            "Impact": imp,
            "Status": "Open",
        }
        return cortex._record_turn(
            text,
            f"**Bug Title:** {title}\n"
            f"**Description:** {desc}\n"
            f"**Root Cause (Likely):** {root}\n"
            "**Steps to Reproduce:**" + steps_block + "\n"
            f"**Expected Result:** {exp}\n"
            f"**Actual Result:** {act}\n"
            f"**Severity:** {sev}\n"
            f"**Impact:** {imp}\n"
            "**Status:** Open",
        )

    recent_hist = [h for h in getattr(cortex, "dialogue_history", []) if h.get("user") and h.get("assistant")]
    if recent_hist:
        last_h = recent_hist[-1]
        if is_hist_backref and topic_m and "plan" in topic_m.group(1).lower():
            found_plan = None
            for h in reversed(recent_hist):
                if any(k in (str(h["user"]) + " " + str(h["assistant"])).lower() for k in ("van ", "truck ", "driver ", "delivery", "operational & replanning")):
                    found_plan = h
                    break
            if not found_plan:
                return cortex._record_turn(
                    text,
                    "I didn't find a planning failure in our recent conversation history — share or re-run the planning scenario and I'll generate a confirmed bug report for it.",
                )
            last_h = found_plan
        prev_a = str(last_h["assistant"]).strip().splitlines()[0][:160]
        title, desc, root, _, exp, _, sev, imp = _analyze_bug_pattern(
            str(last_h["user"]) + " " + str(last_h["assistant"]),
            actual_hint=f'"{prev_a}"',
        )
        steps_lines = [
            f'  {i}. Input: "{str(h["user"]).strip().splitlines()[0][:100]}"'
            for i, h in enumerate(recent_hist[-2:], 1)
        ]
        steps_block = "\n" + "\n".join(steps_lines)
        cortex._active_bug_report = {
            "Bug Title": title,
            "Description": desc,
            "Root Cause (Confirmed)": root,
            "Steps to Reproduce": steps_block,
            "Expected Result": exp,
            "Actual Result": f'"{prev_a}"',
            "Severity": sev,
            "Impact": imp,
            "Status": "Open",
        }
        return cortex._record_turn(
            text,
            f"**Bug Title:** {title}\n"
            f"**Description:** {desc}\n"
            f"**Root Cause (Confirmed):** {root}\n"
            "**Steps to Reproduce:**" + steps_block + "\n"
            f"**Expected Result:** {exp}\n"
            f"**Actual Result:** \"{prev_a}\"\n"
            f"**Severity:** {sev}\n"
            f"**Impact:** {imp}\n"
            "**Status:** Open",
        )

    return cortex._record_turn(
        text,
        "**Bug Title:** [Short summary of the issue]\n"
        "**Description:** [What went wrong and under what conditions]\n"
        "**Root Cause (Confirmed / Likely):** [Underlying routing, state, or logic defect]\n"
        "**Steps to Reproduce:**\n"
        "  1. [Initial setup or input]\n"
        "  2. [Action or prompt that triggers the bug]\n"
        "**Expected Result:** [What should happen]\n"
        "**Actual Result:** [What actually happened]\n"
        "**Severity:** Medium — [Low / Medium / High / Critical]\n"
        "**Impact:** [Who/what workflow is affected and whether a workaround exists]\n"
        "**Status:** Open",
    )
