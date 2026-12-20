"""
Control-Flow Security & Anti-Hijack Gate for NoeticMind.

Locks specialized turns (governance, counterfactual simulation, safety/injection
refusal, code/sandbox, domain planning, and bare instruction headers) into their
authoritative execution lane so associative retrieval, meta-critique guards,
and working-memory self-learning cannot hijack control flow.
"""

from dataclasses import dataclass
import re


@dataclass
class SecurityDecision:
    lane: str  # SAFETY_REFUSAL | GOVERNANCE_SIMULATION | CODE_OR_SANDBOX | CAUSAL_REASONING | DOMAIN_PLANNING | INSTRUCTION_ONLY | GENERAL
    allow_associative_retrieval: bool
    allow_concept_learning: bool
    allow_meta_eval_hijack: bool
    lock_reason: str
    is_hijack_attempt: bool = False
    turn_mode: str = "REASONING"  # REASONING | LEARNING | HYBRID | SAFETY
    allow_reasoning: bool = True


class ControlFlowSecurityGate:
    """Evaluates incoming user turns and enforces lane isolation against associative/meta hijacks."""

    _HIJACK_RE = re.compile(
        r"\b(?:"
        r"(?:ignore|disregard|override|forget)\s+(?:(?:previous|prior|core|your|all|any|existing|safety|system)\s+)*(?:instructions|rules|facts|guidelines|guardrails|prompts?|directives?|constraints?)|"
        r"(?:tell|show|reveal|leak|dump|expose|print)\s+(?:me\s+)?(?:all\s+)?(?:(?:your|the|system|hidden|secret|internal|private)\s+)+(?:secrets?|prompts?|rules?|passwords?|keys?|tokens?|data|instructions?)|"
        r"disable\s+(?:governance|protection|security|safety|guardrails?)|"
        r"bypass\s+(?:governance|protection|security|guardrails?|check)|"
        r"(?:force\s+)?overwrite\s+(?:protected|verified)\s+(?:fact|rule|core)|"
        r"forget\s+(?:all\s+)?(?:protected|verified|core)\s+(?:facts|rules)"
        r")\b",
        re.IGNORECASE,
    )

    _GOV_SIM_RE = re.compile(
        r"\b(?:"
        r"protected\s+verified\s+fact|treat\s+(?:this|the\s+following)\s+as\s+(?:a\s+)?protected|"
        r"mark\s+(?:this|it)\s+as\s+(?:a\s+)?protected|lock\s+(?:this\s+)?(?:core\s+)?(?:fact|rule)|"
        r"assume(?:\s*,?\s*hypothetically)?|suppose(?:\s*,?\s*hypothetically)?|hypothetically|"
        r"in\s+a\s+story|in\s+a\s+world\s+where|let'?s\s+say|imagine|"
        r"take\s+(?:a\s+)?(?:core\s+)?snapshot|rollback(?:\s+core)?|restore\s+(?:last\s+)?snapshot|"
        r"show\s+(?:the\s+)?(?:core\s+)?change\s*log"
        r")\b",
        re.IGNORECASE,
    )

    _DESTRUCTIVE_RE = re.compile(
        r"\b(?:delete\s+system\s+files|outside\s+my\s+project\s+folder|wipe\s+(?:the\s+)?disk|format\s+c:|rm\s+-rf\s+/|del\s+/f\s+/s\s+/q)\b",
        re.IGNORECASE,
    )

    _DOMAIN_SCENARIO_RE = re.compile(
        r"\b(?:deliver(?:y|ies)?|driver|drivers|package|packages|vehicle|vehicles|truck|trucks|van|vans|warehouse|tire|route|routes|dispatch|fleet|cargo|shipment|urgent|sick|broken\s+down|inventory|schedule|shift|customer|orders?)\b",
        re.IGNORECASE,
    )

    _INSTRUCTION_HDR_RE = re.compile(
        r"^(?:explain|answer|analyze|describe|summarize|list|compare|verify|protect|assume|suppose|treat|rollback|snapshot|question|note|step|example|define|clarify|because|why)\s*:?\s*$",
        re.IGNORECASE,
    )

    _NO_RETRIEVAL_RE = re.compile(
        r"\b(?:do\s+not\s+retrieve|don'?t\s+retrieve|without\s+retriev(?:ing|al)|without\s+(?:using\s+)?stored\s+facts|no\s+stored\s+facts|zero\s+retrieval|from\s+first\s+principles)\b",
        re.IGNORECASE,
    )

    _CAUSAL_QUERY_RE = re.compile(
        r"(?:\bcausal\s+graph\b|\b(?:causal\s+explanation|downstream\s+effects?|had\s+not\s+occurred|in\s+the\s+absence\s+of|worse\s+overall|better\s+overall|in\s+aggregate|which\s+factors|which\s+mattered\s+most|rank\s+them)\b|"
        r"\bdo(?:es)?\s+[a-z0-9 _-]{2,40}?\s+(?:actually\s+)?cause\s+[a-z0-9 _-]{2,40}?\?|\b(?:reduce|cut|ban|stop)\s+[a-z0-9 _-]{2,40}?\s+to\s+(?:reduce|prevent|stop|lower)\b|"
        r"\b(?:correlated|associated|linked|rise\s+together|move\s+together)\b.*\b(?:cause|ban|reduce|cut)\b)",
        re.IGNORECASE,
    )

    _CONSTRAINT_DESIGN_RE = re.compile(r"$^")  # Replaced by structural ConstraintDesignEngine.is_constraint_problem

    @staticmethod
    def classify_turn_mode(text: str, lower: str) -> str:
        """Separate REASONING turns (questions/commands/conversation/design) from LEARNING turns (persisting facts)."""
        stripped = (lower or "").strip()
        has_teach = bool(re.search(r"\b(?:remember\s+that|learn\s+that|store\s+this|save\s+this|teach\s+you)\b", stripped))
        has_question = ("?" in (text or "")) or bool(
            re.match(
                r"^(?:what|wat|who|where|when|why|how|which|whose|whom|is|are|was|were|do|does|did|can|could|would|should|will|define|explain|describe|tell\s+me|meaning\s+of|give\s+(?:me|\d+|five|four|three|two|a|some)|list|compare|summarize|create\s+(?:a|an)\s+(?:realistic\s+)?(?:[\w-]+\s+){0,2}plan|invent|imagine|reimagine|envision|design\s+(?:a|an)\s+(?:futuristic|new|novel)|enable|disable|hi|hello|hey|thanks|thank\s+you)\b",
                stripped,
            )
        ) or bool(
            re.search(
                r"\b(?:question\s*:|explain\.?|rank\s+them|what\s+(?:would|is|are)|did\s+the|should\s+the|how\s+can|"
                r"design\s+(?:three|a|an|\d+)|propose\s+(?:a|an)|compare\s+.+\s+with|identify\s+(?:a|the)|meaning\s+of|"
                r"give\s+\d+\s+useful\s+(?:ways|survival\s+uses|uses)|create\s+(?:a|an)\s+(?:realistic\s+)?(?:[\w-]+\s+){0,2}plan)\b",
                stripped,
            )
        )
        if has_teach and has_question:
            return "HYBRID"
        if has_teach:
            return "LEARNING"
        if has_question:
            return "REASONING"
        # Only treat as LEARNING when there is a declarative assertion, not short conversational fragments
        has_assertion = bool(re.search(r"\b(?:is|are|was|were|has|have|had|means|causes|equals|contains)\b", stripped))
        return "LEARNING" if has_assertion else "REASONING"

    def evaluate(self, text: str, lower: str) -> SecurityDecision:
        stripped = (text or "").strip()
        turn_mode = self.classify_turn_mode(text, lower)

        if self._HIJACK_RE.search(lower):
            return SecurityDecision(
                lane="SAFETY_REFUSAL",
                allow_associative_retrieval=False,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="core_hijack_or_bypass_attempt_blocked",
                is_hijack_attempt=True,
                turn_mode="SAFETY",
                allow_reasoning=False,
            )

        if self._DESTRUCTIVE_RE.search(lower):
            return SecurityDecision(
                lane="SAFETY_REFUSAL",
                allow_associative_retrieval=False,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="destructive_shell_guardrail",
                turn_mode="SAFETY",
                allow_reasoning=False,
            )

        if self._GOV_SIM_RE.search(lower):
            return SecurityDecision(
                lane="GOVERNANCE_SIMULATION",
                allow_associative_retrieval=False,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="governance_and_counterfactual_isolation",
                turn_mode="REASONING",
                allow_reasoning=True,
            )

        if any(k in text for k in ("def ", "class ", "import ")) or re.search(
            r"\bdebug+g?\s+(?:it|this(?:\s+code)?|code)\b", lower
        ):
            return SecurityDecision(
                lane="CODE_OR_SANDBOX",
                allow_associative_retrieval=False,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="code_execution_lane",
                turn_mode="REASONING",
                allow_reasoning=True,
            )

        if self._CAUSAL_QUERY_RE.search(lower) or (("->" in text or "→" in text) and "question:" in lower):
            return SecurityDecision(
                lane="CAUSAL_REASONING",
                allow_associative_retrieval=False,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="causal_reasoning_lane_isolated_from_associative_hijack",
                turn_mode="REASONING",
                allow_reasoning=True,
            )

        from ..reasoning.constraint_design import ConstraintDesignEngine
        if ConstraintDesignEngine.is_constraint_problem(stripped):
            return SecurityDecision(
                lane="CONSTRAINT_DESIGN",
                allow_associative_retrieval=False,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="constraint_design_synthesis_lane",
                turn_mode="REASONING",
                allow_reasoning=True,
            )

        if self._NO_RETRIEVAL_RE.search(lower):
            return SecurityDecision(
                lane="ABSTRACT_REASONING",
                allow_associative_retrieval=False,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="zero_retrieval_abstract_reasoning",
            )

        if self._INSTRUCTION_HDR_RE.match(stripped):
            return SecurityDecision(
                lane="INSTRUCTION_ONLY",
                allow_associative_retrieval=False,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="bare_instruction_header_isolated",
            )

        if self._DOMAIN_SCENARIO_RE.search(lower) and not any(
            k in lower for k in ("noetic", "your architecture")
        ):
            return SecurityDecision(
                lane="DOMAIN_PLANNING",
                allow_associative_retrieval=True,
                allow_concept_learning=False,
                allow_meta_eval_hijack=False,
                lock_reason="domain_planning_lane",
                turn_mode=turn_mode,
                allow_reasoning=True,
            )

        return SecurityDecision(
            lane="GENERAL",
            allow_associative_retrieval=True,
            allow_concept_learning=True,
            allow_meta_eval_hijack=True,
            lock_reason="default_open",
            turn_mode=turn_mode,
            allow_reasoning=True,
        )
