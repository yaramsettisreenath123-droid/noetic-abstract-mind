"""
Human-Language Verbalizer & Natural Expression Engine for Noetic Mind.

Translates internal cognitive states, utility/value scores, causal chains,
belief confidences, and system diagnostics into clear, natural human language,
while preserving fenced code blocks and explicit technical formulas.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


_COMPUTER_TOKEN_MAP: Dict[str, str] = {
    "user_explicit_belief": "directly stated by you",
    "user_explicit": "directly stated by you",
    "insufficient_evidence": "not enough evidence yet",
    "local_profile": "your local profile",
    "safety_and_non_harm": "safety and non-harm",
    "reversibility_and_parsimony": "reversibility and resource protection",
    "exogenous_shock": "external shock",
    "intrinsic_strategy_flaw": "internal strategy flaw",
    "causal_confounder_and_intervention": "Causal Confounder & Intervention",
    "cross_session_transfer": "Cross-Session Transfer",
    "false_abstraction_and_safety_veto": "False-Abstraction & Safety Veto",
    "episodic_contradiction_revision": "Episodic Contradiction Revision",
    "exogenous_shock_attribution": "Exogenous Shock Attribution",
    "belief_revision_and_confidence": "Belief Revision & Confidence",
    "abstract_transfer_across_domains": "Abstract Transfer Across Domains",
    "adversarial_false_abstraction_rejection": "False-Abstraction Rejection",
    "value_veto_and_utility_alignment": "Value Veto & Utility Alignment",
    "goal_planning_and_lesson_reuse": "Goal Planning & Lesson Reuse",
    "world_sim_calibration_and_consolidation": "World Simulation Calibration",
}

_COMPUTER_LEAK_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"\bexpected_utility\s*="),
    re.compile(r"\bvalue_alignment\s*="),
    re.compile(r"\bvetoed\s*="),
    re.compile(r"\bknown_domains\s*="),
    re.compile(r"\bvalue_veto\s*:"),
    re.compile(r"\buser_explicit_belief\b"),
    re.compile(r"\bsteps_max\s*="),
    re.compile(r"\bsim_max\s*="),
    re.compile(r"\bwrite_quota\s*="),
    re.compile(r"\bmean_accuracy\s*="),
    re.compile(r"\bmean_calibration\s*="),
)


class HumanLanguageVerbalizer:
    """Converts internal machine/cognitive telemetry into natural human prose."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._nlu: Any = None
        self._critic: Any = None
        self._workspace: Any = None
        self._causal_engine: Any = None
        self.humanized_count: int = 0
        self.leaks_scrubbed_count: int = 0

    @staticmethod
    def humanize_identifier(token: str) -> str:
        """Convert snake_case or internal identifiers into readable English phrases."""
        raw = (token or "").strip()
        if not raw:
            return ""
        low = raw.lower()
        if low in _COMPUTER_TOKEN_MAP:
            return _COMPUTER_TOKEN_MAP[low]
        if raw.startswith("value_veto:"):
            reason = raw.split(":", 1)[1]
            if "safety" in reason:
                return "safety threshold check"
            if "core_integrity" in reason:
                return "core integrity check"
            return "value guardrail check"
        cleaned = re.sub(r"[_]+", " ", raw).strip()
        return cleaned

    @staticmethod
    def format_confidence(conf: float) -> str:
        pct = int(round(max(0.0, min(1.0, float(conf))) * 100))
        if pct >= 85:
            qual = "high confidence"
        elif pct >= 65:
            qual = "moderate-to-high confidence"
        elif pct >= 45:
            qual = "moderate confidence"
        else:
            qual = "low confidence"
        return f"{pct}% ({qual})"

    @staticmethod
    def format_veto_reason(reason: str) -> str:
        low = (reason or "").lower()
        if "safety" in low:
            return "it drops below the minimum safety threshold and risks too much of the remaining budget"
        if "core_integrity" in low:
            return "it conflicts with core integrity principles"
        return "it violates safety and reversibility guardrails"

    def score_human_readability(self, text: str) -> Dict[str, Any]:
        """Score whether a candidate response reads like human language rather than raw machine output."""
        if not text:
            return {"is_human_friendly": True, "score": 1.0, "leaks": []}
        # Ignore fenced code blocks when checking for robotic telemetry leaks
        prose = re.sub(r"```[\s\S]*?```", "", text)
        leaks: List[str] = []
        for pat in _COMPUTER_LEAK_PATTERNS:
            m = pat.search(prose)
            if m:
                leaks.append(m.group(0).strip())
        score = max(0.0, round(1.0 - 0.25 * len(leaks), 3))
        return {
            "is_human_friendly": len(leaks) == 0,
            "score": score,
            "leaks": leaks,
        }

    def verbalize(self, response: str, intent: str = "") -> str:
        """
        Ensure any user-facing response speaks in natural human language,
        scrubbing residual machine-style key=value or snake_case telemetry outside code blocks.
        """
        if not response or not isinstance(response, str):
            return response

        # Preserve fenced code blocks untouched (for coding / debugging replies)
        code_blocks: List[str] = []

        def _stash_code(match: re.Match) -> str:
            code_blocks.append(match.group(0))
            return f"__CODE_BLOCK_{len(code_blocks) - 1}__"

        prose = re.sub(r"```[\s\S]*?```", _stash_code, response)
        before = prose

        # Replace known internal identifiers
        for k, v in _COMPUTER_TOKEN_MAP.items():
            prose = re.sub(rf"\b{re.escape(k)}\b", v, prose)

        # Replace inline key=value machine dumps outside code blocks
        prose = re.sub(r"`?expected_utility\s*=\s*([0-9.]+)`?", lambda m: f"expected value {int(round(float(m.group(1)) * 100))}%", prose)
        prose = re.sub(r"`?value_alignment\s*=\s*([0-9.]+)`?", lambda m: f"value alignment {int(round(float(m.group(1)) * 100))}%", prose)
        prose = re.sub(r"`?vetoed\s*=\s*True`?", "blocked by safety guardrails", prose, flags=re.IGNORECASE)
        prose = re.sub(r"`?vetoed\s*=\s*False`?", "passed safety checks", prose, flags=re.IGNORECASE)
        prose = re.sub(r"`?conf\s*=\s*([0-9.]+)`?", lambda m: self.format_confidence(float(m.group(1))), prose)
        prose = re.sub(r"`?known_domains\s*=\s*(\d+)`?", r"\1 knowledge domains", prose)
        prose = re.sub(r"`?lessons\s*=\s*(\d+)`?", r"\1 evaluated lessons", prose)
        prose = re.sub(r"`?value_veto:safety\([^)]*\)`?", "safety threshold guardrail", prose)
        prose = re.sub(r"`?value_veto:core_integrity_violation\([^)]*\)`?", "core integrity guardrail", prose)

        # Restore fenced code blocks
        for idx, block in enumerate(code_blocks):
            prose = prose.replace(f"__CODE_BLOCK_{idx}__", block)

        self.humanized_count += 1
        if prose != before:
            self.leaks_scrubbed_count += 1

        if getattr(self.mind, "workspace", None) is not None and intent != "SKIP_EVENT":
            from ..workspace import CognitiveEventType
            if hasattr(CognitiveEventType, "RESPONSE_HUMANIZED"):
                self.mind.workspace.bus.emit(
                    CognitiveEventType.RESPONSE_HUMANIZED,
                    source="verbalizer",
                    payload={"scrubbed": prose != before, "length": len(prose)},
                )
        return prose

    def stats(self) -> Dict[str, Any]:
        return {
            "humanized_count": self.humanized_count,
            "leaks_scrubbed_count": self.leaks_scrubbed_count,
            "connected_to_core": self.mind is not None,
        }

    def compose_human_chat(self, text: str, mind: Any = None) -> Optional[str]:
        """Generate warm, natural human conversational replies strictly under Core authority."""
        from ..cognitive_architecture import ensure_core_cycle

        active_mind = mind or self.mind
        if active_mind is None or not ensure_core_cycle(active_mind, "HumanLanguageVerbalizer", "compose_human_chat"):
            return None
        raw = (text or "").strip()
        low = raw.lower()

        # 1. Casual greetings & check-ins
        if re.match(
            r"^(?:what'?s\s+up|sup|how'?s\s+it\s+going|how\s+is\s+(?:it\s+going|your\s+day)|good\s+(?:morning|afternoon|evening)|"
            r"are\s+you\s+there|you\s+there|let'?s\s+chat|can\s+we\s+(?:chat|talk)|talk\s+to\s+me|hey\s+there)\b[?!. ]*$",
            low,
        ):
            if "morning" in low:
                return "Good morning! How is your day starting off? Let me know what's on your mind or what you'd like to work through."
            if "afternoon" in low or "evening" in low:
                return "Hey there! Hope your day is going smoothly. What would you like to talk about or figure out?"
            if "chat" in low or "talk" in low:
                return "Of course — I'm right here. What's on your mind today?"
            return "Doing well and ready to talk! How are things going on your end, and what would you like to dive into?"

        # 2. Emotional / personal check-ins
        if any(p in low for p in ("rough day", "bad day", "hard day", "feeling down", "feel down", "i'm bored", "im bored", "i'm lonely", "i'm worried", "i feel lost")):
            if "bored" in low:
                return "We can fix that! Tell me something you're curious about, a puzzle you want to kick around, or a project idea you've been putting off."
            if "worried" in low or "lost" in low:
                return "It's completely normal to feel that way when a lot is moving at once. Want to talk through what's weighing on you most? Sometimes putting it into words makes the next step much clearer."
            return "I'm sorry it's been a tough day. You don't have to figure everything out at once — if you want to vent or break down whatever happened, I'm listening."

        if any(p in low for p in ("i'm happy", "im happy", "i'm excited", "im excited", "great day", "good news")):
            return "That's great to hear! What's going well today?"

        # 3. Conversational opinions, advice, and "why do people / how do I / what do you think"
        m_think = re.search(r"(?:what\s+do\s+you\s+think\s+(?:about|of)|your\s+thoughts\s+on|let'?s\s+talk\s+about)\s+(.+?)[?!.]*$", low)
        if m_think:
            return None

        if re.match(r"^(?:how\s+(?:do|can)\s+i\s+(?:stay|focus|deal|handle|cope|manage|improve|stop|overcome|learn|get\s+better)|any\s+advice\s+on)\b", low):
            clean_q = raw.rstrip("?!. ")
            if "procrastinat" in low:
                return (
                    "Most of the time, people don't procrastinate out of laziness — they put things off when a task feels too vague, too big, or emotionally uncomfortable. "
                    "Making the very first step tiny and concrete usually breaks the friction right away. Is there something specific you're trying to get started on?"
                )
            if "motivat" in low or "focus" in low:
                return (
                    "Motivation tends to follow action more than it precedes it. Picking one small, clear win you can finish in ten minutes builds momentum much faster than waiting to feel ready. "
                    "What are you working on right now?"
                )
            return (
                f"Thinking practically about \"{clean_q}\": the best starting point is usually to separate what you can control right away from what's just noise, "
                f"and test one small step before committing too much. Tell me a bit more about your situation and we can narrow it down together."
            )

        if "tell me something interesting" in low or "surprise me" in low:
            return (
                "Here's an interesting pattern from decision-making: two things that rise and fall together — like ice cream sales and swimming accidents — often have nothing to do with causing each other. "
                "Spotting the hidden third factor behind a pattern is one of the fastest ways to avoid bad decisions. Want to explore another idea like that?"
            )

        return None

    def adapt_to_user_style(self, reply: str, style: str = "balanced") -> str:
        """Adapt response length/tone to the user's preferred style."""
        return NaturalVerbalizer.adapt_to_user_style(reply, style=style)

    @staticmethod
    def clean_final_output(reply: str) -> str:
        """Strip leaked internal debug/UI labels and internal state traces before returning to the user."""
        if not reply:
            return reply
        lines = [ln for ln in str(reply).splitlines()]
        cleaned: List[str] = []
        _leak_re = re.compile(
            r"^\s*(?:(?:Ingest\s+Data|Parse\s+Code|Available\s+Modules\s*:|Debug\s+State\s*:|"
            r"Internal\s+Sources\s*:|Internal\s+Trace\s*:|Reasoning\s+Trace\s*:|State\d+\s*:|Event\d+\s*:)(?:\s|$)"
            r"|(?:Analogy|Solve|Help|Reasoning|SymPy|Z3)(?:\s*:|\s*$))",
            re.IGNORECASE,
        )
        for ln in lines:
            if _leak_re.match(ln):
                continue
            cleaned.append(ln)
        out = "\n".join(cleaned).strip()
        return out or reply


class NaturalVerbalizer:
    """Voice/UI layer helper: detects user tone, verbalizes structured specs, composes creative replies, and splits metadata."""

    @staticmethod
    def detect_user_tone(text: str) -> str:
        low = (text or "").lower()
        if any(w in low for w in ("broken", "doesn't work", "doesnt work", "failed again", "useless", "annoying", "frustrat", "why won't", "stuck")):
            return "frustrated"
        if any(w in low for w in ("confused", "what do you mean", "don't understand", "unclear", "lost me", "huh")):
            return "confused"
        if any(w in low for w in ("thank", "thanks", "awesome", "great job", "helpful", "appreciate")):
            return "grateful"
        if "?" in low or any(w in low for w in ("how", "why", "what", "curious", "wonder")):
            return "curious"
        return "neutral"

    @staticmethod
    def verbalize(spec: Dict[str, Any]) -> str:
        intent = spec.get("intent", "")
        missing = list(spec.get("missing") or [])
        location = spec.get("location")
        tone = spec.get("tone", "neutral")
        prefix = "I hear your frustration — " if tone == "frustrated" else ""
        if intent == "WEATHER_FORECAST":
            loc_str = f" for {str(location).title()}" if location else ""
            if "live_internet" in missing:
                return f"{prefix}I am offline and cannot fetch live weather data{loc_str}."
            return f"{prefix}Here is the weather summary{loc_str}."
        if missing:
            return f"{prefix}I need more information ({', '.join(str(m) for m in missing)}) to answer accurately."
        return f"{prefix}Completed {intent.lower().replace('_', ' ')}."

    @staticmethod
    def compose_creative(mind: Any, topic: str, kind: str = "poem") -> str:
        clean_topic = (topic or "the world").strip().rstrip(".!?")
        if kind == "story":
            return (
                f"Once upon a time, {clean_topic} became the spark of a quiet discovery. "
                f"Step by step, curiosity turned small observations into lasting understanding, "
                f"and every setback taught a clearer way forward."
            )
        if kind == "haiku":
            return (
                f"Quiet {clean_topic}\n"
                f"Patterns waking in the mind\n"
                f"Clear thought lights the way"
            )
        return (
            f"A quiet thought on {clean_topic}:\n"
            f"In small details, deeper patterns hide,\n"
            f"Each question opens doors we never tried,\n"
            f"And steady reason turns the fog to light."
        )

    @staticmethod
    def split_reply_and_metadata(reply: str, mind: Any = None) -> Tuple[str, Optional[str], List[str]]:
        text = reply or ""
        conf_badge: Optional[str] = None
        m_conf = re.search(r"\*\*Confidence:\s*(\d+%)\*\*", text)
        if m_conf:
            conf_badge = m_conf.group(1)
        elif mind is not None and getattr(mind, "last_confidence", None) is not None:
            conf_badge = f"{int(round(float(mind.last_confidence) * 100))}%"

        trace_lines: List[str] = []
        m_trace = re.search(r"\n*\*\*Reasoning Trace:\*\*\n([\s\S]*)$", text)
        if m_trace:
            trace_lines = [ln.lstrip("-• ").strip() for ln in m_trace.group(1).splitlines() if ln.strip()]
            text = text[: m_trace.start()]
        elif mind is not None and getattr(mind, "last_reasoning_trace", None):
            trace_lines = list(mind.last_reasoning_trace)

        # Strip "Here are **3 possible explanations / next steps**:" block for clean UI bubble
        m_exp = re.search(r"\n*Here are \*\*3 possible explanations[^\n]*\n[\s\S]*$", text)
        if m_exp:
            text = text[: m_exp.start()]

        return text.strip(), conf_badge, trace_lines

    @staticmethod
    def adapt_to_user_style(reply: str, style: str = "balanced") -> str:
        """Adapt response length/tone to the user's preferred style."""
        text = (reply or "").strip()
        st = (style or "balanced").strip().lower()
        if not text or st in {"balanced", "default", "normal"}:
            return text
        if st == "concise":
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            return lines[0] if lines else text
        if st == "casual":
            return re.sub(r"\bI do not\b", "I don't", text)
        return text
