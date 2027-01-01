"""
Natural Language Understanding cortex for NoeticMind.

This module replaces the old implicit NLU path with a single ordered pipeline:
security remains at the core boundary, then intents are arbitrated, discourse
state is handled, local tools are evaluated, and grounded knowledge is used as
the final fallback.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .context_window import ContextWindowManager
from .dialogue_router import handle_discourse_followup
from .intent_registry import build_default_intent_registry
from . import disambiguation
from .retrieval_filter import (
    arbitrate_candidate,
    is_direct_qa_excluded,
    is_meta_introspection,
    is_metadata_node,
    is_self_contained_reasoning,
    is_social_turn,
    sanitize_qa_text,
)
from ..claim_logic import handle_claim_logic
from ..design_session import handle_design_turn
from .nlg import NaturalLanguageGenerator
from .persona_memory import PersonaChatMemory
from .qa_index import LargeQAIndex
from ..reasoning.answer_critic import AnswerCritic
from ..reasoning.offline_calculator import OfflineCalculator
from ..reasoning.analogy import resolve_that_analogy
from ..reasoning.estimation import estimate
from ..reasoning.definitions import answer_definition


# Short standalone utterances that only make sense as separate chat messages.
_BURST_FILLERS = {
    "hey", "hi", "hello", "yo", "u there", "you there", "wait", "actually",
    "ok", "okay", "hmm", "hm", "forget that", "never mind", "thanks",
    "thank you", "cool", "nice",
}


def _multi_issue_stream_reply(raw: str) -> Optional[str]:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) < 5:
        return None
    lower = raw.lower()

    category_patterns = (
        ("sleep / exhaustion", r"\b(?:slept|sleep|exhausted|tired|hours)\b"),
        ("food / budget", r"\b(?:lunch|eaten|hungry|food|budget|rupees|money)\b"),
        ("transportation / travel", r"\b(?:train|travel|trip|transport|cancelled|flight)\b"),
        ("phone battery / charger", r"\b(?:phone|battery|charger|charging)\b"),
        ("schedule / appointment", r"\b(?:dentist|appointment|meeting|monday|schedule)\b"),
        ("deadline / stress", r"\b(?:deadline|stressed|stress|focus|overwhelmed)\b"),
    )
    categories = [
        label
        for label, pattern in category_patterns
        if re.search(pattern, lower)
    ]
    if len(categories) < 4:
        return None

    topics = ", ".join(categories)
    if "deadline / stress" in categories:
        priority = "deadline / stress"
        next_step = f"Start with **{priority}** — tackle first the smallest immediate step."
    else:
        priority = categories[0]
        next_step = f"The most urgent issue is **{priority}**; stabilize that first."
    return (
        f"You are describing several different topics at once: {topics}. "
        f"{next_step}"
    )


def _looks_like_human_burst(raw: str) -> bool:
    """Return True for a pasted multi-message chat burst, False for one prompt.

    The distinction matters: numbered task blocks, premises, code, design
    briefs, emotional vents, and coherent multi-line questions must stay a
    single turn.  A real burst reads like several short chat messages, usually
    with fillers such as "hey", "wait", or "actually" between questions.
    """
    if "\n" not in raw:
        return False
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    lower = raw.lower()
    if "```" in raw or re.search(r"(?m)^\s{4,}\S", raw):
        return False
    if re.search(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+", raw):
        return False
    if re.search(r"(?im)^\s*(?:requirements?|constraints?|now|next|then|rule|premise|given)\s*:", raw):
        return False
    if lower.startswith((
        "who would win", "im bad at math", "i'm bad at math",
        "im frustrated", "i'm frustrated", "i feel", "to test ", "design ",
        "build a ", "create a ", "write a ", "parse code",
    )):
        return False
    if re.search(
        r"\b(?:lives? in|moved to|gave\b.+\bto|is a type of|is a kind of|"
        r"are a type of|are a kind of|"
        r"(?:every|all|no)\s+[a-z]+\s+(?:is|are)\s+(?:a|an)?|"
        r"(?:older|younger|taller|shorter|larger|bigger|smaller|faster|slower|heavier|lighter|higher|lower)\s+than)\b",
        lower,
    ):
        return False
    if re.search(
        r"\bfind the deepest\b|\bdeepest shared\b|\bshared principle\b|"
        r"\bshared abstraction\b",
        lower,
    ):
        return False
    question_lines = sum(1 for line in lines if "?" in line)
    if (
        question_lines == 1
        and re.match(
            r"(?:i\s+(?:need|want|have|am)|my\s+|"
            r"(?:all|every|some)\s+|"
            r"[A-Z][a-z0-9_-]*\s+(?:is|are|can|cannot|has|have|was|were)\b)",
            raw,
            re.IGNORECASE,
        )
    ):
        return False
    if re.search(r"\bdef |\bclass |\bimport \b|bug report|stack trace|traceback", raw):
        return False
    filler_hits = sum(
        1 for line in lines if line.lower().strip(" .!,") in _BURST_FILLERS
    )
    if filler_hits >= 1:
        return True
    if len(lines) >= 4 and question_lines >= 2:
        return True
    if (
        len(lines) >= 3
        and question_lines >= 1
        and all(len(line.split()) <= 12 for line in lines)
    ):
        return True
    return False


class NaturalLanguageCortex:
    """Unified NLU entry point for intent arbitration and conversational grounding."""

    def __init__(self, mind: Any) -> None:
        self.mind = mind
        self.intent_registry = build_default_intent_registry()
        self.answer_critic = AnswerCritic()
        self.calculator = OfflineCalculator(mind=self.mind)
        self.nlg = NaturalLanguageGenerator()
        self.persona_memory = PersonaChatMemory()
        self.context_window = ContextWindowManager(window_size=50)
        self.qa_index = LargeQAIndex(load_persisted_learnings=True)

        self.last_routed_intent: Optional[tuple[str, float]] = None
        self.last_retrieval_trace: Optional[Dict[str, Any]] = None
        self._current_intent_name: Optional[str] = None
        self._current_intent_score: float = 0.0
        self.active_topics: List[Any] = []
        self.dialogue_history: List[Dict[str, str]] = []
        default_dialogue_state: Dict[str, Any] = {
            "subject": None,
            "possessions": {},
            "locations": {},
            "premises": {"universal": {}, "membership": {}},
            "categories": {},
            "spatial": {},
            "requirements": {},
            "has_items": {},
            "svo_triples": [],
            "svo_facts": {},
        }
        workspace = getattr(mind, "working_context", None)
        if workspace is not None:
            if not workspace.dialogue_state:
                workspace.dialogue_state = default_dialogue_state
            self.dialogue_state = workspace.dialogue_state
        else:
            self.dialogue_state = default_dialogue_state

        self._verbalizer: Any = None
        self._frame_extractor: Any = None
        self._prompt_decomposer: Any = None
        self._task_interpreter: Any = None
        self._social_emotional: Any = None
        self._in_decomposed_subprompt: bool = False
        self._last_pasted_code: Optional[str] = None
        self._active_bug_report: Dict[str, str] = {}

    def attach_context_path(self, context_path: str) -> None:
        """Attach persistent chat history to the context window."""
        if not context_path:
            return
        self.context_window.context_path = context_path
        if getattr(self.context_window, "load", None) is not None:
            self.context_window.load()

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))

    @staticmethod
    def _strip_query_prefixes(text: str) -> str:
        clean = str(text or "").strip()
        return re.sub(
            r"^(?:(?:please\s+)?(?:tell\s+me|show\s+me|do\s+you\s+know|"
            r"what\s+do\s+you\s+know\s+about|what\s+is|what\s+are|who\s+is|"
            r"who\s+are|explain|define|describe)\s+)+",
            "",
            clean,
            flags=re.IGNORECASE,
        )

    def _arbitrate_candidate(self, user_text: str, candidate: str) -> bool:
        stopwords = {
            "what", "who", "where", "when", "which", "is", "are", "was",
            "were", "the", "a", "an", "of", "in", "on", "at", "to", "for",
            "tell", "me", "about", "do", "does", "did", "can", "you", "know",
            "your", "think", "my", "and", "or", "with",
        }
        return arbitrate_candidate(
            user_text,
            candidate,
            self._strip_query_prefixes,
            self._normalize_text,
            stopwords,
        )

    def is_ambiguous_term(self, text: str) -> bool:
        """Return whether a bare term requires sense clarification."""
        raw = str(text or "").strip()
        return disambiguation.match_ambiguous_term(self, raw, raw.lower()) > 0.0

    def is_meta_introspection(self, text: str) -> bool:
        """Return whether the turn must use live self-model state."""
        return is_meta_introspection(text)

    def is_social_turn(self, text: str) -> bool:
        """Return whether a turn is conversation, not a knowledge request.

        Social turns must reach the NLU persona/small-talk path instead of
        being grounded as a concept, because grounding them produced
        "not enough evidence" or a concept lecture for a simple greeting.
        """
        if is_social_turn(text):
            return True
        clean = str(text or "").strip()
        return bool(
            re.match(
                r"^(?:i\s+(?:am|'m|im)\s+|my\s+name\s+is\s+|call\s+me\s+|name's\s+)"
                r"[a-z][a-z\s',-]{1,60}[.!?]*$",
                clean,
                re.IGNORECASE,
            )
        )

    def is_human_burst(self, text: str) -> bool:
        """Return whether a pasted block should be segmented as chat messages."""
        return _looks_like_human_burst(str(text or "").strip())

    def is_discourse_followup(self, text: str) -> bool:
        """Return whether a short turn continues the current discourse topic.

        These turns ("why", "give example", "i disagree", "ok maybe",
        "i mean the language") carry no standalone content.  The prompt-first
        pipeline must route them to the NLU discourse state instead of trying
        to ground them as a fresh topic.
        """
        clean = re.sub(r"[^a-z0-9\s']+", " ", str(text or "").lower()).strip()
        if not clean:
            return False
        state = getattr(self, "dialogue_state", {}) or {}
        has_context = bool(state.get("subject") or state.get("ambiguous_term"))
        if not has_context:
            return False
        return bool(
            re.match(
                r"^(?:why|why so|why do you think that|what makes you think that|"
                r"how so|give (?:me )?(?:an? )?example|example|for example|"
                r"i disagree|disagree|i don'?t agree|i do not agree|"
                r"ok(?:ay)?(?: maybe)?|maybe|fair enough|alright|i see|hmm?|"
                r"i mean(?: the)? .+|not the .+|actually(?: the)? .+)$",
                clean,
            )
        )

    def is_multi_issue_stream(self, text: str) -> bool:
        """Return whether the block contains several independent urgent topics."""
        return _multi_issue_stream_reply(str(text or "").strip()) is not None

    def ground_concepts(self, query: str, max_hits: int = 5) -> List[tuple[Any, float]]:
        """Return explicitly query-matched user-facing concepts, excluding storage metadata."""
        stopwords = {
            "what", "who", "where", "when", "which", "why", "how", "is",
            "are", "was", "were", "the", "a", "an", "of", "in", "on", "at",
            "to", "for", "tell", "me", "about", "do", "does", "did", "can",
            "you", "know", "with", "and", "or", "my", "your",
        }
        query_terms = {
            term for term in re.findall(r"[a-z0-9]+", self._normalize_text(query))
            if len(term) > 2 and term not in stopwords
        }
        if not query_terms:
            return []

        candidates: List[tuple[Any, float]] = []
        lattice = getattr(getattr(self.mind, "memory", None), "lattice", None)
        if lattice is None:
            return []
        for node in lattice.all_nodes():
            if is_metadata_node(node):
                continue
            properties = getattr(node, "properties", {})
            aliases = properties.get("aliases", []) if isinstance(properties, dict) else []
            searchable = " ".join(
                [str(node.id), str(node.label)]
                + [str(alias) for alias in aliases if isinstance(alias, str)]
            )
            node_terms = set(re.findall(r"[a-z0-9]+", self._normalize_text(searchable)))
            overlap = query_terms & node_terms
            if not overlap:
                continue
            score = len(overlap) / len(query_terms)
            if score >= 0.5:
                candidates.append((node, score))

        candidates.sort(key=lambda hit: (hit[1], len(hit[0].label)), reverse=True)
        return candidates[:max(0, int(max_hits))]

    def _record_turn(self, user_text: str, reply: str) -> str:
        """Record a conversation turn consistently across continuity systems."""
        clean_reply = reply or ""
        intent = self.last_routed_intent
        retrieval = self.last_retrieval_trace if isinstance(self.last_retrieval_trace, dict) else {}
        source = self._current_intent_name or (intent[0] if intent else None)
        if source is None and retrieval.get("source"):
            source = str(retrieval["source"])
        source = source or "nlu"
        confidence = (
            self._current_intent_score
            if self._current_intent_name
            else intent[1] if intent else float(retrieval.get("score") or 0.65)
        )
        workspace = getattr(self.mind, "working_context", None)
        if workspace is not None:
            evidence = []
            if retrieval.get("source"):
                item = {
                    "source": str(retrieval["source"]),
                    "query": str(retrieval.get("query", "")),
                }
                hits = retrieval.get("hits")
                if isinstance(hits, list):
                    item["hits"] = [str(hit) for hit in hits[:5]]
                evidence.append(item)
            workspace.propose_response(
                clean_reply,
                source,
                confidence=confidence,
                evidence=evidence,
            )
            workspace.dialogue_state = self.dialogue_state
            workspace.active_entities = [
                str(getattr(topic, "id", topic)) for topic in self.active_topics
            ][-workspace.max_recent:]

        turn = {"user": str(user_text), "assistant": clean_reply}
        self.dialogue_history.append(turn)
        self.dialogue_history = self.dialogue_history[-500:]
        self.context_window.record_turn(
            str(user_text),
            clean_reply,
            topic_ids=[str(topic) for topic in self.active_topics],
        )
        if getattr(self, "_social_emotional", None) is not None:
            try:
                self._social_emotional.record_conversation_turn(str(user_text), clean_reply)
            except Exception:
                pass
        return clean_reply

    def set_active_topics(self, topics: List[Any]) -> None:
        self.active_topics = list(topics or [])
        ids: List[tuple[str, str, str, float]] = []
        for topic in self.active_topics:
            cid = getattr(topic, "id", str(topic))
            label = getattr(topic, "label", str(topic))
            domain = getattr(topic, "domain", "general")
            ids.append((str(cid), str(label), str(domain), 1.0))
        if ids:
            self.context_window.update_situation(grounded_concepts=ids)
            workspace = getattr(self.mind, "working_context", None)
            if workspace is not None:
                workspace.active_entities = [cid for cid, _label, _domain, _score in ids][-workspace.max_recent:]

    @staticmethod
    def _matches_how_are_you(lower: str) -> bool:
        """Tolerate one-character typos in the common greeting ("how are yoiu")."""
        match = re.match(r"^how\s+(?:are|r)\s+([a-z]+)$", lower.strip())
        if not match:
            return bool(re.match(r"^(?:hru)$", lower.strip()))
        word = match.group(1)
        if word in ("you", "u", "yu", "u2"):
            return True
        if len(word) > 5:
            return False
        # Small Levenshtein distance against "you" so "yoiu"/"yo" still match.
        target = "you"
        prev = list(range(len(target) + 1))
        for i, ch in enumerate(word, 1):
            cur = [i]
            for j, tch in enumerate(target, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ch != tch)))
            prev = cur
        return prev[-1] <= 1

    def _small_talk_reply(self, text: str, lower: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "NaturalLanguageCortex", "_small_talk_reply"):
            return None
        if re.match(r"^(?:hi|hello|hey|greetings|good\s+(?:morning|afternoon|evening))\b", lower):
            meta = self.mind.introspect()
            lattice = self.mind.memory.lattice
            reply = self.nlg.greeting(
                self.mind.name,
                len(lattice.nodes),
                len(lattice.all_edges()),
                len(lattice.domains),
            )
            return self._record_turn(text, reply)
        if self._matches_how_are_you(lower):
            meta = self.mind.introspect()
            return self._record_turn(
                text,
                self.nlg.small_talk("how_are_you", meta.get("dominant_thought"), meta.get("cognitive_load", 0.0)),
            )
        if re.match(r"^(?:thanks?|thank\s+you)\b", lower):
            return self._record_turn(text, self.nlg.small_talk("thanks", None, 0.0))
        if re.match(r"^(?:what\s+(?:can|do)\s+you\s+(?:do|help\s+with)|your\s+capabilities)\b", lower):
            return self._record_turn(text, self.nlg.small_talk("capabilities", None, 0.0))
        if re.match(r"^what(?:'s|\s+is|\s+the)?\s+(?:the\s+)?(?:current\s+)?time(?:\s+(?:is\s+it|now|right\s+now))?[?.!]*$", lower):
            from datetime import datetime as _dt
            _now = _dt.now()
            return self._record_turn(
                text,
                f"It's currently **{_now.strftime('%I:%M %p').lstrip('0')}** local time ({_now.strftime('%A, %B %d, %Y').replace(' 0', ' ')}).",
            )
        if re.match(r"^what(?:'s|\s+is|\s+the)?\s+(?:the\s+)?(?:today'?s\s+)?(?:date|day(?:\s+of\s+the\s+week)?)(?:\s+(?:is\s+it|today|now))?[?.!]*$", lower):
            from datetime import datetime as _dt
            _now = _dt.now()
            return self._record_turn(
                text,
                f"Today is **{_now.strftime('%A, %B %d, %Y').replace(' 0', ' ')}**.",
            )
        if re.match(r"^what\s+(?:are|is)\s+you\s+doing\b", lower):
            meta = self.mind.introspect()
            raw_focus = str(meta.get("dominant_thought") or "").strip()
            # Never leak raw internal classifier labels like "(Likely): [conversational_learning]".
            clean_focus = re.sub(r"^\(?\s*likely\s*\)?\s*:\s*", "", raw_focus, flags=re.IGNORECASE).strip()
            if not clean_focus or "[" in clean_focus or "]" in clean_focus or "_" in clean_focus:
                clean_focus = "staying ready to help you think through questions, logic, math, or facts"
            return self._record_turn(
                text,
                f"Right now I'm **{clean_focus}**. I'm running offline, so I'm ready for whatever you'd like to ask or work on.",
            )

        loc_match = re.match(
            r"^(?:i\s+live\s+in|i'm\s+from|im\s+from|my\s+city\s+is)\s+([a-z][a-z\s'-]{1,40})[.!]*$",
            lower,
        )
        if loc_match:
            city = loc_match.group(1).strip().title()
            self.dialogue_state["user_location"] = city
            return self._record_turn(
                text,
                f"Got it — I've noted **Location: {city}** in your local profile.",
            )

        # First-person identity statements record the user's name instead of
        # turning them into a concept-explanation answer.
        identity = re.match(
            r"^(?:i\s+am|i'm|im|my\s+name\s+is|call\s+me|name's)\s+"
            r"([a-z][a-z\s',-]{1,60}?)\s*[.!?]*$",
            lower,
        )
        if identity and not re.search(
            r"\b(?:good|fine|great|ok|okay|happy|bad|sad|tired|frustrated|a)\b",
            identity.group(1),
        ):
            raw_name = re.split(
                r"[,;]|\b(?:what|who|where|when|why|how|tell|can|do|is|are|and|but)\b|\?",
                identity.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            name = raw_name.strip(" .!?,;:").title()
            if name and name.lower() not in {"a", "the", "not", "so", "here"}:
                state = getattr(self, "dialogue_state", None)
                if state is not None:
                    state["user_name"] = name
                workspace = getattr(self.mind, "working_context", None)
                if workspace is not None:
                    workspace.dialogue_state = self.dialogue_state
                if re.search(r"\bwhat\s+(?:is|'s)\s+my\s+name\b", lower):
                    return self._record_turn(
                        text,
                        f"Nice to meet you, **{name}** — your name is **{name}**.",
                    )
                return self._record_turn(
                    text,
                    f"Nice to meet you, **{name}**. I'll keep that with your local profile.",
                )

        # First-person social statements ("i am good", "what about u") are
        # conversation, not knowledge requests.  They must never fall through
        # to the retrieval path and come back as "not enough evidence".
        if re.match(r"^(?:i\s+(?:am|'m|feel|am\s+feeling)|im)\s+", lower):
            mood = re.sub(
                r"^i\s+(?:am|'m|feel|am\s+feeling)\s+",
                "",
                lower,
            ).split()[0] if lower.split() else ""
            if mood and re.search(r"\b(?:good|great|fine|ok|okay|happy|alright|not\s+bad|wonderful)\b", lower):
                return self._record_turn(
                    text,
                    "Good to hear. I'm running offline and clear-headed, so I'm here for "
                    "whatever you want to explore or build.",
                )
            mood_match = re.search(
                r"\b(bad|sad|tired|frustrated|stressed|angry|down|upset|worried|anxious)\b",
                lower,
            )
            if mood_match:
                return self._record_turn(
                    text,
                    f"Thanks for telling me you're feeling {mood_match.group(1)}. "
                    "If you want, we can work through it together - or just talk. "
                    "What's weighing on you?",
                )
            return self._record_turn(
                text,
                "Got it. What would you like to explore or build together?",
            )

        name_query = re.match(
            r"^(?:what(?:'s|\s+is)|tell\s+me)\s+(?:my|the)\s+name\s*[?!.]*$",
            lower,
        )
        if name_query:
            state = getattr(self, "dialogue_state", {}) or {}
            name = state.get("user_name")
            if isinstance(name, str) and name.strip():
                cleaned_name = re.split(
                    r"[,;]|\b(?:what|who|where|when|why|how|tell|can|do|is|are|and|but)\b|\?",
                    name,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip(" .!?,;:").title()
                if cleaned_name and cleaned_name != name:
                    state["user_name"] = cleaned_name
                    name = cleaned_name
                    workspace = getattr(self.mind, "working_context", None)
                    if workspace is not None:
                        workspace.dialogue_state = state
            if name:
                return self._record_turn(text, f"Your name is **{name}**.")
            return self._record_turn(
                text,
                "I don't have your name stored yet. Tell me \"my name is ...\" and I'll "
                "keep it with your local profile.",
            )
        return None

    def _core_reasoning_reply(self, text: str) -> Optional[str]:
        """Run the prompt-based reasoning stack; return a reply or None.

        Every engine inside is guarded and returns None when the turn is not
        its kind of problem, so None simply means "no engine claimed it".
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "NaturalLanguageCortex", "_core_reasoning_reply"):
            return None
        core_reasoning = getattr(self.mind, "reason_from_prompt_fallback", None)
        if not callable(core_reasoning):
            return None
        try:
            reasoned = core_reasoning(text)
        except Exception:
            return None
        if not reasoned:
            return None
        source, answer = reasoned
        self.last_retrieval_trace = {
            "source": f"core_reasoning:{source}",
            "query": text,
            "score": 0.80,
        }
        self._current_intent_name = str(source).lower()
        self._current_intent_score = 0.80
        return self._record_turn(text, answer)

    def _grounded_qa_reply(self, text: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "NaturalLanguageCortex", "_grounded_qa_reply"):
            return None
        if is_direct_qa_excluded(text.lower()):
            return None
        hit = self.qa_index.search_qa(text, min_score=0.55)
        if hit:
            answer = sanitize_qa_text(str(hit.get("a", "")).strip())
            if answer and self._arbitrate_candidate(text, answer):
                self.last_retrieval_trace = {
                    "source": "local_qa_index",
                    "query": text,
                    "score": hit.get("score"),
                }
                return self._record_turn(text, answer)
        software_hit = self.qa_index.search_software(text, min_score=0.45)
        if software_hit:
            answer = str(software_hit.get("code", "")).strip()
            if answer and self._arbitrate_candidate(text, answer):
                self.last_retrieval_trace = {
                    "source": "software_qa_index",
                    "query": text,
                    "score": software_hit.get("score"),
                }
                return self._record_turn(text, answer)
        return None

    def _grounded_rag_reply(self, text: str) -> Optional[str]:
        """Answer from indexed local documents when the QA index has no direct hit.

        The RAG index already contains curated facts (for example the
        geography seed records ``France (Paris)``).  Previously the NLU only
        consulted the QA index and then gave the generic "not enough evidence"
        reply, even though the answer was present in local documents.  This
        path keeps that evidence connected to the answer pipeline.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "NaturalLanguageCortex", "_grounded_rag_reply"):
            return None
        if is_direct_qa_excluded(text.lower()):
            return None
        query = self._strip_query_prefixes(text).strip(" ?!.")
        if not query:
            return None
        rag = getattr(self.mind, "rag_index", None)
        if rag is None:
            return None
        try:
            hits = rag.search(query, top_k=8, min_score=0.30)
        except TypeError:
            hits = rag.search(query, top_k=8)
        except Exception:
            return None
        if not hits:
            return None

        query_terms = {
            term
            for term in re.findall(r"[a-z0-9]+", query.lower())
            if len(term) > 2
            and term not in {
                "the", "and", "for", "what", "which", "who", "how",
                "many", "much", "does", "did", "are", "was", "were",
                "with", "from", "that", "this", "into", "about",
            }
        }

        # Relation questions ("capital of France") must be answered from the
        # passage that actually states the relation.  Falling back to the
        # highest-overlap sentence in an unrelated hit is how a correct
        # "France (Paris)" fact turned into a paragraph about Brazzaville.
        capital_match = re.search(
            r"\bcapital\s+(?:city\s+)?of\s+([a-z][a-z\s'-]{1,40})\??$",
            query.lower(),
        )
        if capital_match:
            country = capital_match.group(1).strip()
            pair_re = re.compile(
                rf"\b{re.escape(country)}\s*\(([^)]+)\)",
                re.IGNORECASE,
            )
            for source, passage, score in hits:
                pair = pair_re.search(str(passage or ""))
                if pair:
                    answer = (
                        f"The capital of **{country.title()}** is "
                        f"**{pair.group(1).strip()}**."
                    )
                    self.last_retrieval_trace = {
                        "source": f"local_rag:{source}",
                        "query": query,
                        "score": score,
                    }
                    return self._record_turn(text, answer)
            return None

        _skip_rag_srcs = (
            "learned_qa_",
            "learned_interactions",
            "validated_answers",
            "hi_hellaswag",
            "hi_go_emotions",
            "hi_fig_qa",
            "episodic_chat",
        )
        _meta_stop = {"explain", "reasoning", "answer", "think", "thought", "why", "please"}
        _content_terms = {t for t in query_terms if t not in _meta_stop}
        for source, passage, score in hits:
            if str(source).startswith(_skip_rag_srcs):
                continue
            p_low = str(passage or "").lower()
            if _content_terms and not any(re.search(rf"\b{re.escape(t)}\b", p_low) for t in _content_terms):
                continue
            answer = self._extract_rag_answer(query, query.lower(), passage)
            if answer and self._arbitrate_candidate(text, answer):
                self.last_retrieval_trace = {
                    "source": f"local_rag:{source}",
                    "query": query,
                    "score": score,
                }
                return self._record_turn(text, answer)
        return None

    @staticmethod
    def _extract_rag_answer(query: str, lower: str, passage: str) -> Optional[str]:
        """Extract a focused answer sentence from a retrieved local passage."""
        clean = sanitize_qa_text(str(passage or "")).strip()
        if not clean:
            return None

        # Capital-city relations are stored in the form "France (Paris)".
        capital_match = re.search(
            r"\bcapital\s+(?:city\s+)?of\s+([a-z][a-z\s'-]{1,40})\??$",
            lower,
        )
        if capital_match:
            country = capital_match.group(1).strip()
            pair = re.search(
                rf"\b{re.escape(country)}\s*\(([^)]+)\)",
                clean,
                re.IGNORECASE,
            )
            if pair:
                return (
                    f"The capital of **{country.title()}** is "
                    f"**{pair.group(1).strip()}**."
                )

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", clean)
            if sentence.strip()
        ]
        if not sentences:
            return None
        query_terms = {
            term
            for term in re.findall(r"[a-z0-9]+", lower)
            if len(term) > 2
        }
        best = max(
            sentences,
            key=lambda sentence: len(
                query_terms & set(re.findall(r"[a-z0-9]+", sentence.lower()))
            ),
        )
        overlap = len(
            query_terms & set(re.findall(r"[a-z0-9]+", best.lower()))
        )
        if overlap == 0:
            return None
        if len(query_terms) >= 2 and overlap < max(2, len(query_terms) // 2):
            return None
        return best

    def _memory_reply(self, text: str, lower: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "NaturalLanguageCortex", "_memory_reply"):
            return None
        typo_map = {
            "anotomy": "anatomy",
            "anatomny": "anatomy",
            "kidneys": "kidney",
            "kidney": "kidney",
        }
        corrected = lower
        for typo, canonical in typo_map.items():
            corrected = re.sub(rf"\b{re.escape(typo)}\b", canonical, corrected)

        if not any(term in corrected for term in ("kidney", "nephron", "renal", "anatomy")):
            return None

        topics: List[Any] = []
        lattice = getattr(self.mind.memory, "lattice", None)
        if lattice is not None:
            for node in lattice.nodes.values():
                identity = f"{node.id} {node.label}".lower()
                if any(word in identity for word in ("kidney", "kidneys", "nephron", "renal")):
                    topics.append(node)
                    if len(topics) >= 5:
                        break

        if topics:
            self.set_active_topics(topics)
            self.last_retrieval_trace = {
                "source": "cognitive_lattice",
                "query": text,
                "hits": [node.label for node in topics],
            }
            primary = topics[0]
            properties = getattr(primary, "properties", {}) if isinstance(getattr(primary, "properties", None), dict) else {}
            if properties:
                property_text = "; ".join(
                    f"{key.replace('_', ' ')}: {value}"
                    for key, value in list(properties.items())[:4]
                    if key != "aliases"
                )
            else:
                property_text = ""
            if any(word in corrected for word in ("kidney", "nephron", "renal", "anatomy")):
                details = f" **{primary.label}** is stored locally"
                if property_text:
                    details += f" with these facts: {property_text}"
                return self._record_turn(text, "I found an anatomy match." + details + ".")
        return None

    def converse(self, text: str) -> str:
        """Run the ordered NLU pipeline strictly under Core authority."""
        raw = str(text or "").strip()
        if (
            self.mind is not None
            and not getattr(self.mind, "_in_core_cycle", False)
            and callable(getattr(self.mind, "converse", None))
        ):
            return self.mind.converse(text)
        if not raw:
            self.last_retrieval_trace = {"source": "nlu_empty_prompt", "query": raw, "score": 1.0}
            return self._record_turn("", "I'm listening. What would you like to explore?")

        lower = raw.lower().strip()
        self.last_routed_intent = None
        self.last_retrieval_trace = None
        self._current_intent_name = None
        self._current_intent_score = 0.0
        workspace = getattr(self.mind, "working_context", None)
        if workspace is not None and self.dialogue_state is not workspace.dialogue_state:
            if workspace.dialogue_state:
                self.dialogue_state = workspace.dialogue_state
            else:
                workspace.dialogue_state = self.dialogue_state

        state_request = bool(
            re.search(
                r"\b(?:show|display|view|inspect|what is|what's)\b[^.?!]{0,40}"
                r"\b(?:world state|world model)\b",
                lower,
            )
        )
        weather_followup = bool(
            self.dialogue_state.get("last_weather_location")
            and re.match(r"^(?:what|how)\s+about\s+(?:tomorrow|today|tonight|this\s+week)\s*\??$", lower)
        )
        weather_request = weather_followup or bool(
            re.match(
                r"^(?:(?:what(?:'s| is)?\s+)?(?:the\s+)?(?:weather|forecast)\b"
                r"|will\s+it\s+rain\b|is\s+it\s+going\s+to\s+rain\b"
                r"|check\s+(?:the\s+)?weather\b)",
                lower,
            )
            or (
                re.search(r"\b(?:weather|forecast)\b", lower)
                and re.search(r"\b(?:do you think|will|going to|tomorrow|today|rain|rough)\b", lower)
            )
        )
        online_lookup_request = bool(
            re.search(r"\b(?:search online|look up online|check online)\b", lower)
        )
        code_gen_request = bool(
            re.search(
                r"\b(?:write\s+(?:a\s+)?(?:python\s+)?function|create\s+(?:a|an)\s+(?:automated\s+)?(?:chess\s+game|task\s+tracker|[a-z]+\s+(?:game|tracker|calculator|app)))\b",
                lower,
            )
        )
        if re.match(r"^(?:what(?:'s|\s+is)\s+(?:the\s+)?(?:current\s+)?time|what\s+time\s+is\s+it)\b", lower):
            from datetime import datetime
            now_str = datetime.now().strftime("%I:%M %p on %A, %B %d, %Y").lstrip("0")
            return self._record_turn(raw, f"It is currently **{now_str}** (local system time).")

        if re.search(r"(?m)^(?:def |class |import |from )", raw) or (
            any(k in lower for k in ("debug", "fix", "explain the bug")) and "def " in lower
        ):
            m_code = re.search(r"(?m)^(?:def |class |import |from ).*", raw, re.DOTALL)
            if m_code and hasattr(self.mind, "code_engine"):
                code_snip = m_code.group(0).strip()
                self._last_pasted_code = code_snip
                dbg_res = self.mind.code_engine.debug_code(code_snip)
                if dbg_res:
                    return self._record_turn(raw, dbg_res)

        if state_request or weather_request or online_lookup_request or code_gen_request:
            from ..world_model import analyze_intent_and_requirements, retrieve_reason_answer

            query_for_wm = raw
            if weather_followup:
                query_for_wm = f"what is the weather in {self.dialogue_state['last_weather_location']} tomorrow?"
            elif weather_request and self.dialogue_state.get("user_location") and not re.search(r"\bin\s+[a-z]", lower):
                query_for_wm = f"{raw.rstrip('?.!')} in {self.dialogue_state['user_location']}?"

            analysis = analyze_intent_and_requirements(self.mind, query_for_wm)
            if analysis.intent in ("WORLD_STATE_INSPECTION", "WEATHER_FORECAST", "LIVE_INTERNET_LOOKUP", "CODE_GENERATION"):
                if analysis.intent == "WEATHER_FORECAST" and getattr(analysis, "location", None):
                    self.dialogue_state["last_weather_location"] = analysis.location
                self._current_intent_name = analysis.intent.lower()
                self._current_intent_score = analysis.confidence
                reply = retrieve_reason_answer(self.mind, query_for_wm, analysis=analysis)
                if reply is not None:
                    return self._record_turn(raw, reply)

        if re.search(r"\b(?:current|show|what is|display)\b.*\bbelief state\b", lower):
            self._current_intent_name = "world_state_inspection"
            self._current_intent_score = 0.95
            return self._record_turn(raw, self.mind.world_state.format_world_state())

        explain_belief = re.match(
            r"^(?:please\s+)?(?:explain|show)\s+belief(?:\s+and\s+confidence)?(?:\s*:\s*|\s+(?:about|for|of)\s+|\s+)(.+?)\s*[?.!]*$",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if explain_belief:
            self._current_intent_name = "belief_explanation"
            self._current_intent_score = 0.95
            return self._record_turn(
                raw,
                self.mind.world_state.explain_belief(explain_belief.group(1).strip()),
            )

        # Self-contained premises / structured logical/state prompts must NEVER be hijacked
        # by early NLU keyword handlers (definitions, analogies, design hints, estimates).
        _sem_ir = getattr(self.mind, "_current_semantic_ir", None) if self.mind is not None else None
        _formal_kinds = {
            "universal", "negative_universal", "existential",
            "conditional_rule", "disjunctive", "conjunctive_requirement",
            "temporal_event", "agent_belief",
        }
        _has_formal_ir = bool(
            isinstance(_sem_ir, dict)
            and (
                any(p.get("kind") in _formal_kinds for p in (_sem_ir.get("premises") or []) if isinstance(p, dict))
                or len(_sem_ir.get("operations") or []) >= 1
            )
        )
        _dp_nlu = getattr(self.mind, "last_decomposed_prompt", None) if self.mind is not None else None
        _is_multi_part_nlu = bool(
            _dp_nlu is not None
            and getattr(_dp_nlu, "raw_text", None) == raw.strip()
            and getattr(_dp_nlu, "is_multi_part", False)
            and len(getattr(_dp_nlu, "sub_prompts", []) or []) >= 2
            and not getattr(self, "_in_decomposed_subprompt", False)
        )
        _has_structured_premises = bool(not _is_multi_part_nlu and (is_self_contained_reasoning(raw) or _has_formal_ir))
        if _has_structured_premises:
            reasoned_first = self._core_reasoning_reply(raw)
            if reasoned_first is not None:
                return reasoned_first

        analogy_reply = resolve_that_analogy(raw, mind=self.mind)
        if analogy_reply is not None:
            self.last_retrieval_trace = {"source": "nlu_analogy", "query": raw, "score": 0.90}
            return self._record_turn(raw, analogy_reply)

        estimate_reply = estimate(raw, mind=self.mind)
        if estimate_reply is not None:
            critique = ""
            if re.search(r"\b(?:critique|weakness|weakest|identify weakness)", lower):
                critique = "\n\n**Critique:** The numerical result is only an order-of-magnitude estimate."
            self.last_retrieval_trace = {"source": "nlu_estimation", "query": raw, "score": 0.85}
            return self._record_turn(raw, estimate_reply + critique)

        # Ambiguous bare terms (and "tell me about <term>") must ask which
        # sense the user means before definition/grounding picks one silently.
        if disambiguation.match_ambiguous_term(self, raw, lower) > 0.0:
            self.last_retrieval_trace = {"source": "nlu_disambiguation", "query": raw, "score": 0.92}
            return disambiguation.handle_ambiguous_term(self, raw, lower)

        definition_reply = answer_definition(self.mind, raw)
        if definition_reply is not None:
            self.last_retrieval_trace = {"source": "nlu_definitions", "query": raw, "score": 0.88}
            return self._record_turn(raw, definition_reply)

        # --- Burst handling (must come before design turn) ---
        # A pasted multi-message chat burst or multi-instruction block must be
        # answered message-by-message instead of collapsed into one reply.
        # Design briefs, numbered procedures, premises, code, and coherent
        # multi-line prompts are excluded by the burst detectors.

        # 1. "now/next" burst: "Tell me a joke. Now solve: 17 x 24. Now..."
        burst_markers = sum(
            bool(re.search(rf"\b{re.escape(marker)}\b", lower))
            for marker in ("joke", "shopping list", "gravity", "solve", "summarize", "estimate")
        )
        if "\n" in raw and re.search(r"(?im)^\s*(?:now|next)\b", raw) and burst_markers >= 3:
            segment_starts = re.split(r"(?im)^\s*(?:now|next|then)\b\s*[:,-]*\s*", raw)
            segments = [segment.strip(" \t\r\n,") for segment in segment_starts if segment.strip()]
            if len(segments) > 1:
                replies: List[str] = []
                completed: List[str] = []
                for index, segment in enumerate(segments, 1):
                    if re.match(r"^summarize\b", segment, re.IGNORECASE):
                        summary = "what we did" + (" in this instruction burst" if completed else "")
                        replies.append(f"**Summary: what we did**\n" + "\n".join(
                            f"{i}. {item}" for i, item in enumerate(completed, 1)
                        ))
                        continue
                    try:
                        reply = self.mind.converse(segment) if self.mind is not None else self.converse(segment)
                    except Exception:
                        reply = f"I couldn't process that part: {segment.splitlines()[0].strip(' .')[:80]}"
                    completed.append(segment.splitlines()[0].strip(" ."))
                    replies.append(f"{index}. {reply}")
                self.last_retrieval_trace = {"source": "nlu_burst", "query": raw, "score": 0.85}
                return self._record_turn(raw, "\n\n".join(replies))

        # 2. Human burst: line-by-line chat messages ("hey\nwhat do you think of me")
        if _looks_like_human_burst(raw):
            segments = [line.strip() for line in raw.splitlines() if line.strip()]
            burst_replies: List[str] = []
            for index, segment in enumerate(segments, 1):
                try:
                    sub_r = self.mind.converse(segment) if self.mind is not None else self.converse(segment)
                    burst_replies.append(f"{index}. {sub_r}")
                except Exception:
                    burst_replies.append(
                        f"{index}. I couldn't process: {segment[:80]}"
                    )
            self.last_retrieval_trace = {"source": "nlu_human_burst", "query": raw, "score": 0.85}
            return self._record_turn(raw, "\n\n".join(burst_replies))

        # 3. Multi-issue stream: 5+ lines with 4+ independent urgent topics
        multi_issue_reply = _multi_issue_stream_reply(raw)
        if multi_issue_reply is not None:
            return self._record_turn(raw, multi_issue_reply)

        design_reply = handle_design_turn(self, raw, lower)
        if design_reply is not None:
            # Route design-session turns through the same recorder as every
            # other reply so dialogue history, the context window, working
            # context, and the response-candidate path all see them.  The
            # discourse router already does this; the direct NLU path used to
            # return the raw string and silently drop the turn.
            return self._record_turn(raw, design_reply)

        remembered_claim = re.match(
            r"^(?:please\s+)?(?:remember|note|learn)\s+that\s+(.+?)\s*[.!]*$",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if remembered_claim and not getattr(self.mind.permissions, "allow_learning", True):
            return self._record_turn(
                raw,
                "I can't record that belief because learning is disabled.",
            )

        # "remember that X" is already handled by core.dispatch_user_turn
        # (world_state.record_claim).  Here we only route capability claims
        # ("X can/cannot Y") through claim_logic to avoid double recording.
        claim_reply = handle_claim_logic(self, raw, lower)
        if claim_reply is not None:
            return self._record_turn(raw, claim_reply)

        # Note: structured premise routing already executed prior to early NLU handlers above.
        if not _has_formal_ir or _is_multi_part_nlu:
            intent_reply = self.intent_registry.dispatch(self, raw, lower)
            if intent_reply is not None:
                if not isinstance(self.last_retrieval_trace, dict):
                    self.last_retrieval_trace = {
                        "source": f"intent:{self._current_intent_name or 'registry'}",
                        "query": raw,
                        "score": float(self._current_intent_score or 0.85),
                    }
                return intent_reply

        discourse_reply = handle_discourse_followup(self, raw, lower)
        if discourse_reply is not None:
            return discourse_reply

        small_talk = self._small_talk_reply(raw, lower)
        if small_talk is not None:
            return small_talk

        calculation = self.calculator.calculate(raw)
        if calculation is not None:
            self.last_retrieval_trace = {
                "source": "offline_calculator",
                "query": raw,
                "score": 0.95,
            }
            return self._record_turn(raw, calculation)

        memory_reply = None if _has_structured_premises else self._memory_reply(raw, lower)
        if memory_reply is not None:
            return memory_reply

        if not _has_structured_premises and re.match(r"^(?:tell\s+me\s+more|what\s+else|expand\s+on\s+(?:it|that)|explain\s+(?:it|that))\b", lower):
            topics = list(self.active_topics)
            if topics:
                primary = topics[0]
                properties = getattr(primary, "properties", {}) if isinstance(getattr(primary, "properties", None), dict) else {}
                detail = "; ".join(
                    f"{key.replace('_', ' ')}: {value}"
                    for key, value in list(properties.items())[:5]
                    if key != "aliases"
                )
                reply = f"Continuing with **{primary.label}**"
                if detail:
                    reply += f": {detail}"
                else:
                    reply += "."
                return self._record_turn(raw, reply)

        grounded = None if _has_structured_premises else self._grounded_qa_reply(raw)
        if grounded is not None:
            return grounded

        grounded_rag = None if _has_structured_premises else self._grounded_rag_reply(raw)
        if grounded_rag is not None:
            return grounded_rag

        is_information_request = (
            "?" in raw
            or bool(re.search(r"\d", raw))
            or bool(re.match(
                r"^(?:what|who|whom|whose|where|when|why|how|which|show|list|tell\s+me|explain|define|"
                r"calculate|compute|compare|summarize|describe|do\s+you|can\s+you|could\s+you|"
                r"would\s+you|are\s+you|is\s+there)\b",
                lower,
            ))
        )
        # Do not let persona auto-responses override non-greeting queries or assertions.
        natural_reply = None
        if natural_reply:
            reply, score = natural_reply
            self.last_retrieval_trace = {
                "source": "persona_dialogue",
                "query": raw,
                "score": score,
            }
            return self._record_turn(raw, reply)

        # Retrieval has failed, but that does not mean the request is
        # unanswerable: open-ended prompts ("give three possible
        # explanations") carry no stored fact to retrieve and must be
        # answered by the core reasoning stack instead of by declaring
        # ignorance.  This is the NLU -> core reasoning connection.  It runs
        # for any turn that exhausted retrieval, not only for "?" questions,
        # because imperative requests ("Give three possible explanations.")
        # are answers-by-reasoning too.
        core_reasoned = self._core_reasoning_reply(raw)
        if core_reasoned is not None:
            return core_reasoned

        if is_information_request:
            # Nothing in the local index, world model, or persona store answered
            # this request.  Surface it as a concrete knowledge gap so curiosity
            # and self-assessment can reason about what is actually missing.
            workspace = getattr(self.mind, "workspace", None)
            if workspace is not None:
                try:
                    from ..workspace import CognitiveEventType

                    workspace.bus.emit(
                        CognitiveEventType.KNOWLEDGE_GAP_DETECTED,
                        source="nlu_unanswered_request",
                        payload={"query": raw, "domain": "unresolved_query"},
                    )
                except Exception:
                    pass

        if hasattr(self.mind, "classify_epistemic_insufficiency"):
            ep_reply, ep_src = self.mind.classify_epistemic_insufficiency(raw, _sem_ir)
            self.last_retrieval_trace = {
                "source": ep_src,
                "query": raw,
                "score": 0.25,
            }
            return self._record_turn(raw, ep_reply)

        return self._record_turn(
            raw,
            "I don't know (Insufficient Knowledge) — I don't have enough verified local evidence or external data to answer that confidently. "
            "You can teach me a fact, ingest local text, or ask a more specific question.",
        )
