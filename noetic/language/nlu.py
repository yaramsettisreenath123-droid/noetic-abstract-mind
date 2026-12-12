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
    is_metadata_node,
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
    if re.search(r"(?im)^\s*(?:requirements?|constraints?|now|next|then)\s*:", raw):
        return False
    if lower.startswith((
        "who would win", "im bad at math", "i'm bad at math",
        "im frustrated", "i'm frustrated", "i feel", "to test ", "design ",
        "build a ", "create a ", "write a ", "parse code",
    )):
        return False
    if re.search(
        r"\b(?:lives? in|moved to|gave\b.+\bto|is a type of|is a kind of|"
        r"are a type of|are a kind of)\b",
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
        and re.search(
            r"(?m)^(?:i\s+(?:need|want|have|am)|my\s+|"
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
        self.calculator = OfflineCalculator()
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

    def _small_talk_reply(self, text: str, lower: str) -> Optional[str]:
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
        if re.match(r"^(?:how\s+are\s+you|how\s+r\s+u|hru)\b", lower):
            meta = self.mind.introspect()
            return self._record_turn(
                text,
                self.nlg.small_talk("how_are_you", meta.get("dominant_thought"), meta.get("cognitive_load", 0.0)),
            )
        if re.match(r"^(?:thanks?|thank\s+you)\b", lower):
            return self._record_turn(text, self.nlg.small_talk("thanks", None, 0.0))
        if re.match(r"^(?:what\s+(?:can|do)\s+you\s+(?:do|help\s+with)|your\s+capabilities)\b", lower):
            return self._record_turn(text, self.nlg.small_talk("capabilities", None, 0.0))
        return None

    def _grounded_qa_reply(self, text: str) -> Optional[str]:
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

    def _memory_reply(self, text: str, lower: str) -> Optional[str]:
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
        """Run the new ordered NLU pipeline."""
        raw = str(text or "").strip()
        if not raw:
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
        weather_request = bool(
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
        if state_request or weather_request or online_lookup_request:
            from ..world_model import analyze_intent_and_requirements, retrieve_reason_answer

            analysis = analyze_intent_and_requirements(self.mind, raw)
            if analysis.intent in ("WORLD_STATE_INSPECTION", "WEATHER_FORECAST", "LIVE_INTERNET_LOOKUP"):
                self._current_intent_name = analysis.intent.lower()
                self._current_intent_score = analysis.confidence
                reply = retrieve_reason_answer(self.mind, raw, analysis=analysis)
                if reply is not None:
                    return self._record_turn(raw, reply)

        if re.search(r"\b(?:current|show|what is|display)\b.*\bbelief state\b", lower):
            self._current_intent_name = "world_state_inspection"
            self._current_intent_score = 0.95
            return self._record_turn(raw, self.mind.world_state.format_world_state())

        explain_belief = re.match(
            r"^(?:please\s+)?(?:explain|show)\s+belief(?:\s*:\s*|\s+about\s+|\s+)(.+?)\s*[?.!]*$",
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
                    reply = self.converse(segment)
                    completed.append(segment.splitlines()[0].strip(" ."))
                    replies.append(f"{index}. {reply}")
                return self._record_turn(raw, "\n\n".join(replies))

        analogy_reply = resolve_that_analogy(raw)
        if analogy_reply is not None:
            return self._record_turn(raw, analogy_reply)

        estimate_reply = estimate(raw)
        if estimate_reply is not None:
            critique = ""
            if re.search(r"\b(?:critique|weakness|weakest|identify weakness)", lower):
                critique = "\n\n**Critique:** The numerical result is only an order-of-magnitude estimate."
            return self._record_turn(raw, estimate_reply + critique)

        # Ambiguous bare terms (and "tell me about <term>") must ask which
        # sense the user means before definition/grounding picks one silently.
        if disambiguation.match_ambiguous_term(self, raw, lower) > 0.0:
            return disambiguation.handle_ambiguous_term(self, raw, lower)

        definition_reply = answer_definition(self.mind, raw)
        if definition_reply is not None:
            return self._record_turn(raw, definition_reply)

        design_reply = handle_design_turn(self, raw, lower)
        if design_reply is not None:
            # Route design-session turns through the same recorder as every
            # other reply so dialogue history, the context window, working
            # context, and the response-candidate path all see them.  The
            # discourse router already does this; the direct NLU path used to
            # return the raw string and silently drop the turn.
            return self._record_turn(raw, design_reply)

        # A pasted multi-message chat burst ("hey\nwhat do you think of me")
        # must be answered message-by-message instead of collapsed into one
        # reply.  Design briefs, numbered procedures, premises, code, and
        # coherent multi-line prompts are excluded above.
        if _looks_like_human_burst(raw):
            segments = [line.strip() for line in raw.splitlines() if line.strip()]
            burst_replies: List[str] = []
            for index, segment in enumerate(segments, 1):
                burst_replies.append(f"{index}. {self.converse(segment)}")
            return self._record_turn(raw, "\n\n".join(burst_replies))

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

        claim_reply = handle_claim_logic(self, raw, lower)
        remembered_record = None
        if remembered_claim:
            claim = remembered_claim.group(1).strip()
            record = self.mind.world_state.record_claim(
                claim,
                epistemic_type="FACT",
                source="user_statement",
                confidence=0.85,
            )
            self._current_intent_name = "world_state_belief_update"
            self._current_intent_score = 0.9
            remembered_record = record
            if claim_reply is not None:
                return self._record_turn(raw, claim_reply)
        if claim_reply is not None:
            return self._record_turn(raw, claim_reply)

        intent_reply = self.intent_registry.dispatch(self, raw, lower)
        if intent_reply is not None:
            return intent_reply

        discourse_reply = handle_discourse_followup(self, raw, lower)
        if discourse_reply is not None:
            return discourse_reply

        compound_cause = re.match(
            r"^(.{2,80}?)\s+causes\s+(.{2,80}?)[.!]\s*(?:why|how)\s+does\s+(.+?)\s+(?:happen|work)\?",
            raw,
            re.IGNORECASE,
        )
        if compound_cause:
            source = compound_cause.group(1).strip()
            effect = compound_cause.group(2).strip()
            try:
                source_id = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")
                effect_id = re.sub(r"[^a-z0-9]+", "_", effect.lower()).strip("_")
                self.mind.perceive_concept(source_id, source.title(), domain="general", focus=True)
                self.mind.perceive_concept(effect_id, effect.title(), domain="general", focus=True)
                self.mind.link(source_id, effect_id, "causes", weight=0.85)
            except Exception:
                pass
            return self._record_turn(
                raw,
                f"I absorbed that context: **{source.title()}** causes **{effect.title()}**. "
                "I also connected the statement to my local causal memory.",
            )

        small_talk = self._small_talk_reply(raw, lower)
        if small_talk is not None:
            return small_talk

        calculation = self.calculator.calculate(raw)
        if calculation is not None:
            return self._record_turn(raw, calculation)

        memory_reply = self._memory_reply(raw, lower)
        if memory_reply is not None:
            return memory_reply

        if re.match(r"^(?:tell\s+me\s+more|what\s+else|expand\s+on\s+(?:it|that)|explain\s+(?:it|that))\b", lower):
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

        grounded = self._grounded_qa_reply(raw)
        if grounded is not None:
            return grounded

        is_information_request = (
            "?" in raw
            or bool(re.match(
                r"^(?:what|who|whom|whose|where|when|why|how|which|show|list|tell\s+me|explain|define|"
                r"calculate|compute|compare|summarize|describe|do\s+you|can\s+you|could\s+you|"
                r"would\s+you|are\s+you|is\s+there)\b",
                lower,
            ))
        )
        natural_reply = (
            None if is_information_request
            else self.persona_memory.find_natural_reply(raw)
        )
        if natural_reply:
            reply, score = natural_reply
            self.last_retrieval_trace = {
                "source": "persona_dialogue",
                "query": raw,
                "score": score,
            }
            return self._record_turn(raw, reply)

        if remembered_record is not None:
            return self._record_turn(
                raw,
                f"**Belief recorded:** {remembered_record.claim}\n"
                f"Source: {remembered_record.source}; "
                f"confidence: {int(remembered_record.confidence * 100)}%.",
            )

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

        return self._record_turn(
            raw,
            "I don't have enough verified local evidence to answer that confidently. "
            "You can teach me a fact, ingest local text, or ask a more specific question.",
        )
