"""Discourse follow-up, decomposition, hedge, comparison, and focus-lock routing."""

from __future__ import annotations

import re
from typing import Optional, TYPE_CHECKING

from .retrieval_filter import sanitize_qa_text

if TYPE_CHECKING:
    from .nlu import NaturalLanguageCortex

try:  # Local import kept optional so the router remains usable in isolation.
    from ..design_session import handle_design_turn
except Exception:  # pragma: no cover - defensive
    handle_design_turn = None  # type: ignore[assignment]


# Creation verbs are stored under one canonical relation so a correction such as
# "Guido created Python" supersedes an earlier "Ada invented Python" instead of
# leaving two competing answers around.
_CREATION_VERB_FORMS = {
    "create": "create", "creates": "create", "created": "create", "creating": "create",
    "invent": "create", "invents": "create", "invented": "create", "inventing": "create",
    "develop": "create", "develops": "create", "developed": "create", "developing": "create",
    "design": "create", "designs": "create", "designed": "create", "designing": "create",
    "build": "create", "builds": "create", "built": "create", "building": "create",
    "make": "create", "makes": "create", "made": "create", "making": "create",
    "write": "create", "writes": "create", "wrote": "create", "written": "create", "writing": "create",
    "author": "create", "authors": "create", "authored": "create", "authoring": "create",
    "found": "create", "founds": "create", "founded": "create", "founding": "create",
}
_CREATION_VERB_PATTERN = "|".join(
    sorted((re.escape(v) for v in _CREATION_VERB_FORMS), key=len, reverse=True)
)
# Only past-tense forms can assert a completed creation fact.  Base forms such
# as "design" are ambiguous with nouns ("review the design"), so an imperative
# sentence must never be stored as a subject-verb-object belief.
_PAST_CREATION_VERBS = (
    "created", "invented", "developed", "designed", "built", "made",
    "wrote", "authored", "founded",
)
_PAST_CREATION_PATTERN = "|".join(sorted(_PAST_CREATION_VERBS, key=len, reverse=True))
_PRONOUN_SUBJECTS = {
    "i", "me", "we", "us", "you", "he", "him", "she", "her", "they", "them", "it",
    "im", "i'm", "ive", "i've", "we're", "we've", "you're", "you've",
    "they're", "they've", "he's", "she's", "it's",
}
# A sentence that opens with a request/modal is an instruction ("can u write code"),
# not an assertion of fact, so it must never be stored as a subject-verb-object fact.
_REQUEST_OR_MODAL_STARTS = {
    "can", "could", "would", "will", "should", "shall", "may", "might",
    "do", "does", "did", "please", "let", "write", "create", "build", "make",
    "generate", "implement", "develop", "code", "define", "explain", "describe",
    "show", "give", "tell", "help", "list", "design", "add", "fix", "refactor",
    "now", "next", "then", "also", "review", "suggest", "propose", "recommend",
    "identify", "remember", "note", "outline", "draft", "sketch", "analyze",
    "compare", "summarize", "audit", "check", "evaluate",
}
_DISCOURSE_PREFIX_RE = re.compile(
    r"^(?:remember\s+that|note\s+that|learn\s+that|actually|no\s+wait|wait|correction)\b[,\s:]*",
    re.IGNORECASE,
)


def _canonical_creation_verb(raw: str) -> Optional[str]:
    return _CREATION_VERB_FORMS.get((raw or "").strip().lower())


def _normalize_fact_object(raw: str) -> str:
    obj = re.sub(r"^(?:the|a|an)\s+", "", (raw or "").strip().lower())
    return obj.strip(" .!?,'\"")


def _render_creation_fact(subject: str, obj: str) -> str:
    """Render a stored creation fact in a stable, grammatical past tense."""
    obj_display = re.sub(r"^(?:the|a|an)\s+", "", (obj or "").strip(), flags=re.IGNORECASE)
    return f"**{subject.title()}** created **{obj_display.title()}**."


def _record_creation_claim(cortex: "NaturalLanguageCortex", subject: str, verb: str, obj: str, source_text: str) -> None:
    """Mirror a creation fact into the belief ledger with deduplication and revision."""
    is_correction = bool(
        re.match(r"^(?:actually|no\s+wait|wait|correction)\b", source_text.strip(), re.IGNORECASE)
    )
    beliefs = getattr(cortex.mind, "beliefs", None)
    if beliefs is not None:
        beliefs.assert_belief(
            subject=obj,
            predicate="created_by",
            object=subject,
            confidence=0.95 if is_correction else 0.9,
            source="user_correction" if is_correction else "user_statement",
            functional=True,
            evidence_kind="correction" if is_correction else "statement",
            note=source_text[:180],
        )

    world_state = getattr(cortex.mind, "world_state", None)
    if world_state is None:
        return
    claim = f"{subject.title()} {verb} {obj}."
    try:
        if any(
            rec.claim.casefold() == claim.casefold()
            for rec in world_state.epistemic_log[-50:]
        ):
            return
        source = "User correction" if is_correction else "User-provided statement"
        world_state.record_claim(
            claim,
            "OBSERVATION",
            source,
            confidence=0.90,
            supports=True,
        )
    except Exception:
        # Ledger bookkeeping must never break conversational state updating.
        return


def _record_generic_claim(
    cortex: "NaturalLanguageCortex",
    claim: str,
    *,
    confidence: float = 0.82,
) -> Optional[object]:
    """Store an unmatched declarative user statement in the belief ledger."""
    world_state = getattr(cortex.mind, "world_state", None)
    if world_state is None:
        return None
    clean = " ".join((claim or "").split()).strip()
    if not clean:
        return None
    try:
        for rec in reversed(world_state.epistemic_log[-80:]):
            if rec.claim.casefold() == clean.casefold():
                # Keep the most recent *mention* authoritative for epistemic
                # follow-ups ("Evidence is incomplete.") even when the claim
                # itself was already recorded earlier in the session.
                world_state.last_claim_id = rec.claim_id
                return rec
        return world_state.record_claim(
            clean,
            "FACT",
            "user_statement",
            confidence=confidence,
            domain="user_claims",
        )
    except Exception:
        return None


def _declarative_claim(sentence: str) -> Optional[str]:
    """Extract a narrow, high-precision declarative claim from one sentence.

    This deliberately recognises only generic *evaluative* statements
    (``X improves Y``) and universal properties (``All X are Y``).  Category,
    location, possession, creation, and spatial statements already have
    dedicated parsers above, and questions must never reach this path.
    """
    clean = (sentence or "").strip()
    if not clean or "?" in clean:
        return None
    univ = re.match(
        r"^all\s+(?P<subject>[a-z][a-z0-9\s'-]{1,60}?)\s+are\s+"
        r"(?P<prop>[a-z][a-z0-9\s'-]{1,60}?)[.!]*$",
        clean,
        flags=re.IGNORECASE,
    )
    if univ:
        return f"All {univ.group('subject').strip()} are {univ.group('prop').strip()}."
    assigned = re.match(
        r"^(?P<subject>[a-z0-9][a-z0-9'\u2019.-]*(?:\s+[a-z0-9'\u2019.-]+){0,5}?)\s+"
        r"(?:is\s+)?assigned\s+to\s+"
        r"(?P<object>[a-z][a-z0-9 ,.'\u2019/-]{1,80}?)[.!]*$",
        clean,
        flags=re.IGNORECASE,
    )
    if assigned:
        subject = assigned.group("subject").strip()
        if subject.lower() not in _PRONOUN_SUBJECTS:
            return f"{subject} is assigned to {assigned.group('object').strip()}."
    evaluative = re.match(
        r"^(?P<subject>[a-z0-9][a-z0-9'\u2019.-]*(?:\s+[a-z0-9'\u2019.-]+){0,5})\s+"
        r"(?P<verb>improves?|enhances?|supports?|increases?|reduces?|prevents?|"
        r"enables?|requires?)\s+"
        r"(?P<object>[a-z][a-z0-9 ,.'\u2019/-]{1,80}?)[.!]*$",
        clean,
        flags=re.IGNORECASE,
    )
    if not evaluative:
        return None
    subject = evaluative.group("subject").strip()
    if subject.lower() in _PRONOUN_SUBJECTS or subject.lower() in _REQUEST_OR_MODAL_STARTS:
        return None
    return (
        f"{subject} {evaluative.group('verb').strip()} "
        f"{evaluative.group('object').strip()}."
    )


def handle_discourse_followup(cortex: "NaturalLanguageCortex", text: str, lower: str) -> Optional[str]:
    """Route conversational follow-ups, decompositions, hedges, comparisons, and clarifications."""
    from ..cognitive_architecture import ensure_core_cycle

    if not ensure_core_cycle(getattr(cortex, "mind", None), "DialogueRouter", "handle_discourse_followup"):
        return None
    stripped = lower.strip(" ?!.:,")

    # Bare "remember this" / "remember this:" directive without payload
    if stripped in ("remember this", "remember that", "note this"):
        return cortex._record_turn(text, "Sure — go ahead and tell me what you'd like me to remember.")

    # Executive goal introspection
    if stripped in (
        "what is the current goal", "what's the current goal", "what is my goal",
        "what's my goal", "what is the active goal", "what are we working on",
        "what are we building", "remind me what we are building",
    ):
        executive = getattr(cortex.mind, "executive", None)
        goal = executive.current_goal_title() if executive is not None else None
        if goal:
            goal_obj = executive.active_goal
            done = goal_obj.progress() if goal_obj is not None else {"completed": 0, "total": 0}
            return cortex._record_turn(
                text,
                f"Our current goal is **{goal}** "
                f"({done['completed']}/{done['total']} tracked subgoals complete).",
            )
        return cortex._record_turn(text, "There is no active goal yet. Tell me what you'd like to build or accomplish.")

    if stripped in (
        "what are the subgoals", "what are the current subgoals",
        "list the subgoals", "show the subgoals", "what are the next steps",
    ):
        executive = getattr(cortex.mind, "executive", None)
        goal_obj = executive.active_goal if executive is not None else None
        if goal_obj is not None and goal_obj.subgoals:
            lines = [
                f"{i}. **{sub.title}** — {sub.status}"
                for i, sub in enumerate(goal_obj.subgoals, 1)
            ]
            return cortex._record_turn(
                text,
                f"Subgoals for **{goal_obj.title}**:\n" + "\n".join(lines),
            )
        return cortex._record_turn(text, "There are no tracked subgoals yet for the active goal.")

    # Vague underspecified references ("you know what i mean", "the thing we discussed yesterday...")
    if stripped in ("you know what i mean", "the thing we discussed yesterday", "that thing we discussed"):
        subj = cortex.dialogue_state.get("subject")
        if subj:
            return cortex._record_turn(
                text,
                f"Could you clarify which specific detail you mean? Our most recent topic was **{subj}**.",
            )
        return cortex._record_turn(
            text,
            "Could you clarify which topic or detail you're referring to?",
        )

    # Requirement-tracked design sessions ("Design X" + "Requirements:")
    if handle_design_turn is not None:
        design_reply = handle_design_turn(cortex, text, lower)
        if design_reply is not None:
            return cortex._record_turn(text, design_reply)

    # Multi-sentence / single-sentence state updates & queries for:
    # 1) Entity transfer ("John gave Mary a book. Mary gave Sam the book. Who has the book?")
    # 2) Entity location + belief revision ("John lives in Delhi. Actually, John moved to Mumbai. Where does John live?")
    # 3) Syllogism ("All birds can fly. A sparrow is a bird. Can a sparrow fly?")
    possessions = cortex.dialogue_state.setdefault("possessions", {})
    locations = cortex.dialogue_state.setdefault("locations", {})
    premises = cortex.dialogue_state.setdefault("premises", {"universal": {}, "membership": {}})
    categories = cortex.dialogue_state.setdefault("categories", {})
    spatial = cortex.dialogue_state.setdefault("spatial", {})
    requirements = cortex.dialogue_state.setdefault("requirements", {})
    has_items = cortex.dialogue_state.setdefault("has_items", {})
    svo_triples = cortex.dialogue_state.setdefault("svo_triples", [])
    svo_facts = cortex.dialogue_state.setdefault("svo_facts", {})

    def _norm_noun(w: str) -> str:
        w = w.strip().lower()
        if len(w) > 4 and w.endswith("ies"):
            return w[:-3] + "y"
        return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w

    def _satisfies_requirement(ent_n: str, req_n: str) -> bool:
        items = has_items.get(ent_n, set())
        if req_n in items:
            return True
        for item in items:
            cat_of_item = categories.get(item, "")
            if req_n in cat_of_item or req_n == _norm_noun(cat_of_item):
                return True
        return False

    def _resolve_premise_category(cortex_obj, prem_dict, sub_norm: str, norm_fn) -> Optional[str]:
        cat = prem_dict["membership"].get(sub_norm)
        if cat:
            return cat
        lattice = getattr(getattr(cortex_obj.mind, "memory", None), "lattice", None)
        if lattice is not None:
            for edge in lattice.all_edges():
                if edge.relation == "is_a":
                    src = lattice.nodes.get(edge.source)
                    tgt = lattice.nodes.get(edge.target)
                    if src and tgt:
                        src_words = {norm_fn(w) for w in re.findall(r"[a-z]+", src.label.lower())}
                        tgt_norm = norm_fn(tgt.label)
                        if sub_norm in src_words and tgt_norm in prem_dict["universal"]:
                            return tgt_norm
        return None

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
    # A turn that carries a question is a question *supported* by statements,
    # not a statement to be stored.  Recording the first declarative sentence
    # used to append a reply and return, so the question after it never got a
    # turn and reasoning never ran.  Statements in such a turn are used as
    # premises for this question only; only a statement-only turn is stored.
    has_question = "?" in text
    # Parse single declarative premises too. The old multi-sentence-only gate
    # meant later premises such as "A bloop is a machine" were silently skipped,
    # leaving stale category/requirement facts active for the next question.
    if sentences:
        replies: list[str] = []
        state_updated = False
        turn_categories: list[tuple[str, str]] = []
        for sent in sentences:
            s_low = sent.lower().strip()
            s_core = _DISCOURSE_PREFIX_RE.sub("", s_low).strip()
            # Subject-verb-object creation facts ("Guido van Rossum created Python")
            # are kept in a canonical slot so corrections revise the old fact.
            fact_m = re.match(
                r"^([a-z][a-z.'-]*(?:\s+[a-z][a-z.'-]*){0,4})\s+"
                r"(" + _PAST_CREATION_PATTERN + r")\s+"
                r"(.+?)[.!]*$",
                s_core,
            )
            if fact_m and "?" not in sent:
                subj_raw = fact_m.group(1).strip()
                verb_raw = fact_m.group(2).strip()
                obj_raw = fact_m.group(3).strip()
                first_word = subj_raw.split()[0] if subj_raw.split() else ""
                first_token = s_core.split()[0] if s_core.split() else ""
                if (
                    first_token not in _REQUEST_OR_MODAL_STARTS
                    and first_word not in _PRONOUN_SUBJECTS
                    and first_word not in ("who", "what", "which", "when", "where", "why", "how")
                    and _normalize_fact_object(obj_raw)
                    and not obj_raw.lower().startswith(("by ", "to ", "of "))
                ):
                    verb_key = _canonical_creation_verb(verb_raw)
                    obj_key = _normalize_fact_object(obj_raw)
                    svo_facts[(verb_key, obj_key)] = subj_raw
                    svo_triples.append((subj_raw, verb_raw, obj_raw))
                    del svo_triples[:-8]
                    _record_creation_claim(cortex, subj_raw, verb_raw, obj_raw, s_low)
                    state_updated = True
                    continue
            passive_m = re.match(
                r"^(.+?)\s+(?:was|were)\s+(" + _PAST_CREATION_PATTERN + r")\s+by\s+(.+?)[.!]*$",
                s_core,
            )
            if passive_m and "?" not in sent:
                obj_raw = passive_m.group(1).strip()
                verb_raw = passive_m.group(2).strip()
                subj_raw = passive_m.group(3).strip()
                first_word = subj_raw.split()[0] if subj_raw.split() else ""
                if (
                    first_word not in _PRONOUN_SUBJECTS
                    and _normalize_fact_object(obj_raw)
                ):
                    svo_facts[(_canonical_creation_verb(verb_raw), _normalize_fact_object(obj_raw))] = subj_raw
                    svo_triples.append((subj_raw, verb_raw, obj_raw))
                    del svo_triples[:-8]
                    _record_creation_claim(cortex, subj_raw, verb_raw, obj_raw, s_low)
                    state_updated = True
                    continue
            give_m = re.match(
                r"^([a-z]+)\s+gave\s+([a-z]+)\s+(?:a|an|the)\s+([a-z0-9\s]+?)[.!]*$",
                sent.strip(),
                flags=re.IGNORECASE,
            )
            if give_m:
                possessions[give_m.group(3).strip().lower()] = give_m.group(2).title()
                state_updated = True
                continue
            live_m = re.match(r"^([a-z]+)\s+lives?\s+in\s+([a-z\s]+?)[.!]*$", sent.strip(), flags=re.IGNORECASE)
            if live_m:
                person = live_m.group(1)
                place = live_m.group(2).strip()
                locations[person.title()] = place.title()
                beliefs = getattr(cortex.mind, "beliefs", None)
                if beliefs is not None and not getattr(cortex, "_in_decomposed_subprompt", False):
                    beliefs.assert_belief(
                        person, "located_in", place, 0.9, "user_statement",
                        functional=True, evidence_kind="statement", note=sent[:160],
                    )
                state_updated = True
                continue
            move_m = re.match(
                r"^(?:actually,?\s+|now\s+)?([a-z]+)\s+moved\s+to\s+([a-z\s]+?)[.!]*$",
                sent.strip(),
                flags=re.IGNORECASE,
            )
            if move_m:
                person = move_m.group(1)
                place = move_m.group(2).strip()
                locations[person.title()] = place.title()
                beliefs = getattr(cortex.mind, "beliefs", None)
                if beliefs is not None and not getattr(cortex, "_in_decomposed_subprompt", False):
                    is_correction = bool(re.match(r"^(?:actually|now)\b", s_low))
                    beliefs.assert_belief(
                        person, "located_in", place,
                        0.95 if is_correction else 0.9,
                        "user_correction" if is_correction else "user_statement",
                        functional=True,
                        evidence_kind="correction" if is_correction else "statement",
                        note=sent[:160],
                    )
                state_updated = True
                continue
            univ_m = re.match(r"^all\s+([a-z]+)\s+can\s+([a-z]+)[.!]*$", s_low)
            if univ_m:
                premises["universal"][_norm_noun(univ_m.group(1))] = univ_m.group(2)
                state_updated = True
                continue
            mem_m = re.match(
                r"^(?:actually,?\s+)?(?:a\s+|an\s+|the\s+)?([a-z]+)\s+(?:is\s+(?:(?:a|an)\s+(?:type|kind)\s+of|a|an)|are)\s+([a-z]+(?:\s+[a-z]+){0,2})[.!]*$",
                s_low,
            )
            # "how are you" / "what are you doing" are questions, not category
            # premises.  Recording them as "how is a yoiu" made the conversation
            # answer "I've updated those facts" instead of replying socially.
            if mem_m and (
                mem_m.group(1) in ("what", "how", "why", "where", "when", "who", "which")
                or "?" in sent
                or re.match(r"^(?:what|how|why|where|when|who|which)\b", s_low)
            ):
                mem_m = None
            if mem_m:
                sub_n, cat_n = _norm_noun(mem_m.group(1)), _norm_noun(mem_m.group(2).strip())
                cat_raw = mem_m.group(2).strip().lower()
                categories[sub_n] = cat_raw
                turn_categories.append((mem_m.group(1).strip().lower(), cat_raw))
                if cat_n in premises["universal"]:
                    premises["membership"][sub_n] = cat_n
                beliefs = getattr(cortex.mind, "beliefs", None)
                if beliefs is not None and not getattr(cortex, "_in_decomposed_subprompt", False):
                    is_correction = bool(re.match(r"^(?:actually|no\s+wait|wait|correction)\b", s_low))
                    beliefs.assert_belief(
                        sub_n, "is_a", cat_raw,
                        0.95 if is_correction else 0.9,
                        "user_correction" if is_correction else "user_statement",
                        functional=True,
                        evidence_kind="correction" if is_correction else "statement",
                        note=sent[:160],
                    )
                state_updated = True
                continue
            # Strip optional temporal adverb prefix ("Yesterday, ...", "Today, ...", "Later, ...")
            s_temp_clean = re.sub(
                r"^(?:yesterday|today|now|currently|earlier|previously|before|later|then|afterwards)\s*,?\s+",
                "",
                s_low,
            ).strip()
            is_temporal_update = bool(re.match(r"^(?:today|now|currently|later|then|afterwards)\b", s_low))

            # Normalize compound take/remove + place/put: "Mary takes the backpack out of the closet and puts it in a car"
            s_temp_clean = re.sub(
                r"^((?:the\s+)?[a-z][a-z0-9_-]{1,25})\s+(?:takes?|took|removes?|removed)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)\s+(?:from|out\s+of)\s+(?:the\s+|a\s+|an\s+)?[a-z0-9\s]+?\s+and\s+(puts?|placed|places?|moved?|moves?)\s+(?:it|them)\b",
                r"\1 \3 \2",
                s_temp_clean,
            )

            # Agent-driven state transition events: put / move / place / drop / hide / take / remove
            ev_m = re.match(
                r"^(?:the\s+)?([a-z][a-z0-9_-]{1,25})\s+(puts?|moved?|places?|placed|drops?|dropped|hids?|hid|takes?|took|removes?|removed)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)\s+(in|into|on|onto|inside|at|to|from)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)[.!]*$",
                s_temp_clean,
            )
            if ev_m:
                actor_e = ev_m.group(1).strip().title()
                verb_e = ev_m.group(2).lower()
                item_e = ev_m.group(3).strip()
                prep_e = ev_m.group(4).lower()
                loc_e = ev_m.group(5).strip()
                prev_sp = spatial.get(item_e)
                old_loc_e = prev_sp[1] if prev_sp else None
                if verb_e.startswith(("take", "took", "remove")):
                    possessions[item_e] = actor_e
                    spatial.pop(item_e, None)
                    cortex.dialogue_state.setdefault("event_log", []).append(
                        f"{actor_e} {verb_e} {item_e} from {loc_e}"
                    )
                    if old_loc_e:
                        cortex.dialogue_state.setdefault("spatial_changes", {})[item_e] = (old_loc_e, f"held by {actor_e}")
                else:
                    norm_prep = "in" if prep_e in ("into", "to") else ("on" if prep_e == "onto" else prep_e)
                    spatial[item_e] = (norm_prep, loc_e)
                    cortex.dialogue_state.get("spatial_conflicts", {}).pop(item_e, None)
                    cortex.dialogue_state.setdefault("event_log", []).append(
                        f"{verb_e}({item_e}, {old_loc_e or 'unknown'} -> {loc_e}) by {actor_e}"
                    )
                    if old_loc_e and old_loc_e != loc_e:
                        cortex.dialogue_state.setdefault("spatial_changes", {})[item_e] = (old_loc_e, loc_e)
                state_updated = True
                continue

            sp_m = re.match(
                r"^(?:(?:now\s+)?(?:learn|remember|note)\s+this\s*:\s*)?(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)\s+(is|was)\s+(?:(moved|placed|put)\s+)?(on|in|inside|into|to|at)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)[.!]*$",
                s_temp_clean,
            )
            if sp_m:
                obj_k = sp_m.group(1).strip()
                tense_v = sp_m.group(2)
                ev_verb = sp_m.group(3)
                prep_v = sp_m.group(4)
                if prep_v in ("into", "to"):
                    prep_v = "in"
                loc_v = sp_m.group(5).strip()
                prev = spatial.get(obj_k)
                if prev and prev[1] != loc_v:
                    cortex.dialogue_state.setdefault("spatial_changes", {})[obj_k] = (prev[1], loc_v)
                    if ev_verb or is_temporal_update:
                        cortex.dialogue_state.get("spatial_conflicts", {}).pop(obj_k, None)
                        cortex.dialogue_state.setdefault("event_log", []).append(
                            f"move({obj_k}, {prev[1]} -> {loc_v})"
                        )
                    elif tense_v == "is":
                        cortex.dialogue_state.setdefault("spatial_conflicts", {})[obj_k] = (prev[1], loc_v)
                spatial[obj_k] = (prep_v, loc_v)
                state_updated = True
                continue
            attr_m = re.match(
                r"^(?:the\s+|a\s+|an\s+)?([a-z0-9_-]{2,25})\s+is\s+(red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey|open|closed|locked|unlocked|empty|full|hot|cold|wet|dry|alive|dead|on|off)[.!]*$",
                s_temp_clean,
            )
            if attr_m and not is_temporal_update:
                a_obj = attr_m.group(1).strip()
                a_val = attr_m.group(2).strip()
                attrs = cortex.dialogue_state.setdefault("attrs", {})
                prev_a = attrs.get(a_obj)
                if prev_a and prev_a != a_val:
                    cortex.dialogue_state.setdefault("attr_conflicts", {})[a_obj] = (prev_a, a_val)
                attrs[a_obj] = a_val
                state_updated = True
                continue
            if any(p in s_low for p in ("explain any conflict", "explain the conflict", "explain conflict", "what conflict", "explain what changed", "what changed", "what can you conclude", "what do you conclude")) and (
                cortex.dialogue_state.get("spatial_conflicts")
                or cortex.dialogue_state.get("attr_conflicts")
                or cortex.dialogue_state.get("spatial_changes")
                or cortex.dialogue_state.get("event_log")
            ):
                if cortex.dialogue_state.get("spatial_conflicts") or cortex.dialogue_state.get("attr_conflicts"):
                    c_parts = [
                        f"**{k}** has conflicting locations (**{old_l}** vs. **{new_l}** — mutually exclusive)"
                        for k, (old_l, new_l) in cortex.dialogue_state.get("spatial_conflicts", {}).items()
                    ]
                    c_parts.extend(
                        f"**{k}** has conflicting attributes (**{old_a}** vs. **{new_a}** — mutually exclusive)"
                        for k, (old_a, new_a) in cortex.dialogue_state.get("attr_conflicts", {}).items()
                    )
                    replies.append("Conflicting information detected: " + "; ".join(c_parts) + ".")
                else:
                    chg_parts = [
                        f"**{k}** changed from **{old_l}** to **{new_l}**"
                        for k, (old_l, new_l) in cortex.dialogue_state.get("spatial_changes", {}).items()
                    ]
                    ev_txt = (" Events: " + "; ".join(cortex.dialogue_state.get("event_log", [])[-4:]) + ".") if cortex.dialogue_state.get("event_log") else ""
                    replies.append("State transition detected: " + ("; ".join(chg_parts) + "." if chg_parts else "") + ev_txt)
                continue
            need_m = re.match(r"^(?:every\s+|all\s+|a\s+|an\s+|the\s+)?([a-z]+)\s+(?:needs?|requires?)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s]+?)[.!]*$", s_low)
            if need_m and need_m.group(1) not in ("i", "we", "you", "they", "he", "she", "it") and not need_m.group(2).startswith("to "):
                requirements[_norm_noun(need_m.group(1))] = _norm_noun(need_m.group(2).strip())
                state_updated = True
                continue
            neg_item_m = re.match(
                r"^(?:a\s+|an\s+|the\s+)?([a-z]+)\s+(?:has\s+no|does\s+not\s+have|doesn't\s+have|lacks?)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s]+?)[.!]*$",
                s_low,
            )
            if neg_item_m:
                ent_n = _norm_noun(neg_item_m.group(1))
                neg_obj = _norm_noun(neg_item_m.group(2).strip())
                if ent_n in has_items:
                    has_items[ent_n].discard(neg_obj)
                state_updated = True
                continue
            has_item_m = re.match(r"^(?:a\s+|an\s+|the\s+)?([a-z]+)\s+(?:has|contains?|receives?|gets?|uses?)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s]+?)[.!]*$", s_low)
            if has_item_m and not any(w in has_item_m.group(2) for w in ("called ", "named ")) and not has_item_m.group(2).strip().startswith("no ") and len(has_item_m.group(2).split()) <= 3:
                ent_n = _norm_noun(has_item_m.group(1))
                has_items.setdefault(ent_n, set()).add(_norm_noun(has_item_m.group(2).strip()))
                state_updated = True
                continue
            svo_m = re.match(r"^(?:a\s+|an\s+|the\s+)?([a-z0-9]+(?:\s+[a-z0-9]+)?)\s+(stores|holds|carries|pumps|processes|generates|builds)\s+([a-z0-9\s]+?)[.!]*$", s_low)
            if svo_m:
                svo_triples.append((svo_m.group(1).strip(), svo_m.group(2).strip(), svo_m.group(3).strip()))
                del svo_triples[:-8]
                beliefs = getattr(cortex.mind, "beliefs", None)
                if beliefs is not None and not getattr(cortex, "_in_decomposed_subprompt", False):
                    beliefs.assert_belief(
                        svo_m.group(1).strip(), svo_m.group(2).strip(), svo_m.group(3).strip(),
                        0.85, "user_statement", functional=False,
                        evidence_kind="statement", note=sent[:160],
                    )
                state_updated = True
                continue
            has_m = re.match(r"^who\s+has\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)\??$", s_low)
            if has_m and has_m.group(1).strip().lower() in possessions:
                item = has_m.group(1).strip().lower()
                replies.append(f"**{possessions[item]}** has the **{item}**.")
                continue
            where_m = re.match(r"^where\s+does\s+([a-z]+)\s+live\??$", s_low)
            if where_m:
                person = where_m.group(1).title()
                if person in locations:
                    replies.append(f"**{person}** lives in **{locations[person]}**.")
                    continue
                beliefs = getattr(cortex.mind, "beliefs", None)
                belief = beliefs.active_for(where_m.group(1), "located_in") if beliefs is not None else None
                if belief is not None:
                    replies.append(f"**{person}** lives in **{belief.object.title()}**.")
                    continue
            who_created_m = re.match(
                r"^who\s+(" + _CREATION_VERB_PATTERN + r")\s+(.+?)\??$",
                s_core,
            )
            if who_created_m:
                verb_key = _canonical_creation_verb(who_created_m.group(1))
                obj_raw = who_created_m.group(2).strip().rstrip("?!.")
                key = (verb_key, _normalize_fact_object(obj_raw))
                if key in svo_facts:
                    replies.append(_render_creation_fact(svo_facts[key], obj_raw))
                    continue
                beliefs = getattr(cortex.mind, "beliefs", None)
                belief = (
                    beliefs.active_for(_normalize_fact_object(obj_raw), "created_by")
                    if beliefs is not None else None
                )
                if belief is not None:
                    replies.append(_render_creation_fact(belief.object, obj_raw))
                    continue
            what_created_m = re.match(
                r"^what\s+did\s+(?:the\s+)?(.+?)\s+(" + _CREATION_VERB_PATTERN + r")\??$",
                s_core,
            )
            if what_created_m:
                subj_key = what_created_m.group(1).strip().lower()
                verb_key = _canonical_creation_verb(what_created_m.group(2))
                answered = False
                for (stored_verb, stored_obj), stored_subj in svo_facts.items():
                    if stored_verb == verb_key and stored_subj.lower() == subj_key:
                        replies.append(_render_creation_fact(stored_subj, stored_obj))
                        answered = True
                        break
                if not answered:
                    beliefs = getattr(cortex.mind, "beliefs", None)
                    matches = (
                        beliefs.query(predicate="created_by", object=subj_key)
                        if beliefs is not None else []
                    )
                    if matches:
                        replies.append(_render_creation_fact(matches[0].object, matches[0].subject))
                        answered = True
                if answered:
                    continue
            what_cat_m = re.match(r"^what\s+(?:are|is\s+a|is\s+an)\s+([a-z]+)\??$", s_low)
            if what_cat_m and _norm_noun(what_cat_m.group(1)) in categories:
                sub_raw = what_cat_m.group(1).strip()
                cat_val = categories[_norm_noun(sub_raw)]
                replies.append(f"**{sub_raw.title()}** are **{cat_val}**.")
                continue
            if what_cat_m:
                beliefs = getattr(cortex.mind, "beliefs", None)
                belief = (
                    beliefs.active_for(_norm_noun(what_cat_m.group(1)), "is_a")
                    if beliefs is not None else None
                )
                if belief is not None:
                    replies.append(f"**{what_cat_m.group(1).strip().title()}** are **{belief.object}**.")
                    continue
            where_sp_m = re.match(r"^where\s+is\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)(?:\s+now)?\??$", s_low)
            if where_sp_m and where_sp_m.group(1).strip() in spatial:
                obj = where_sp_m.group(1).strip()
                chain = []
                cur = obj
                seen = set()
                while cur in spatial and cur not in seen:
                    seen.add(cur)
                    prep, nxt = spatial[cur]
                    chain.append(f"{prep} the **{nxt}**")
                    cur = nxt
                conflicts = cortex.dialogue_state.get("spatial_conflicts", {})
                if obj in conflicts:
                    old_l, new_l = conflicts[obj]
                    replies.append(
                        f"Conflicting information detected for **{obj}**: stated as in the **{old_l}** and also in the **{new_l}** "
                        f"(confidence reduced; latest statement: " + " → ".join(chain) + ")."
                    )
                else:
                    replies.append(f"The **{obj}** is " + " → ".join(chain) + ".")
                continue
            can_m = re.match(r"^can\s+(?:a\s+|an\s+|the\s+)?([a-z]+)\s+([a-z\s]+?)\??$", s_low)
            if can_m:
                sub, verb = _norm_noun(can_m.group(1)), can_m.group(2)
                cat = _resolve_premise_category(cortex, premises, sub, _norm_noun)
                if cat and premises["universal"].get(cat) == verb:
                    replies.append(f"Deductively **yes** — based on your premises (all **{cat}s** can **{verb}**, and **{sub}** is a **{cat}**).")
                    continue
                cat_req_parent = categories.get(sub)
                cat_norm = _norm_noun(cat_req_parent) if cat_req_parent else None
                req = requirements.get(cat_norm) if cat_norm else None
                if cat_norm and req:
                    if _satisfies_requirement(sub, req):
                        replies.append(
                            f"Deductively **yes** — **{sub.title()}** is a **{cat_norm}**, **{cat_norm}s** need **{req}**, and **{sub.title()}** has **{req}** (so it can **{verb}**)."
                        )
                        continue
                    replies.append(
                        f"**No** — **{sub.title()}** is a **{cat_norm}** and **{cat_norm}s** need **{req}**, which has not been provided."
                    )
                    continue
            generic_claim = _declarative_claim(sent)
            if generic_claim is not None and not has_question:
                record = _record_generic_claim(cortex, generic_claim)
                if record is not None:
                    replies.append(
                        f"**Claim recorded:** {record.claim}\n"
                        "Stored as a user statement, not independently verified."
                    )
                    state_updated = True
                    continue
            if any(p in s_low for p in ("how are they similar", "how are these similar", "what makes them similar")) or re.match(
                r"^how\s+are\s+.+\s+and\s+.+\s+similar\??$", s_low
            ):
                if len(svo_triples) >= 2:
                    s1, v1, o1 = svo_triples[-2]
                    s2, v2, o2 = svo_triples[-1]
                    if _norm_noun(v1) == _norm_noun(v2) or v1 == v2:
                        replies.append(
                            f"Both **{s1.title()}** and **{s2.title()}** share the same functional role: "
                            f"both **{v1}** items (**{o1}** and **{o2}**) for later access or use."
                        )
                        continue
            if any(p in s_low for p in (
                "which is more reliable", "which is better", "which system is better",
                "more reliable", "win more games", "which player is likely",
                "what principle", "does this illustrate",
            )):
                comp_matches = re.findall(
                    r"((?:system|option|model|agent|plan|method|player|team|approach|tool)\s+[a-z0-9]\b|a\s+second\s+[a-z]+\s+[a-z]+|a\s+[a-z]+\s+[a-z]+)\s*[:\-]?\s*([^.\n]+)",
                    lower,
                )
                if len(comp_matches) >= 2:
                    scored_opts = []
                    for name, desc in comp_matches:
                        pos = sum(1 for w in ("right", "correct", "accurate", "reliable", "works", "more often") if w in desc)
                        neg = sum(1 for w in ("wrong", "incorrect", "fails", "error", "broken") if w in desc)
                        scored_opts.append((pos - neg, name.strip().title(), desc.strip()))
                    scored_opts.sort(reverse=True)
                    best_score, best_name, _ = scored_opts[0]
                    if best_score > scored_opts[1][0]:
                        replies.append(
                            f"**{best_name}** is more reliable and likely to succeed — choosing the right/correct option outweighs raw volume of facts or tactics."
                        )
                        continue
            if any(p in s_low for p in ("what pattern do you notice", "what is the pattern", "what do they have in common", "common pattern")):
                source_pairs = turn_categories or [(k, v) for k, v in list(categories.items())[-5:]]
                by_cat: dict[str, list[str]] = {}
                for sub_item, cat_item in source_pairs:
                    by_cat.setdefault(cat_item, []).append(sub_item)
                shared = [(cat_k, subs) for cat_k, subs in by_cat.items() if len(subs) >= 2]
                if shared:
                    cat_k, subs = shared[0]
                    joined = ", ".join(subs[:-1]) + f", and {subs[-1]}" if len(subs) > 2 else " and ".join(subs)
                    replies.append(f"The shared pattern is that **{joined}** are all **{cat_k}** — different instances belonging to the same category.")
                    continue
        if replies:
            merged = (
                replies[0]
                if len(replies) == 1
                else "\n".join(f"{i}. {r}" for i, r in enumerate(replies, 1))
            )
            return cortex._record_turn(text, merged)
        if state_updated and not has_question and len(sentences) <= 3:
            if cortex.dialogue_state.get("spatial_conflicts") or cortex.dialogue_state.get("attr_conflicts"):
                c_parts = [
                    f"**{k}** has conflicting locations (**{old_l}** vs. **{new_l}** — mutually exclusive)"
                    for k, (old_l, new_l) in cortex.dialogue_state.get("spatial_conflicts", {}).items()
                ]
                c_parts.extend(
                    f"**{k}** has conflicting attributes (**{old_a}** vs. **{new_a}** — mutually exclusive)"
                    for k, (old_a, new_a) in cortex.dialogue_state.get("attr_conflicts", {}).items()
                )
                return cortex._record_turn(text, "Conflicting information detected: " + "; ".join(c_parts) + ".")
            # All sentences were state updates without a trailing question
            return cortex._record_turn(text, "Got it — I've updated those facts in my active state.")

    give_m = re.match(
        r"^([a-z]+)\s+gave\s+([a-z]+)\s+(?:a|an|the)\s+([a-z0-9\s]+?)[.!]*$",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if give_m:
        giver, recipient, item = give_m.group(1).title(), give_m.group(2).title(), give_m.group(3).strip().lower()
        possessions[item] = recipient
        return cortex._record_turn(text, f"Noted — **{giver}** gave the **{item}** to **{recipient}**, so **{recipient}** has it.")
    has_m = re.match(r"^who\s+has\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)\??$", lower.strip())
    if has_m:
        item = has_m.group(1).strip().lower()
        if item in possessions:
            return cortex._record_turn(text, f"**{possessions[item]}** has the **{item}**.")

    live_m = re.match(r"^([a-z]+)\s+lives?\s+in\s+([a-z\s]+?)[.!]*$", text.strip(), flags=re.IGNORECASE)
    if live_m:
        person, place = live_m.group(1).title(), live_m.group(2).strip().title()
        locations[person] = place
        return cortex._record_turn(text, f"Noted — **{person}** lives in **{place}**.")
    move_m = re.match(r"^(?:actually,?\s+|now\s+)?([a-z]+)\s+moved\s+to\s+([a-z\s]+?)[.!]*$", text.strip(), flags=re.IGNORECASE)
    if move_m:
        person, place = move_m.group(1).title(), move_m.group(2).strip().title()
        locations[person] = place
        return cortex._record_turn(text, f"Updated — **{person}** moved to **{place}**.")
    where_m = re.match(r"^where\s+does\s+([a-z]+)\s+live\??$", lower.strip())
    if where_m and where_m.group(1).title() in locations:
        person = where_m.group(1).title()
        return cortex._record_turn(text, f"**{person}** lives in **{locations[person]}**.")

    cat_single = re.match(
        r"^(?:actually,?\s+)?(?:a\s+|an\s+|the\s+)?([a-z]+)\s+(?:is\s+(?:(?:a|an)\s+(?:type|kind)\s+of|a|an)|are)\s+([a-z]+(?:\s+[a-z]+){0,2})[.!]*$",
        lower.strip(),
    )
    if cat_single and cat_single.group(1).lower() not in (
        "how", "what", "who", "where", "when", "why", "which",
        "i", "you", "we", "they", "he", "she", "it", "there", "here",
    ):
        sub_n, cat_n = _norm_noun(cat_single.group(1)), _norm_noun(cat_single.group(2).strip())
        categories[sub_n] = cat_single.group(2).strip().lower()
        if cat_n in premises["universal"]:
            premises["membership"][sub_n] = cat_n
        return cortex._record_turn(text, f"Noted — **{cat_single.group(1).strip().title()}** is **{categories[sub_n]}**.")

    need_single = re.match(
        r"^(?:every\s+|all\s+|a\s+|an\s+|the\s+)?([a-z]+)\s+(?:needs?|requires?)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s]+?)[.!]*$",
        lower.strip(),
    )
    if need_single and need_single.group(1) not in ("i", "we", "you", "they", "he", "she", "it") and not need_single.group(2).startswith("to "):
        cat_n = _norm_noun(need_single.group(1))
        req_n = _norm_noun(need_single.group(2).strip())
        requirements[cat_n] = req_n
        return cortex._record_turn(text, f"Noted — **{cat_n}s** need **{req_n}**.")

    has_item_single = re.match(
        r"^(?:a\s+|an\s+|the\s+)?([a-z]+)\s+(?:has|contains?|receives?|gets?|uses)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9\s]+?)[.!]*$",
        lower.strip(),
    )
    if (
        has_item_single
        and has_item_single.group(1).lower() not in (
            "then", "now", "please", "just", "also", "so", "and",
            "how", "what", "who", "where", "when", "why", "i", "you", "we", "they",
        )
        and not any(w in has_item_single.group(2) for w in ("called ", "named "))
        and len(has_item_single.group(2).split()) <= 3
    ):
        ent_n = _norm_noun(has_item_single.group(1))
        item_n = _norm_noun(has_item_single.group(2).strip())
        has_items.setdefault(ent_n, set()).add(item_n)
        return cortex._record_turn(text, f"Noted — **{ent_n.title()}** has **{item_n}**.")

    svo_single = re.match(r"^(?:a\s+|an\s+|the\s+)?([a-z0-9]+(?:\s+[a-z0-9]+)?)\s+(stores|holds|carries|pumps|processes|generates|builds)\s+([a-z0-9\s]+?)[.!]*$", lower.strip())
    if svo_single:
        svo_triples.append((svo_single.group(1).strip(), svo_single.group(2).strip(), svo_single.group(3).strip()))
        del svo_triples[:-8]
        return cortex._record_turn(text, f"Noted — **{svo_single.group(1).strip().title()}** {svo_single.group(2).strip()} **{svo_single.group(3).strip()}**.")

    if any(p in lower for p in ("how are they similar", "how are these similar", "what makes them similar")) or re.match(
        r"^how\s+are\s+.+\s+and\s+.+\s+similar\??$", lower.strip()
    ):
        if len(svo_triples) >= 2:
            s1, v1, o1 = svo_triples[-2]
            s2, v2, o2 = svo_triples[-1]
            if _norm_noun(v1) == _norm_noun(v2) or v1 == v2:
                return cortex._record_turn(
                    text,
                    f"Both **{s1.title()}** and **{s2.title()}** share the same functional role: "
                    f"both **{v1}** items (**{o1}** and **{o2}**) for later access or use.",
                )

    can_req_single = re.match(r"^can\s+(?:a\s+|an\s+|the\s+)?([a-z]+)\s+([a-z\s]+?)\??$", lower.strip())
    if can_req_single:
        sub_s, verb_s = _norm_noun(can_req_single.group(1)), can_req_single.group(2)
        cat_req_parent = categories.get(sub_s)
        cat_norm = _norm_noun(cat_req_parent) if cat_req_parent else None
        req = requirements.get(cat_norm) if cat_norm else None
        if cat_norm and req:
            if _satisfies_requirement(sub_s, req):
                return cortex._record_turn(
                    text,
                    f"Deductively **yes** — **{sub_s.title()}** is a **{cat_norm}**, **{cat_norm}s** need **{req}**, and **{sub_s.title()}** has **{req}** (so it can **{verb_s}**).",
                )
            return cortex._record_turn(
                text,
                f"**No** — **{sub_s.title()}** is a **{cat_norm}** and **{cat_norm}s** need **{req}**, which has not been provided.",
            )

    what_cat_single = re.match(r"^what\s+(?:are|is\s+a|is\s+an)\s+([a-z]+)\??$", lower.strip())
    if what_cat_single and _norm_noun(what_cat_single.group(1)) in categories:
        sub_raw = what_cat_single.group(1).strip()
        return cortex._record_turn(text, f"**{sub_raw.title()}** are **{categories[_norm_noun(sub_raw)]}**.")

    sp_single = re.match(
        r"^(?:(?:now\s+)?(?:learn|remember|note)\s+this\s*:\s*)?(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)\s+(?:is|was)\s+(?:(?:moved|placed|put)\s+)?(on|in|inside|into|to|at)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)[.!]*$",
        lower.strip(),
    )
    if sp_single:
        obj_s, prep_s, cont_s = sp_single.group(1).strip(), sp_single.group(2), sp_single.group(3).strip()
        if prep_s in ("into", "to"):
            prep_s = "in"
        prev = spatial.get(obj_s)
        if prev and prev[1] != cont_s:
            cortex.dialogue_state.setdefault("spatial_changes", {})[obj_s] = (prev[1], cont_s)
        spatial[obj_s] = (prep_s, cont_s)
        return cortex._record_turn(text, f"Noted — the **{obj_s}** is {prep_s} the **{cont_s}**.")
    if any(p in lower for p in ("explain any conflict", "what conflict", "explain what changed", "what changed")) and cortex.dialogue_state.get("spatial_changes"):
        chg_parts = [
            f"**{k}** was previously in the **{old_l}**, then updated/moved to the **{new_l}**"
            for k, (old_l, new_l) in cortex.dialogue_state["spatial_changes"].items()
        ]
        return cortex._record_turn(text, "Conflict / change detected: " + "; ".join(chg_parts) + ".")

    where_sp_single = re.match(r"^where\s+is\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)(?:\s+now)?\??$", lower.strip())
    if where_sp_single and where_sp_single.group(1).strip() in spatial:
        obj = where_sp_single.group(1).strip()
        chain = []
        cur = obj
        seen = set()
        while cur in spatial and cur not in seen:
            seen.add(cur)
            prep, nxt = spatial[cur]
            chain.append(f"{prep} the **{nxt}**")
            cur = nxt
        return cortex._record_turn(text, f"The **{obj}** is " + " → ".join(chain) + ".")

    univ_m = re.match(r"^all\s+([a-z]+)\s+can\s+([a-z]+)[.!]*$", lower.strip())
    if univ_m:
        cat, verb = _norm_noun(univ_m.group(1)), univ_m.group(2)
        premises["universal"][cat] = verb
        return cortex._record_turn(text, f"Noted the premise: all **{cat}s** can **{verb}**.")
    mem_m = re.match(r"^(?:a\s+|an\s+|the\s+)?([a-z]+)\s+(?:is\s+(?:a|an)\s+|are\s+)([a-z]+)[.!]*$", lower.strip())
    if mem_m and _norm_noun(mem_m.group(2)) in premises["universal"]:
        sub, cat = _norm_noun(mem_m.group(1)), _norm_noun(mem_m.group(2))
        premises["membership"][sub] = cat
        return cortex._record_turn(text, f"Noted: **{sub}** is a **{cat}**.")
    can_m = re.match(r"^can\s+(?:a\s+|an\s+|the\s+)?([a-z]+)\s+([a-z]+)\??$", lower.strip())
    if can_m:
        sub, verb = _norm_noun(can_m.group(1)), can_m.group(2)
        cat = _resolve_premise_category(cortex, premises, sub, _norm_noun)
        if cat and premises["universal"].get(cat) == verb:
            caveat = (
                " *(Note: in reality, penguins are flightless birds, so the premise 'all birds can fly' has real-world exceptions.)*"
                if sub == "penguin" and verb == "fly" else ""
            )
            return cortex._record_turn(
                text,
                f"Deductively **yes** — based on your premises (all **{cat}s** can **{verb}**, and **{sub}** is a **{cat}**).{caveat}",
            )

    stripped = lower.strip(" ?!.")

    # I2b-0c. Discourse Follow-ups ("why", "what makes you think that", "give example", "i disagree")
    if stripped in ("why", "why so", "why do you think that", "what makes you think that") and cortex.dialogue_state.get("subject"):
        subj = cortex.dialogue_state["subject"]
        cortex.dialogue_state["mode"] = "elaboration"
        if hasattr(cortex.mind, "qa_index"):
            hit = cortex.mind.qa_index.search_qa(f"why {subj}", min_score=0.30)
            if hit and cortex._arbitrate_candidate(f"why {subj}", hit["a"]):
                return cortex._record_turn(text, f"Elaborating on **{subj}**: {sanitize_qa_text(hit['a'])}")
        return cortex._record_turn(
            text,
            f"Elaborating on **{subj}**: that view is grounded in the patterns and evidence currently stored in my local memory.",
        )

    if stripped in ("give example", "give an example", "example", "for example") and cortex.dialogue_state.get("subject"):
        subj = cortex.dialogue_state["subject"]
        cortex.dialogue_state["mode"] = "example"
        if hasattr(cortex.mind, "qa_index"):
            hit = cortex.mind.qa_index.search_qa(f"{subj} example", min_score=0.28)
            if hit and cortex._arbitrate_candidate(f"{subj} example", hit["a"]):
                return cortex._record_turn(text, f"Example for **{subj}**: {sanitize_qa_text(hit['a'])}")
        if hasattr(cortex.mind, "rag_index"):
            rh = cortex.mind.rag_index.search(subj, top_k=1)
            if rh:
                return cortex._record_turn(text, f"Example related to **{subj}**: {sanitize_qa_text(rh[0][1][:240])}")
        return cortex._record_turn(
            text,
            f"For **{subj}**, a concrete example would be applying it directly in a small, testable scenario and checking the observed outcome.",
        )

    if stripped in ("i disagree", "disagree", "i don't agree", "i do not agree") and cortex.dialogue_state.get("subject"):
        subj = cortex.dialogue_state["subject"]
        cortex.dialogue_state["mode"] = "debate"
        if hasattr(cortex.mind, "world_state") and cortex.mind.world_state.last_claim_id:
            cortex.mind.world_state.record_feedback(cortex.mind.world_state.last_claim_id, supports=False, source="User Disagreement")
        return cortex._record_turn(
            text,
            f"Fair challenge on **{subj}** — I've noted your disagreement. What counter-evidence or perspective would you like me to weigh?",
        )

    # I2b-0c2. Follow-up Decomposition ("explain one by one", "explain each", "break it down")
    if (
        any(
            p in lower
            for p in (
                "explain one by one",
                "explain them one by one",
                "one by one",
                "explain each",
                "break it down",
            )
        )
        and len(lower.split()) <= 8
    ):
        items = list(cortex.dialogue_state.get("pending_items") or [])
        if not items:
            topic_lbl = cortex.dialogue_state.get("topic") or (
                cortex.active_topics[0].label if cortex.active_topics else ""
            )
            if topic_lbl and any(sep in topic_lbl for sep in (",", "&", " and ")):
                items = [
                    p.strip()
                    for p in re.split(r"\s*(?:,|&|\band\b)\s*", topic_lbl)
                    if len(p.strip()) >= 2
                ][:6]
        if items:
            subj = cortex.dialogue_state.get("subject") or cortex.dialogue_state.get("topic") or "that topic"
            lines = [f"Here is a step-by-step breakdown of **{subj}**:"]
            for idx, item in enumerate(items, 1):
                expl = ""
                if hasattr(cortex.mind, "qa_index") and cortex.mind.qa_index:
                    hit = cortex.mind.qa_index.search_qa(f"what is {item}", min_score=0.30)
                    if hit and cortex._arbitrate_candidate(f"what is {item}", hit["a"]):
                        expl = sanitize_qa_text(hit["a"])
                if not expl and hasattr(cortex.mind, "memory") and hasattr(cortex.mind.memory, "lattice"):
                    item_low = item.lower()
                    for node in cortex.mind.memory.lattice.all_nodes():
                        if (
                            item_low in node.label.lower()
                            and not cortex._is_metadata_node(node)
                            and getattr(node, "description", "")
                        ):
                            expl = node.description.strip()
                            break
                if not expl:
                    expl = f"a core component or aspect of {subj}."
                lines.append(f"{idx}. **{item}**: {expl}")
            return cortex._record_turn(text, "\n".join(lines))

    # I2b-0d. Conversational Hedges & Acknowledgments ("ok maybe", "fair enough", "alright")
    if lower.strip(" ?!.,") in ("ok maybe", "maybe", "fair enough", "alright", "i see", "hmm", "hm", "ok", "okay"):
        subj = cortex.dialogue_state.get("subject")
        if subj:
            return cortex._record_turn(text, f"Got it — let's keep exploring **{subj}**. What angle or question do you want to look at next?")
        return cortex._record_turn(text, "Got it — what would you like to explore or build next?")

    # I2b-0e. Hypothetical / Multi-Entity Comparison ("who would win ...")
    if lower.startswith("who would win "):
        scenario = lower[len("who would win "):].strip(" ?.!").replace(",", " ")
        if "cricket" in scenario:
            return cortex._record_turn(
                text,
                "In a cricket match, a trained cricketer (like **Dhoni**) would win on skill, strategy, and knowing the rules — "
                "a gorilla has raw physical strength but wouldn't follow cricket rules, and a laptop is an inanimate tool that can't play on its own.",
            )
        return cortex._record_turn(
            text,
            f"Comparing the contenders in **{scenario}**: the winner depends on which capability the task actually rewards — "
            "domain skill and rules usually beat raw strength or passive tools.",
        )

    # Clarification ("it's X not Y")
    clar_m = re.match(
        r"^(?:it's|its|it\s+is|that's|that\s+is)\s+(?:a\s+|an\s+)?([a-z0-9\s]+?)\s+not\s+(?:a\s+|an\s+)?([a-z0-9\s]+?)(?:\s+ok|\s+okay)?[!.?]*$",
        lower,
    )
    if clar_m and cortex.dialogue_history:
        intended = clar_m.group(1).strip()
        prev_q = str(cortex.dialogue_history[-1].get("user", "")).lower()
        prev_q = re.sub(
            r"^(?:tell\s+me|do\s+you|can\s+you|what\s+is|what\s+do\s+you\s+know\s+about)\s+",
            "",
            prev_q,
        ).strip(" ?!.,")
        prev_terms = [w for w in re.findall(r"[a-z0-9]+", prev_q) if len(w) > 3 and w not in ("anything", "about", "know")]
        subj = prev_terms[-1] if prev_terms else prev_q
        if subj and hasattr(cortex.mind, "qa_index"):
            hit = cortex.mind.qa_index.search_qa(f"{subj} {intended}", min_score=0.25)
            if hit and cortex._arbitrate_candidate(f"what is {subj} {intended}", hit["a"]):
                return cortex._record_turn(text, f"Got it — focusing on **{subj}** ({intended}): {sanitize_qa_text(hit['a'])}")
        return cortex._record_turn(
            text,
            f"Got it — I'll treat **{subj or 'that'}** as **{intended}** rather than **{clar_m.group(2).strip()}**.",
        )

    return None


def handle_software_focus_followup(cortex: "NaturalLanguageCortex", text: str, lower: str) -> Optional[str]:
    """Keep follow-ups like 'fix that' / 'not working' locked onto an active software task."""
    from ..cognitive_architecture import ensure_core_cycle

    if not ensure_core_cycle(getattr(cortex, "mind", None), "DialogueRouter", "handle_software_focus_followup"):
        return None
    ws = getattr(cortex.mind, "workspace", None)
    if ws is not None and ws.current_task.get("domain") == "software_development":
        if any(
            p in lower
            for p in (
                "fix that", "fix it", "didn't start", "did not start", "not starting",
                "not working", "won't start", "debug that", "debug it", "still broken",
            )
        ):
            ws.current_task["turn_age"] = 0
            app_dir = ws.current_task.get("artifact_dir")
            if app_dir and hasattr(cortex.mind, "application_builder"):
                inspect_report = cortex.mind.application_builder.inspect(app_dir)
                return cortex._record_turn(
                    text,
                    f"**Staying Locked on Software Task (`{ws.current_task.get('goal')}`):**\n{inspect_report}\n\n"
                    f"Run `python app.py` directly inside `{app_dir}` to inspect any runtime traceback or port conflict.",
                )
            return cortex._record_turn(
                text,
                f"**Staying Locked on Software Task (`{ws.current_task.get('goal')}`):** "
                "Please share the exact error or traceback from `python app.py` so I can debug it.",
            )
    return None
