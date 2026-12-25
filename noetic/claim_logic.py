"""Belief-aware handling of simple capability claims and corrections.

The belief store already knows how to supersede values, but a claim such as
"Dogs can fly." used to be treated as a new concept instead of a belief.  This
module is the missing bridge: it extracts ``X can/cannot Y`` claims, records
them with provenance, applies the correction when the sentence starts with
"actually", and answers follow-up questions from the belief ledger.

It deliberately does not touch universal syllogisms (``All birds can fly``) or
category statements; those have their own reasoning paths.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_CLAIM_RE = re.compile(
    r"^(?:(?:actually|no\s+wait|wait|correction|now)[,\s]+)?"
    r"(?:(?P<some>some)\s+)?"
    r"(?P<subject>[a-z][a-z\s'-]{0,40}?)\s+"
    r"(?P<neg>cannot|can't|can\s+not|can)\s+"
    r"(?P<verb>[a-z]+(?:\s+[a-z]+){0,2})[.!?]*$",
    flags=re.IGNORECASE,
)
_QUERY_RE = re.compile(
    r"^can\s+(?:(?:a|an|the)\s+)?(?P<subject>[a-z][a-z\s'-]{0,40}?)\s+"
    r"(?P<verb>[a-z]+(?:\s+[a-z]+){0,2})\??[.!]*$",
    flags=re.IGNORECASE,
)
_CORRECTION_RE = re.compile(r"^(?:actually|no\s+wait|wait|correction)\b", re.IGNORECASE)
_EXCLUDED_SUBJECTS = {
    "i", "me", "we", "us", "you", "he", "him", "she", "her", "they", "them",
    "it", "this", "that", "these", "those", "there", "here", "one",
    "what", "which", "who", "whom", "whose", "why", "how", "when", "where",
}
# A capability ledger must not answer a multi-step reasoning prompt that merely
# ends with "Can ...?".  These markers mean the block has other work to do.
_REASONING_MARKERS = (
    "generate", "argue", "counter-argument", "hypothesis", "explanations",
    "explain", "reason", "compare", "propose", "step by step",
    "why do", "how do", "how does", "analyse", "analyze", "critique",
    "infer", "inferred", "inference", "deduce", "entail", "conclusion",
    "premise", "syllogism",
)


def _singularize(raw: str) -> str:
    text = (raw or "").strip().lower()
    text = re.sub(r"^(?:a|an|the)\s+", "", text)
    text = re.sub(r"^real\s+", "", text)
    text = re.sub(r"\s+", " ", text).strip(" .!?,'\"")
    if len(text) > 3 and text.endswith("ies"):
        return text[:-3] + "y"
    if len(text) > 3 and text.endswith("s") and not text.endswith("ss"):
        return text[:-1]
    return text


def _plural(subject: str) -> str:
    if subject.endswith("y") and len(subject) > 2:
        return subject[:-1] + "ies"
    if subject.endswith(("s", "x", "ch", "sh")):
        return subject + "es"
    return subject + "s"


def _display_verb(verb: str) -> str:
    return " ".join(word for word in verb.lower().split())


def _split_sentences(text: str) -> List[str]:
    raw = (text or "").strip()
    parts = re.split(r"(?<=[.!?])\s+|\n+", raw)
    return [part.strip() for part in parts if part.strip()]


def _is_universal_or_category(text: str) -> bool:
    low = text.lower()
    return bool(
        re.search(r"\b(?:all|every)\b", low)
        or re.match(r"^\s*no\s+[a-z]", low)
        or re.search(r"\b[a-z][a-z-]{1,30}\s+is\s+(?:a|an)\s+[a-z]", low)
    )


def _active_belief(cortex: Any, subject: str, verb: str):
    beliefs = getattr(cortex.mind, "beliefs", None)
    if beliefs is None:
        return None
    return beliefs.active_for(subject, f"can_{verb.split()[0]}")


def _record_claim(cortex: Any, subject: str, verb: str, positive: bool, source_text: str) -> Tuple[str, Optional[str]]:
    """Record one capability claim and return (display, previous value)."""
    if not getattr(cortex.mind.permissions, "allow_learning", True):
        return None, None
    beliefs = getattr(cortex.mind, "beliefs", None)
    predicate = f"can_{verb.split()[0]}"
    previous = beliefs.active_for(subject, predicate) if beliefs is not None else None
    is_correction = bool(_CORRECTION_RE.match(source_text.strip()))
    if beliefs is not None:
        beliefs.assert_belief(
            subject,
            predicate,
            "yes" if positive else "no",
            confidence=0.95 if is_correction else 0.9,
            source="user_correction" if is_correction else "user_statement",
            functional=True,
            evidence_kind="correction" if is_correction else "statement",
            note=source_text[:180],
        )
    context = getattr(cortex.mind, "working_context", None)
    if context is not None:
        context.facts.append({
            "subject": subject,
            "predicate": predicate,
            "object": "yes" if positive else "no",
            "source": "user_correction" if is_correction else "user_statement",
            "turn": context.turn_index,
        })
        context.facts = context.facts[-context.max_recent:]
    return _plural(subject).title(), (previous.object if previous is not None else None)


def _answer_query(cortex: Any, subject: str, verb: str) -> Optional[str]:
    beliefs = getattr(cortex.mind, "beliefs", None)
    if beliefs is None:
        return None
    predicate = f"can_{verb.split()[0]}"
    belief = beliefs.active_for(subject, predicate)
    related = [
        item for item in beliefs.query(predicate=predicate)
        if item.subject != subject
        and (item.subject.endswith(subject) or subject.endswith(item.subject))
    ]

    if belief is None and not related:
        return None

    if belief is not None:
        if belief.object == "yes":
            main = f"Yes — {_plural(subject)} can {verb}."
        else:
            main = f"No — {_plural(subject)} cannot {verb}."
            if belief.source == "user_correction":
                main += " That is your latest correction."
    else:
        main = f"I don't have a stored belief about whether {_plural(subject)} can {verb}."

    scoped = []
    for item in related:
        if item.object == "yes":
            scoped.append(f"Some {_plural(item.subject)} can {verb}.")
        elif item.object == "no":
            scoped.append(f"Some {_plural(item.subject)} cannot {verb}.")
    if scoped:
        main += " " + " ".join(dict.fromkeys(scoped))
    return main


def handle_claim_logic(cortex: Any, text: str, lower: str) -> Optional[str]:
    """Return a belief-aware reply for capability claims/queries, else ``None``."""
    from .cognitive_architecture import ensure_core_cycle

    if not ensure_core_cycle(getattr(cortex, "mind", None), "ClaimLogic", "handle_claim_logic"):
        return None
    sentences = _split_sentences(text)
    if not sentences:
        return None
    low_all = (text or "").lower()
    if any(marker in low_all for marker in _REASONING_MARKERS):
        return None
    if any(_is_universal_or_category(sentence) for sentence in sentences):
        return None

    updates: List[str] = []
    query: Optional[Tuple[str, str]] = None
    matched_claim = False

    for sentence in sentences:
        clean = re.sub(r"^(?:remember\s+that|note\s+that|learn\s+that)\s+", "", sentence, flags=re.IGNORECASE)
        q_match = _QUERY_RE.match(clean.strip())
        if q_match:
            subject = _singularize(q_match.group("subject"))
            verb = _display_verb(q_match.group("verb"))
            if subject not in _EXCLUDED_SUBJECTS:
                query = (subject, verb)
                continue
        claim = _CLAIM_RE.match(clean.strip())
        if not claim:
            continue
        subject = _singularize(claim.group("subject"))
        if subject in _EXCLUDED_SUBJECTS or not subject:
            continue
        # "some fictional dogs" is a scoped subject, not the same as all dogs.
        if claim.group("some"):
            subject = "fictional " + subject if not subject.startswith("fictional") else subject
        raw_subj = claim.group("subject").strip()
        is_proper_singular = bool(raw_subj[:1].isupper() and not raw_subj.lower().endswith("s"))
        verb = _display_verb(claim.group("verb"))
        positive = claim.group("neg").lower() in ("can",)
        display, previous = _record_claim(cortex, subject, verb, positive, sentence)
        if display is None:
            # Learning is disabled; skip recording this claim.
            continue
        if is_proper_singular:
            display = subject.title()
        matched_claim = True
        if previous is None:
            updates.append(f"- **{display}**: can {verb}." if positive else f"- **{display}**: cannot {verb}.")
        else:
            before = "can" if previous == "yes" else "cannot"
            after = "can" if positive else "cannot"
            if before != after:
                updates.append(f"- **{display}**: {before} {verb} → {after} {verb} (revised).")
            else:
                updates.append(f"- **{display}**: {after} {verb} (confirmed).")

    if not matched_claim and query is None:
        return None

    reply_parts: List[str] = []
    if updates and len(sentences) > 1:
        has_revision = any("(revised)" in u for u in updates)
        has_explicit_correction = any(_CORRECTION_RE.match(s.strip()) for s in sentences)
        if has_revision and not has_explicit_correction and any(k in text.lower() for k in ("what should you believe", "contradict", "conflict", "believe")):
            body = "**Conflicting information detected:**\n" + "\n".join(updates)
            body += "\n\n*Conclusion:* I cannot confidently determine which claim holds until the conflict is resolved (or unless the newer statement is an intentional correction)."
        else:
            body = "**Belief update:**\n" + "\n".join(updates)
        reply_parts.append(body)
    elif updates:
        reply_parts.append(updates[0])

    if query is not None:
        answer = _answer_query(cortex, *query)
        if answer is not None:
            reply_parts.append(f"**Answer:** {answer}")
        elif not updates:
            # No stored belief about this capability: leave the question to the
            # syllogistic / relational reasoner instead of claiming a dead end.
            return None

    if not reply_parts:
        return None
    return "\n\n".join(reply_parts)
