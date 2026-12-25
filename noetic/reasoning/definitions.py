"""Answer short definition questions from local passages.

When a question is a plain ``explain X`` / ``what is X`` / ``define X`` and the
normal concept template would have to stretch an unrelated concept to fit, the
honest move is to quote the best local definition of *X* instead.  This module
does not invent facts: it only returns a sentence from an indexed passage that
actually contains the term and a definitional cue.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

_DEF_QUERY_RE = re.compile(
    r"^(?:please\s+)?(?:explain|describe|define|what\s+is|what\s+are|tell\s+me\s+about)\s+"
    r"(?P<term>[a-z0-9][a-z0-9 _-]{1,40})[?!.]*$",
    flags=re.IGNORECASE,
)
_DEF_CUES = (
    " defined ",
    " defined as ",
    " is a ",
    " is an ",
    " refers to ",
    " means ",
    " is the ",
    " are ",
    " was ",
    " is ",
    " known as ",
    " describes ",
)


_NON_CONCEPT_WORDS = {
    "the", "a", "an", "your", "my", "our", "their", "his", "her", "its",
    "this", "that", "these", "those", "it", "them", "me", "us", "you",
    "one", "by", "more", "again", "below", "above", "all", "both", "each",
    "step", "steps", "reasoning", "answer", "question", "example", "detail",
}


def parse_definition_term(text: str) -> Optional[str]:
    match = _DEF_QUERY_RE.match((text or "").strip())
    if not match:
        return None
    term = match.group("term").strip(" ?!.")
    words = term.split()
    if not term or len(words) > 2:
        return None
    if any(word.lower() in _NON_CONCEPT_WORDS for word in words):
        return None
    return term


def _clean_sentence(sentence: str) -> str:
    text = re.sub(r"\s+", " ", sentence).strip()
    text = re.sub(r"^(?:Q|Question)\s*:\s*", "", text, flags=re.IGNORECASE)
    # sciq passages are shaped "Question?: answer. Explanation sentence..."
    if "?:" in text:
        text = text.split("?:", 1)[1].strip()
    return text.strip(" -")


def _pick_definition(term: str, passage: str) -> Optional[str]:
    low_term = term.lower()
    terms = [w for w in re.findall(r"[a-z0-9]+", low_term) if len(w) > 2]
    sentences = re.split(r"(?<=[.!?])\s+", passage)
    candidates: List[str] = []
    for raw in sentences:
        sentence = _clean_sentence(raw)
        low = sentence.lower()
        if low_term not in low and not all(t in low for t in terms):
            continue
        if not any(cue in low for cue in _DEF_CUES):
            continue
        candidates.append(sentence)
    if not candidates:
        return None
    # Prefer sentences that lead with the term and an explicit definition verb.
    for sentence in candidates:
        low = sentence.lower()
        if low.startswith(low_term) and any(
            verb in low for verb in ("defined", "refers to", "means", " is a ", " is an ")
        ):
            return sentence
    for sentence in candidates:
        if sentence.lower().startswith(low_term):
            return sentence
    return candidates[0]


def _sentence_from_hits(term: str, hits: List[Any]) -> Optional[str]:
    for _src, passage, _score in hits:
        sentence = _pick_definition(term, passage)
        if sentence:
            return sentence
    return None


def answer_definition(mind: Any, text: str) -> Optional[str]:
    """Return a quoted local definition for a short definition question (Core-authorized only)."""
    from ..cognitive_architecture import ensure_core_cycle

    if mind is None or not ensure_core_cycle(mind, "DefinitionsEngine", "answer_definition"):
        return None
    term = parse_definition_term(text)
    if not term:
        return None
    rag = getattr(mind, "rag_index", None)
    if rag is None:
        return None
    hits = rag.search(term, top_k=5, min_score=0.42)
    if not hits:
        return None
    sentence = _sentence_from_hits(term, hits)
    if not sentence:
        return None
    label = term.title()
    if sentence.lower().startswith(term.lower()):
        return f"**{label}:** {sentence}"
    return f"**{label}** — {sentence}"
