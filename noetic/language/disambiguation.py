"""Sense disambiguation for short, genuinely ambiguous terms.

Bare words like "python" or "jaguar" have several common meanings.  Answering
one sense without asking which one the user meant is a silent guess, so this
module asks a short disambiguation question and remembers the choice for the
next few follow-ups ("i mean the language", "not the snake").
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


SENSES: Dict[str, List[Dict[str, Any]]] = {
    "python": [
        {
            "label": "Programming language",
            "keywords": ("language", "programming", "code", "software", "script"),
            "detail": "a high-level programming language used for scripting, data work, and software development",
        },
        {
            "label": "Snake",
            "keywords": ("snake", "constrictor", "reptile", "animal"),
            "detail": "constrictor snakes — large non-venomous snakes that kill by constriction",
        },
    ],
    "apple": [
        {
            "label": "Technology company",
            "keywords": ("company", "technology", "iphone", "computer", "brand"),
            "detail": "the technology company that makes the iPhone, Mac, and related products",
        },
        {
            "label": "Fruit",
            "keywords": ("fruit", "food", "tree", "eat"),
            "detail": "the edible fruit produced by an apple tree",
        },
    ],
    "jaguar": [
        {
            "label": "Animal",
            "keywords": ("animal", "cat", "wild", "big cat"),
            "detail": "a large wild cat native to the Americas",
        },
        {
            "label": "Car brand",
            "keywords": ("car", "brand", "vehicle", "automobile"),
            "detail": "the British luxury car brand",
        },
    ],
    "mercury": [
        {
            "label": "Planet",
            "keywords": ("planet", "space", "solar"),
            "detail": "the smallest planet in the Solar System and the closest to the Sun",
        },
        {
            "label": "Chemical element",
            "keywords": ("element", "metal", "chemical", "thermometer"),
            "detail": "the liquid metal chemical element with atomic number 80",
        },
    ],
    "java": [
        {
            "label": "Programming language",
            "keywords": ("language", "programming", "code", "software"),
            "detail": "a high-level programming language used for applications and services",
        },
        {
            "label": "Island",
            "keywords": ("island", "indonesia", "place", "geography"),
            "detail": "the Indonesian island and home of the capital Jakarta",
        },
    ],
    "code red": [
        {
            "label": "Military / emergency alert",
            "keywords": ("military", "emergency", "alert", "warning"),
            "detail": "a military or emergency status signalling a severe alert",
        },
        {
            "label": "Mountain Dew flavor",
            "keywords": ("mountain dew", "drink", "soda", "flavor"),
            "detail": "the Mountain Dew Code Red soda flavor",
        },
    ],
}

_NORMALIZE_RE = re.compile(r"[^a-z0-9 ]+")


def _normalize(text: str) -> str:
    return " ".join(_NORMALIZE_RE.sub(" ", (text or "").lower()).split())


def _term_from_query(text: str) -> Optional[str]:
    clean = _normalize(text.strip(" ?!."))
    if clean in SENSES:
        return clean
    match = re.match(
        r"^(?:tell\s+me\s+about|what\s+about|what\s+is|what\s+are|explain|describe)\s+"
        r"(?:the\s+)?(.+)$",
        clean,
    )
    if match:
        candidate = match.group(1).strip()
        if candidate in SENSES:
            return candidate
    return None


def _followup_sense(text: str, senses: List[Dict[str, Any]], current: int, lower: str) -> Optional[int]:
    short = len(lower.split()) <= 10
    if not short:
        return None
    negated = bool(re.search(r"\bnot\s+the\b", lower)) or "not " in lower[:12]
    for index, sense in enumerate(senses):
        if any(re.search(rf"\b{re.escape(keyword)}\b", lower) for keyword in sense["keywords"]):
            if negated and index == current:
                return 1 - index if len(senses) == 2 else next(
                    (i for i in range(len(senses)) if i != index), None
                )
            return index
    if re.search(r"\bi\s+mean\s+the\b", lower) and len(senses) >= 2:
        return 0
    return None


def match_ambiguous_term(_cortex: Any, text: str, _lower: str) -> float:
    if _term_from_query(text) is not None:
        return 0.9994
    return 0.0


def handle_ambiguous_term(cortex: Any, text: str, _lower: str) -> Optional[str]:
    from ..cognitive_architecture import ensure_core_cycle

    if not ensure_core_cycle(getattr(cortex, "mind", None), "Disambiguation", "handle_ambiguous_term"):
        return None
    term = _term_from_query(text)
    if term is None:
        return cortex._record_turn(text, "Which term did you mean?")
    senses = SENSES[term]
    state = getattr(cortex, "dialogue_state", None)
    if state is not None:
        state["ambiguous_term"] = term
        state["ambiguous_sense"] = None
    lines = [f"I see multiple meanings for **{term}**:"]
    for index, sense in enumerate(senses, 1):
        lines.append(f"  {index}. **{sense['label']}** — {sense['detail']}.")
    lines.append("")
    lines.append("Which one do you mean?")
    return cortex._record_turn(text, "\n".join(lines))


def match_sense_followup(cortex: Any, text: str, lower: str) -> float:
    state = getattr(cortex, "dialogue_state", None)
    if not state:
        return 0.0
    term = state.get("ambiguous_term")
    if term not in SENSES:
        return 0.0
    current = state.get("ambiguous_sense")
    if current is None:
        current = 0
    if _followup_sense(text, SENSES[term], int(current), lower) is not None:
        return 0.9993
    return 0.0


def handle_sense_followup(cortex: Any, text: str, lower: str) -> Optional[str]:
    from ..cognitive_architecture import ensure_core_cycle

    if not ensure_core_cycle(getattr(cortex, "mind", None), "Disambiguation", "handle_sense_followup"):
        return None
    state = getattr(cortex, "dialogue_state", None)
    if not state:
        return None
    term = state.get("ambiguous_term")
    senses = SENSES.get(term or "", [])
    if not senses:
        return cortex._record_turn(text, "Which term did you mean?")
    current = int(state.get("ambiguous_sense") or 0)
    index = _followup_sense(text, senses, current, lower)
    if index is None:
        index = current
    chosen = senses[index]
    other = next((s for i, s in enumerate(senses) if i != index), None)
    state["ambiguous_sense"] = index
    reply = (
        f"Understood — by **{term}** you mean **{chosen['label']}**: "
        f"{chosen['detail']}."
    )
    if other is not None:
        reply += f" This is not the **{other['label']}** sense."
    return cortex._record_turn(text, reply)
