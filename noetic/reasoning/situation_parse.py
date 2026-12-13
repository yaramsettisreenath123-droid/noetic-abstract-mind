"""Lightweight shared situation parser for narrative, epistemic, and counterfactual reasoning."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..language.sentence_parser import parse_sentences
from ..language.word_meaning import location_prep_pattern, normalize_messy_text

DETERMINERS = ("the ", "a ", "an ", "his ", "her ", "their ", "my ", "its ")
PRONOUN_OBJECTS = frozenset({"it", "them", "this", "that", "there", "they"})


def strip_determiner(phrase: str) -> str:
    """Drop leading articles and possessives: 'the red book' -> 'red book'."""
    cleaned = str(phrase or "").strip().lower()
    changed = True
    while changed:
        changed = False
        for det in DETERMINERS:
            if cleaned.startswith(det):
                cleaned = cleaned[len(det):]
                changed = True
    return cleaned


def split_clauses(text: str) -> List[str]:
    """Split prose into sentences and ', but' / ', and' contrast clauses."""
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+|,\s*(?=but\b|and\b)", str(text or ""), flags=re.IGNORECASE)
        if part.strip()
    ]


@dataclass
class EvidenceClaim:
    source: str
    obj: str
    location: str
    weight: float
    prep: str
    raw_sentence: str


@dataclass
class SituationParse:
    clauses: List[str] = field(default_factory=list)
    claims: List[EvidenceClaim] = field(default_factory=list)
    ruled_out: Dict[str, Optional[str]] = field(default_factory=dict)
    initial_belief: Optional[Tuple[str, str]] = None
    last_object: Optional[str] = None
    last_query: str = ""
    unparsed_claims: List[str] = field(default_factory=list)


_LOC_PREP = location_prep_pattern()


def parse_situation(text: str, prep_fn=None) -> SituationParse:
    """Extract reported claims, possibilities, and ruled-out locations from prose."""
    text = normalize_messy_text(text)
    raw_clauses = split_clauses(text)
    clauses: List[str] = []
    for rc in raw_clauses:
        parts = re.split(
            r",\s+(?:and|but)\s+(?=(?:it|they|he|she|i|[A-Z][a-z]+)\s+(?:is|was|are|were|saw|held|noticed|spotted|found|put|placed|moved|left|says?|said)\b)",
            rc,
            flags=re.IGNORECASE,
        )
        clauses.extend(p.strip() for p in parts if p.strip())
    claims: List[EvidenceClaim] = []
    ruled_out: Dict[str, Optional[str]] = {}
    initial_belief: Optional[Tuple[str, str]] = None
    last_obj: Optional[str] = None
    last_loc: Optional[str] = None
    last_first_hand_who: Optional[str] = None
    unparsed_claims: List[str] = []

    def _norm_prep(p: Optional[str]) -> str:
        return prep_fn(p) if prep_fn else (str(p or "in").lower() or "in")

    for s_idx, s_str in enumerate(clauses):
        s_low = s_str.lower()
        if not s_str or s_str.endswith("?"):
            continue
        m_left = re.search(
            r"\b(?:left|lost|looking\s+for|find)\s+(?:the\s+|my\s+|a\s+|an\s+)?([a-z][a-z0-9_-]{2,20})\b",
            s_low,
        )
        if m_left and m_left.group(1).strip() not in PRONOUN_OBJECTS:
            last_obj = m_left.group(1).strip()

        m_might_or = re.match(
            rf"^(?:the\s+|my\s+|a\s+|an\s+)?(?P<mobj>[a-z0-9 _-]{{2,25}}?)\s+(?:might|may|could)\s+be\s+"
            rf"(?P<mprep>{_LOC_PREP})\s+(?:the\s+|a\s+|an\s+|my\s+)?(?P<mloc1>[a-z0-9 _-]{{2,25}}?)\s+or\s+"
            rf"(?:(?:{_LOC_PREP})\s+)?(?:the\s+|a\s+|an\s+|my\s+)?(?P<mloc2>[a-z0-9 _-]{{2,25}})[.!]*$",
            s_str,
            flags=re.IGNORECASE,
        )
        if m_might_or:
            mobj = strip_determiner(m_might_or.group("mobj"))
            ml1 = strip_determiner(m_might_or.group("mloc1"))
            ml2 = strip_determiner(m_might_or.group("mloc2"))
            mprep = _norm_prep(m_might_or.group("mprep"))
            if mobj and mobj not in PRONOUN_OBJECTS:
                last_obj = mobj
            ruled_out.pop(ml1, None)
            ruled_out.pop(ml2, None)
            claims.append(EvidenceClaim("Possibility", mobj, ml1, 0.45 + 0.05 * s_idx, mprep, s_str))
            claims.append(EvidenceClaim("Possibility", mobj, ml2, 0.45 + 0.05 * s_idx, mprep, s_str))
            continue

        m_neg_loc = re.match(
            rf"^(?:the\s+|my\s+|a\s+|an\s+)?(?P<nobj>[a-z0-9 _-]{{2,25}}?)\s+(?:is|was|are|were)\s+not\s+"
            rf"(?P<nprep>{_LOC_PREP})\s+(?:the\s+|a\s+|an\s+|my\s+)?(?P<nloc>[a-z0-9 _-]{{2,25}})[.!]*$",
            s_str,
            flags=re.IGNORECASE,
        )
        if m_neg_loc:
            nobj = strip_determiner(m_neg_loc.group("nobj"))
            nloc = strip_determiner(m_neg_loc.group("nloc"))
            if nobj in PRONOUN_OBJECTS and last_obj:
                nobj = last_obj
            elif nobj and nobj not in PRONOUN_OBJECTS:
                last_obj = nobj
            if nloc:
                ruled_out[nloc] = nobj
            continue

        m_bag_empty = re.search(
            r"\b(?:found|saw)\s+(?:that\s+)?(?:the\s+|a\s+|an\s+)?(?P<eloc>[a-z0-9 _-]{2,20}?)\s+was\s+empty\b",
            s_str,
            flags=re.IGNORECASE,
        )
        if m_bag_empty:
            eloc = strip_determiner(m_bag_empty.group("eloc"))
            if eloc:
                ruled_out[eloc] = last_obj
            continue

        m_might = re.match(
            rf"^(?:the\s+|my\s+|a\s+|an\s+)?(?P<mobj>[a-z0-9 _-]{{2,25}}?)\s+(?:might|may|could)\s+be\s+"
            rf"(?P<mprep>{_LOC_PREP})\s+(?:the\s+|a\s+|an\s+|my\s+)?(?P<mloc>[a-z0-9 _-]{{2,25}})[.!]*$",
            s_str,
            flags=re.IGNORECASE,
        )
        if m_might:
            mobj = strip_determiner(m_might.group("mobj"))
            mloc = strip_determiner(m_might.group("mloc"))
            mprep = _norm_prep(m_might.group("mprep"))
            if mobj and mobj not in PRONOUN_OBJECTS:
                last_obj = mobj
            last_loc = mloc
            ruled_out.pop(mloc, None)
            claims.append(EvidenceClaim("Possibility", mobj, mloc, 0.45 + 0.05 * s_idx, mprep, s_str))
            continue

        m_checked_neg = re.search(
            r"\b(?P<cwho>i|my\s+[a-z]+|[A-Z][a-z]+)\s+(?:checked|searched|looked\s+(?:in|inside|on|at))\s+"
            r"(?:the\s+|a\s+|an\s+|my\s+)?(?P<cloc>[a-z0-9 _-]{2,25}?)\s+"
            r"(?:and\s+)?(?:didn't|did\s+not|could\s+not|couldn't)\s+find\b",
            s_str,
            flags=re.IGNORECASE,
        )
        if m_checked_neg:
            cloc = strip_determiner(m_checked_neg.group("cloc"))
            if cloc:
                ruled_out[cloc] = last_obj
            continue

        if re.search(r"\b(?:wasn't|was\s+not|isn't|is\s+not|not)\s+there\b", s_low) and last_loc:
            ruled_out[last_loc] = last_obj
            continue

        # Strip optional outer speech attribution: "Ravi said Anil thinks the key is in the box." -> "Anil thinks..."
        s_src_clean = re.sub(
            r"^(?:[A-Z][a-z]+)\s+(?:says?|said|told\s+[a-z]+)\s+(?:that\s+)?(?=(?:[A-Z][a-z]+|i)\s+(?:thinks?|believes?|suspects?|assumes?)\b)",
            "",
            s_str,
        )
        # Witnessed action: "X saw/watched/noticed Y put/move Z ..." -> tracked by false_belief._events, not m_src
        if re.match(
            r"^(?:[A-Za-z][a-z]+)\s+(?:sees?|saw|watches?|watched|notices?|noticed)\s+(?:[A-Za-z][a-z]+)\s+"
            r"(?:put|puts|place|places|placed|move|moves|moved|take|takes|took|drop|drops|dropped|hide|hides|hid|tuck|tucks|tucked|leave|leaves|left)\b",
            s_str,
            flags=re.IGNORECASE,
        ):
            continue

        # Track first-hand "I <verb> <obj> ... myself" for any non-mental action verb
        m_fh = re.search(
            r"\b(?P<fwho>i)\s+(?P<fverb>[a-z]{2,20})\s+(?:the\s+|my\s+|a\s+|an\s+)?(?P<fobj>[a-z0-9 _-]{2,25}?)(?:\s+(?:in|on|with)\s+my\s+[a-z]+)?\s+(?:myself\b|[.!]*$)",
            s_str,
            flags=re.IGNORECASE,
        )
        if m_fh and m_fh.group("fverb").lower() not in ("think", "thought", "remember", "recall", "guess", "guessed", "assume", "assumed", "imagine", "imagined", "believe", "believed"):
            if "myself" in s_low or m_fh.group("fverb").lower() in ("held", "saw", "noticed", "spotted", "found"):
                fobj = strip_determiner(m_fh.group("fobj"))
                if fobj and fobj not in PRONOUN_OBJECTS:
                    last_obj = fobj
                last_first_hand_who = "You"

        # Follow-up clause after first-hand observation: "it was in the box"
        if last_first_hand_who and last_obj:
            m_it_loc = re.match(
                rf"^(?:and\s+)?(?:it|they)\s+(?:is|was|are|were)\s+"
                rf"(?P<iprep>{_LOC_PREP})\s+"
                rf"(?:the\s+|a\s+|an\s+|my\s+)?(?P<iloc>[a-z0-9 _-]{{2,30}})[.!]*$",
                s_str,
                flags=re.IGNORECASE,
            )
            if m_it_loc:
                iloc = strip_determiner(m_it_loc.group("iloc"))
                iprep = _norm_prep(m_it_loc.group("iprep"))
                last_loc = iloc
                ruled_out.pop(iloc, None)
                claims.append(EvidenceClaim(last_first_hand_who, last_obj, iloc, 1.10 + 0.05 * s_idx, iprep, s_str))
                last_first_hand_who = None
                continue

        # Strip leading "but now " / "now " (track explicit corrective/reported moves, not plain story moves like "Ravi put ball in basket")
        has_now_or_report = bool(re.search(r"^(?:and\s+|but\s+)?now\b|\b(?:says?|said|thinks?|thought|believes?|claims?|claimed|reports?|reported|remembers?|recalls?|saw|held|noticed|spotted|found|checked|searched)\b", s_src_clean, flags=re.IGNORECASE))
        s_src_clean = re.sub(r"^(?:and\s+|but\s+)?(?:now\s+)?", "", s_src_clean, flags=re.IGNORECASE)
        m_src = re.search(
            r"\b(?P<who>i|my\s+[a-z]+|[A-Za-z][a-z]+)\s+"
            r"(?P<sverb>remembers?|recalls?|thought|thinks?|believes?|suspects?|assumes?|guesses?|guessed|claims?|claimed|reports?|reported|"
            r"(?:says?|said)\s+(?:(?:that\s+)?(?:he|she|they)\s+(?:(?:later|then|also|earlier|recently|just)\s+)?(?:saw|put|placed|moved|left))|says?|said|saw|held|noticed|spotted|found|checked|searched|put|placed|moved)\s+"
            r"(?:that\s+)?(?:(?:leaving|putting|placing)\s+)?(?:the\s+|my\s+|a\s+|an\s+)?(?P<sobj>[a-z0-9 _-]{2,25}?)\s+"
            rf"(?:(?:'s|'re|\bis|\bwas|\bare|\bwere)\s+)?(?P<sprep>{_LOC_PREP})\s+"
            r"(?:the\s+|a\s+|an\s+|my\s+)?(?P<sloc>[a-z0-9 _-]{2,30}?)"
            r"(?:\s+(?:myself|himself|herself|themselves|while|when|before|after|yesterday|today|later|earlier|recently|this\s+morning|this\s+evening|last\s+night|tonight|just\s+now)\b[^.!]*)?[.!]*$",
            s_src_clean,
            flags=re.IGNORECASE,
        ) if has_now_or_report else None
        if m_src and m_src.group("who").strip().lower() not in ("been", "was", "were", "is", "are", "had", "has", "have", "being", "the", "a", "an", "it", "they", "he", "she", "and", "but", "then", "later"):
            raw_who = m_src.group("who").strip()
            who = "You" if raw_who.lower() == "i" else raw_who.title()
            sv = m_src.group("sverb").lower()
            raw_sobj = re.sub(r"^(?:leaving|putting|placing)\s+", "", strip_determiner(m_src.group("sobj")))
            raw_sobj = strip_determiner(raw_sobj)
            if raw_sobj.split()[-1:] and raw_sobj.split()[-1] in PRONOUN_OBJECTS and last_obj:
                sobj = last_obj
            else:
                sobj = last_obj if raw_sobj in PRONOUN_OBJECTS and last_obj else raw_sobj
            if sobj and sobj not in PRONOUN_OBJECTS:
                last_obj = sobj
            sloc = strip_determiner(m_src.group("sloc"))
            sprep = _norm_prep(m_src.group("sprep"))
            if who.lower() in ("i", "you") and sloc in ("hand", "hands") and "myself" in s_low:
                continue
            last_loc = sloc
            if who.lower() in ("i", "you") and any(k in sv for k in ("thought", "think", "remember", "recall")):
                initial_belief = (sobj, sloc)
                w = 0.35
            elif any(k in sv for k in ("checked", "searched")):
                ruled_out.pop(sloc, None)
                w = 1.20
            elif any(k in sv for k in ("put", "placed", "moved", "left")):
                ruled_out.pop(sloc, None)
                w = 1.05
            elif any(k in sv for k in ("saw", "held", "noticed", "spotted", "found")) or (who.lower() in ("i", "you") and "myself" in s_low):
                ruled_out.pop(sloc, None)
                w = 1.10 if who.lower() in ("i", "you") else 0.90
            elif any(k in sv for k in ("say", "says", "said")):
                w = 0.70
            elif any(k in sv for k in ("think", "believe", "suspect", "assume", "guess")):
                w = 0.45
            else:
                w = 0.35
            w += 0.05 * s_idx
            claims.append(EvidenceClaim(who, sobj, sloc, w, sprep, s_str))
        elif re.search(r"\b(?:says?|said|claims?|claimed|reports?|reported)\b", s_src_clean, flags=re.IGNORECASE):
            unparsed_claims.append(s_str)

    # Front-layer SentenceParser supplement: add any structured claims/negations missed by patterns
    existing_keys = {(c.source.lower(), c.obj.lower(), c.location.lower()) for c in claims}
    existing_raws = {c.raw_sentence.strip().lower() for c in claims if c.raw_sentence}
    _src_weights = {"first_hand": 1.10, "saw": 0.90, "said": 0.70, "told": 0.70, "thought": 0.45}
    for r_idx, rec in enumerate(parse_sentences(text)):
        if rec.raw.strip().lower() in existing_raws:
            continue
        if rec.location and rec.object:
            sloc = strip_determiner(rec.location)
            sobj = strip_determiner(rec.object)
            if rec.negated:
                ruled_out.setdefault(sloc, sobj)
            elif rec.source_type in _src_weights and rec.agent:
                raw_who_p = rec.agent.strip()
                who = "You" if raw_who_p.lower() == "i" else raw_who_p.title()
                sprep = _norm_prep(rec.preposition or "in")
                key = (who.lower(), sobj.lower(), sloc.lower())
                if key not in existing_keys:
                    existing_keys.add(key)
                    existing_raws.add(rec.raw.strip().lower())
                    claims.append(EvidenceClaim(who, sobj, sloc, _src_weights[rec.source_type] + 0.05 * r_idx, sprep, rec.raw))
                    unparsed_claims = [u for u in unparsed_claims if u != rec.raw]

    return SituationParse(
        clauses=clauses,
        claims=claims,
        ruled_out=ruled_out,
        initial_belief=initial_belief,
        last_object=last_obj,
        last_query=clauses[-1].lower() if clauses else "",
        unparsed_claims=unparsed_claims,
    )
