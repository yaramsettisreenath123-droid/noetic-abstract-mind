"""Front-layer sentence parser producing structured SentenceRecord objects.

Uses spaCy (``en_core_web_sm``) offline when installed, and falls back to an
offline structural clause parser when spaCy is unavailable.  Callers keep their
existing pattern-based logic as a fallback whenever a sentence cannot be parsed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple

from .word_meaning import location_prep_pattern, normalize_messy_text

try:
    import spacy as _spacy  # type: ignore
except Exception:
    _spacy = None


@dataclass
class SentenceRecord:
    """Structured semantic representation of a single clause/sentence."""

    agent: Optional[str] = None
    action: Optional[str] = None
    object: Optional[str] = None
    location: Optional[str] = None
    preposition: Optional[str] = None
    negated: bool = False
    source_type: str = "fact"  # first_hand | saw | said | told | thought | fact | question
    resolved_pronouns: Dict[str, str] = field(default_factory=dict)
    ambiguous_pronouns: Dict[str, List[str]] = field(default_factory=dict)
    raw: str = ""
    parser_backend: str = "structural"


_REPORT_SOURCE: Dict[str, str] = {
    "say": "said",
    "says": "said",
    "said": "said",
    "claim": "said",
    "claims": "said",
    "claimed": "said",
    "report": "said",
    "reports": "said",
    "reported": "said",
    "tell": "told",
    "tells": "told",
    "told": "told",
    "see": "saw",
    "sees": "saw",
    "saw": "saw",
    "notice": "saw",
    "notices": "saw",
    "noticed": "saw",
    "spot": "saw",
    "spots": "saw",
    "spotted": "saw",
    "find": "saw",
    "finds": "saw",
    "found": "saw",
    "hold": "first_hand",
    "holds": "first_hand",
    "held": "first_hand",
    "think": "thought",
    "thinks": "thought",
    "thought": "thought",
    "believe": "thought",
    "believes": "thought",
    "believed": "thought",
}

_PERSON_PRONOUNS = {"he", "she", "they"}
_OBJECT_PRONOUNS = {"it", "them", "this", "that"}
_DET_RE = re.compile(r"^(?:the|a|an|my|his|her|their|its)\s+", re.IGNORECASE)
_LOC_PREP_RE = location_prep_pattern()


def _strip_det(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    cleaned = _DET_RE.sub("", s.strip(" .?!,;:")).strip()
    return cleaned or None


class SentenceParser:
    """Parse prose into SentenceRecords with pronoun resolution and ambiguity detection."""

    def __init__(self) -> None:
        self._nlp: Any = None
        self.has_spacy: bool = False
        if _spacy is not None:
            try:
                self._nlp = _spacy.load("en_core_web_sm")
                self.has_spacy = True
            except Exception:
                self._nlp = None
                self.has_spacy = False

    def parse_sentence(self, clause: str) -> Optional[SentenceRecord]:
        """Parse a single clause into a SentenceRecord, or return None if unparsed."""
        text = (clause or "").strip()
        if not text:
            return None
        # Witnessed action: "X saw/watched/noticed Y <do> Z <prep> W"
        m_wit = re.match(
            rf"^(?P<witness>[A-Za-z][a-z]+)\s+(?:sees?|saw|watches?|watched|notices?|noticed)\s+"
            rf"(?P<actor>[A-Za-z][a-z]+)\s+"
            rf"(?P<averb>put|puts|place|places|placed|move|moves|moved|take|takes|took|drop|drops|dropped|hide|hides|hid|tuck|tucks|tucked|leave|leaves|left)\s+"
            rf"(?P<obj>(?:the|my|a|an)\s+[a-z0-9 _-]{{2,25}}?|it|them)\s+"
            rf"(?P<prep>{_LOC_PREP_RE})\s+"
            rf"(?:the|a|an|my)?\s*(?P<loc>[a-z0-9 _-]{{2,30}})[.!]*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_wit:
            return SentenceRecord(
                agent=m_wit.group("actor").strip(),
                action=m_wit.group("averb").strip().lower(),
                object=_strip_det(m_wit.group("obj")),
                location=_strip_det(m_wit.group("loc")),
                preposition=m_wit.group("prep").strip().lower(),
                negated=False,
                source_type="saw",
                raw=text,
                parser_backend="structural",
            )
        if self._nlp is not None:
            rec = self._parse_spacy(text)
            if rec is not None:
                return rec
        return self._parse_structural(text)

    def parse_text(self, text: str) -> List[SentenceRecord]:
        """Parse multi-sentence text into SentenceRecords with cross-sentence pronoun tracking."""
        text = normalize_messy_text(text)
        raw_parts = [
            p.strip()
            for p in re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
            if p.strip()
        ]
        clauses: List[str] = []
        for rp in raw_parts:
            sub = re.split(
                r",\s+(?:and|but)\s+(?=(?:it|they|he|she|i|[A-Z][a-z]+)\s+)",
                rp,
                flags=re.IGNORECASE,
            )
            clauses.extend(s.strip() for s in sub if s.strip())

        records: List[SentenceRecord] = []
        recent_objects: List[str] = []
        recent_people: List[str] = []
        last_clause_people: List[str] = []

        for cl in clauses:
            rec = self.parse_sentence(cl)
            if rec is None:
                continue

            # Resolve pronouns in agent/object against discourse history
            clause_people: List[str] = []
            if rec.agent:
                ag_low = rec.agent.lower()
                if ag_low in _PERSON_PRONOUNS:
                    if len(last_clause_people) >= 2:
                        rec.ambiguous_pronouns[ag_low] = list(last_clause_people)
                    elif recent_people:
                        rec.resolved_pronouns[ag_low] = recent_people[-1]
                        rec.agent = recent_people[-1]
                else:
                    clause_people.append(rec.agent)
                    recent_people.append(rec.agent)

            if rec.object:
                obj_low = rec.object.lower()
                if obj_low in _OBJECT_PRONOUNS:
                    if recent_objects:
                        rec.resolved_pronouns[obj_low] = recent_objects[-1]
                        rec.object = recent_objects[-1]
                else:
                    if rec.agent and rec.action and rec.action.lower() not in ("is", "are", "was", "were"):
                        # e.g. "The coach scolded the player" -> both coach & player are person candidates
                        if rec.location is None:
                            clause_people.append(rec.object)
                            recent_people.append(rec.object)
                        else:
                            recent_objects.append(rec.object)
                    else:
                        recent_objects.append(rec.object)

            if clause_people:
                last_clause_people = clause_people
            records.append(rec)

        return records

    def _parse_spacy(self, text: str) -> Optional[SentenceRecord]:
        doc = self._nlp(text)
        root = next((tok for tok in doc if tok.dep_ == "ROOT"), None)
        if root is None:
            return None

        negated = any(tok.dep_ == "neg" or tok.lower_ in ("not", "n't", "never") for tok in doc)
        source_type = "question" if text.endswith("?") else _REPORT_SOURCE.get(root.lower_, "fact")

        # Check embedded ccomp if root is a reporting verb (e.g. "Farida says the scarf is ...")
        target_verb = root
        outer_agent = None
        for child in root.children:
            if child.dep_ in ("nsubj", "nsubjpass"):
                outer_agent = _strip_det("".join(t.text_with_ws for t in child.subtree).strip())
            if child.dep_ == "ccomp" and root.lower_ in _REPORT_SOURCE:
                target_verb = child

        if outer_agent and outer_agent.lower() in ("i", "you") and (source_type in ("saw", "first_hand") or "myself" in text.lower()):
            source_type = "first_hand"
            outer_agent = "You"

        agent = outer_agent
        obj = None
        loc = None
        prep = None

        for child in target_verb.children:
            if child.dep_ in ("nsubj", "nsubjpass") and target_verb is not root:
                obj = _strip_det("".join(t.text_with_ws for t in child.subtree).strip())
            elif child.dep_ in ("nsubj", "nsubjpass") and agent is None:
                agent = _strip_det("".join(t.text_with_ws for t in child.subtree).strip())
            elif child.dep_ in ("dobj", "obj") and obj is None:
                obj = _strip_det("".join(t.text_with_ws for t in child.subtree).strip())
            elif child.dep_ == "prep":
                pobj = next((gc for gc in child.children if gc.dep_ == "pobj"), None)
                if pobj is not None:
                    prep = child.lower_
                    loc = _strip_det("".join(t.text_with_ws for t in pobj.subtree).strip())
                    if prep == "on" and loc and loc.lower().startswith("top of "):
                        prep = "on top of"
                        loc = _strip_det(loc[7:])
                    elif prep == "in" and loc and loc.lower().startswith("front of "):
                        prep = "in front of"
                        loc = _strip_det(loc[9:])

        if not any((agent, obj, loc)):
            return None
        return SentenceRecord(
            agent=agent,
            action=target_verb.lower_,
            object=obj,
            location=loc,
            preposition=prep,
            negated=negated,
            source_type=source_type,
            raw=text,
            parser_backend="spacy",
        )

    def _parse_structural(self, text: str) -> Optional[SentenceRecord]:
        low = text.lower()
        negated = bool(re.search(r"\b(?:not|n't|never|didn't|wasn't|isn't|weren't|couldn't)\b", low))
        is_q = text.endswith("?")

        # 1. Reported claim: "<Agent> <report_verb> [that] <obj> [is/was] <prep> <loc>"
        m_rep = re.match(
            rf"^(?P<agent>i|my\s+[a-z]+|[A-Za-z][a-z]+)\s+"
            rf"(?P<verb>says?|said|claims?|claimed|reports?|reported|told\s+[a-z]+|thinks?|thought|believes?|believed|saw|held|noticed|spotted|found)\s+"
            rf"(?:that\s+)?(?P<obj>(?:the|my|a|an)\s+[a-z0-9 _-]{{2,25}}?|it|them)\s+"
            rf"(?:(?:is|was|are|were)\s+)?(?P<prep>{_LOC_PREP_RE})\s+"
            rf"(?:the|a|an|my)?\s*(?P<loc>[a-z0-9 _-]{{2,30}}?)(?:\s+myself)?[.!]*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_rep and m_rep.group("agent").strip().lower() not in ("the", "a", "an", "it", "they", "he", "she"):
            ag = m_rep.group("agent").strip()
            vb = m_rep.group("verb").strip().lower().split()[0]
            stype = _REPORT_SOURCE.get(vb, "said")
            if ag.lower() == "i" and (stype in ("saw", "first_hand") or "myself" in low):
                stype = "first_hand"
            return SentenceRecord(
                agent=ag,
                action=vb,
                object=_strip_det(m_rep.group("obj")),
                location=_strip_det(m_rep.group("loc")),
                preposition=m_rep.group("prep").strip().lower(),
                negated=negated,
                source_type="question" if is_q else stype,
                raw=text,
                parser_backend="structural",
            )

        # 2. Spatial state: "<Obj> is/was [not] <prep> <Loc>"
        m_loc = re.match(
            rf"^(?P<obj>(?:the|a|an|my)\s+[a-z0-9 _-]{{2,25}}?|it|they)\s+"
            rf"(?P<verb>is|are|was|were)(?:\s+not)?\s+"
            rf"(?P<prep>{_LOC_PREP_RE})\s+"
            rf"(?:the|a|an|my)?\s*(?P<loc>[a-z0-9 _-]{{2,30}})[.!]*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_loc:
            return SentenceRecord(
                agent=None,
                action=m_loc.group("verb").lower(),
                object=_strip_det(m_loc.group("obj")),
                location=_strip_det(m_loc.group("loc")),
                preposition=m_loc.group("prep").strip().lower(),
                negated=negated,
                source_type="question" if is_q else "fact",
                raw=text,
                parser_backend="structural",
            )

        # 3. SVO action clause: "<Agent> <action> <Object>"
        m_svo = re.match(
            r"^(?P<agent>(?:the|a|an|my)\s+[a-z0-9 _-]{2,25}?|[A-Z][a-z]+|he|she|they|i)\s+"
            r"(?P<verb>[a-z]{2,20})\s+"
            r"(?P<obj>(?:the|a|an|my)\s+[a-z0-9 _-]{2,25}?|[A-Z][a-z]+|it|them)[.!]*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_svo:
            ag = _strip_det(m_svo.group("agent"))
            vb = m_svo.group("verb").lower()
            ob = _strip_det(m_svo.group("obj"))
            if vb not in ("is", "are", "was", "were"):
                stype = _REPORT_SOURCE.get(vb, "fact")
                if ag and ag.lower() == "i" and "myself" in low:
                    stype = "first_hand"
                return SentenceRecord(
                    agent=ag,
                    action=vb,
                    object=ob,
                    location=None,
                    preposition=None,
                    negated=negated,
                    source_type="question" if is_q else stype,
                    raw=text,
                    parser_backend="structural",
                )

        # 4. Intransitive or copula+adjective clause: "<Agent> <verb> [adj]" (e.g. "He smiled.", "He was embarrassed.")
        m_intrans = re.match(
            r"^(?P<agent>(?:the|a|an|my)\s+[a-z0-9 _-]{2,25}?|[A-Z][a-z]+|he|she|they|i)\s+"
            r"(?P<verb>is|are|was|were|[a-z]{2,20})(?:\s+(?P<pred>[a-z]{2,25}))?[.!]*$",
            text,
            flags=re.IGNORECASE,
        )
        if m_intrans:
            ag = _strip_det(m_intrans.group("agent"))
            vb = m_intrans.group("verb").lower()
            return SentenceRecord(
                agent=ag,
                action=vb,
                object=None,
                location=None,
                preposition=None,
                negated=negated,
                source_type="question" if is_q else "fact",
                raw=text,
                parser_backend="structural",
            )

        return None


_DEFAULT_PARSER = SentenceParser()


def parse_sentences(text: str) -> List[SentenceRecord]:
    """Convenience helper using the module-level SentenceParser."""
    return _DEFAULT_PARSER.parse_text(text)
