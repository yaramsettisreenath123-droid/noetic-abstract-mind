"""Agent belief tracking for object locations (false-belief reasoning).

A false-belief question asks for two different things at once: where an
object *actually* is, and where an agent *believes* it is.  Those differ
whenever one agent moved the object without another agent seeing it.

Nothing here is keyed to a particular story.  Events ("Sarah put a book in a
drawer", "Rachel moved the book into a box", "Sarah left the room") and
questions ("Where will Sarah look for the book, and where is the book
actually?") are parsed from the text, and the handler declines -- returns
None -- whenever the text does not supply both an event it can track and a
question it can answer, so other handlers keep their turn.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from ..language.word_meaning import location_prep_pattern, normalize_messy_text, prepositions_compatible
from .situation_parse import (
    DETERMINERS as _DETERMINERS,
    PRONOUN_OBJECTS as _PRONOUN_OBJECTS,
    parse_situation,
    strip_determiner as _strip_determiner,
)

# An agent is a proper noun or a personal pronoun.  Matching stays case
# sensitive on purpose: without that, a lowercase word sitting in front of a
# movement verb ("...and moved the book into a box") would be taken for the
# actor.  Everything that legitimately varies in case (verbs, articles,
# question words) is wrapped in a scoped (?i:...) group instead.
_AGENT = (
    r"(?P<agent>[Mm]y\s+(?:brother|sister|father|mother|mom|dad|friend|son|daughter|wife|husband|partner|roommate)"
    r"|(?:[Aa]n?|[Tt]he|[Aa]nother)\s+(?:first\s+|second\s+)?(?!(?:key|ball|book|box|coin|cup|bag|drawer|cabinet|locker|room|table|is|was|are|were|in|on|at|to|from|into|inside)\b)[a-z][a-z0-9_-]{2,20}"
    r"|[A-Z][a-z]+(?:'[A-Za-z]+)?|I|[Hh]e|[Ss]he|[Tt]hey)"
)

# Articles and possessives belong to the phrase but not to the name of the
# thing itself: "the book" and "her charger" are tracked as "book" and
# "charger".
_DET = r"(?:(?i:the|a|an|his|her|their|my|its)\s+)?"

# A noun phrase cannot itself be a bare article, which is what stops
# "Sarah left the room" from parsing as object="the", location="room".
_NOUN = (
    r"(?!(?i:the|a|an|his|her|their|my|its|in|into|inside|to|on|at|under|behind|beside|near|from)\b)"
    r"[A-Za-z][A-Za-z0-9_-]*"
    r"(?:\s+(?!(?i:in|into|inside|to|on|at|under|behind|beside|near|from|by|is|was|are|were|and|leaves|left|back|then|so|while|when|before|after)\b)[A-Za-z0-9][A-Za-z0-9_-]*)?"
)

_VERB = (
    r"(?:(?i:secretly|quietly|later)\s+)?(?P<verb>(?i:put|puts|placed|places|place|moved|moves|move|took|takes|"
    r"take|left|leaves|leave|sets?|stored|stores|store|hid|hides|hide|stuck|sticks|brought|brings|"
    r"tossed|toss|dropped|drops|drop|slipped|slips|slip|shoved|shove|tucked|tuck|"
    r"shifted|shifts|shift|relocated|relocates|relocate|transferred|transfers|transfer|slid|slides|slide|carried|carries|carry|stowed|stows|stow|deposited|deposits|deposit))"
)

_PREP = rf"(?P<prep>(?:(?i:back\s+)?{location_prep_pattern()}))"

# Display forms keep the user's preposition whenever it reads naturally.
_PREP_DISPLAY = {"into": "in", "onto": "on", "to": "in"}

_MOVE_RE = re.compile(
    rf"\b{_AGENT}\s+{_VERB}\s+"
    rf"{_DET}(?P<object>{_NOUN})\s+"
    rf"{_PREP}\s+"
    rf"{_DET}(?P<location>{_NOUN})"
)

# An agent who leaves stops being a witness to anything that happens after,
# which is what makes "Sarah left the room" part of the story rather than
# background colour.
_ABSENCE_RE = re.compile(
    rf"\b{_AGENT}\s+(?i:left|leaves|departed|walked\s+out|stepped\s+out|steps\s+out|went\s+out|go\s+out|went\s+to|goes\s+to)"
    r"(?:\s+(?i:(?:for\s+[a-z]{2,20}|(?:the\s+)?(?:room|house|building|area|kitchen|store|office|market|school|class))))?(?=\s*[.!?,;]|\s|$)"
)

# "Where will Sarah most likely look first for her charger?"
# "Where does Sarah think the red book is?"
# "What does Amy believe?"
_LOOK_RE = re.compile(
    r"\b(?i:where)\s+(?:(?i:will|would|should|shall|does|do|did)\s+)?"
    + _AGENT
    + r"(?:\s+(?i:most\s+likely|probably|first))?"
    r"\s+(?:(?i:look|search|check|inspect)(?:\s+(?i:first))?(?:\s+(?i:for)\s+" + _DET + r"(?P<object>" + _NOUN + r"))?|"
    r"(?i:expect)\s+(?:\s*(?i:for)\s+)?" + _DET + r"(?P<expect_obj>" + _NOUN + r")(?:\s+(?i:to\s+be))?|"
    r"(?i:think|believe|expect)\s+(?:" + _DET + r"(?P<think_obj>" + _NOUN + r")|(?P<think_pron>it|them))\s+(?i:is|are|to\s+be))"
    r"|\b(?i:what)\s+(?i:does|do|did)\s+(?P<believe_agent>[A-Z][a-z]+(?:'[A-Za-z]+)?|[Hh]e|[Ss]he|[Tt]hey)\s+(?i:believe|think)(?:\s+(?i:about)\s+" + _DET + r"(?P<believe_obj>" + _NOUN + r")(?:'s)?\s+(?i:location))?\b"
)

_PASSIVE_MOVE_RE = re.compile(
    rf"^(?:(?i:(?:unknown|unbeknownst)\s+to\s+(?:them|him|her|[A-Za-z]+),?\s+))?{_DET}(?P<object>{_NOUN})\s+(?i:is|was)\s+(?P<verb>(?i:put|placed|moved|stored|hidden|taken|stowed|shifted|relocated|transferred|carried|deposited|tucked|left|set))\s+{_PREP}\s+{_DET}(?P<location>{_NOUN})"
)
_STATIC_LOC_RE = re.compile(
    rf"\b{_DET}(?P<object>{_NOUN})\s+(?i:is|was|are|were)\s+{_PREP}\s+{_DET}(?P<location>{_NOUN})"
)

# "Where is the ball?" / "Where is the book actually?"
_ACTUAL_RE = re.compile(
    r"\b(?i:where)\s+(?i:is|are|should)\s+"
    r"(?P<object>[A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*){0,2})"
    r"(?:\s+(?i:be|actually|now|currently|located|placed|stored|kept|relative\s+to\s+[^?]+))*\s*(?:\?|$)"
    r"|\b(?i:where)\s+(?i:does|did)\s+(?P<live_agent>[A-Z][a-z]+)\s+(?i:live)\b"
)

_PRONOUN_AGENTS = {"he", "she", "they"}
_PRONOUN_OBJECTS = {"it", "them", "this", "that", "there", "they"}
_DETERMINERS = ("the ", "a ", "an ", "his ", "her ", "their ", "my ", "its ")
# Words that can trail the object in a question without being part of it.
_TRAILING_QUESTION_WORDS = ("actually", "now", "currently", "first", "then", "really", "located", "placed", "stored", "kept")

# How an agent's own action reads back in English.
_ACTION_PHRASE = {
    "put": "put it there",
    "puts": "put it there",
    "placed": "put it there",
    "places": "put it there",
    "place": "put it there",
    "moved": "moved it there",
    "moves": "moved it there",
    "move": "moved it there",
    "left": "left it there",
    "took": "took it there",
    "takes": "took it there",
    "take": "took it there",
    "set": "put it there",
    "sets": "put it there",
    "stored": "stored it there",
    "stores": "stored it there",
    "store": "stored it there",
    "hid": "hid it there",
    "hides": "hid it there",
}


def _strip_determiner(phrase: str) -> str:
    """Drop leading articles/possessives: \"the book\" -> \"book\"."""
    cleaned = str(phrase or "").strip().lower()
    changed = True
    while changed:
        changed = False
        for determiner in _DETERMINERS:
            if cleaned.startswith(determiner):
                cleaned = cleaned[len(determiner):]
                changed = True
    return cleaned


def _clean_object(phrase: Optional[str]) -> Optional[str]:
    """Normalise an object mention from a question."""
    if not phrase:
        return None
    words = str(phrase).split()
    while words and words[-1].lower() in _TRAILING_QUESTION_WORDS:
        words.pop()
    if not words:
        return None
    return _strip_determiner(" ".join(words))


def _prep_display(prep: Optional[str]) -> str:
    """Preposition for reporting where something now is."""
    cleaned = re.sub(r"^back\s+", "", str(prep or "").strip().lower())
    return _PREP_DISPLAY.get(cleaned, cleaned or "in")


def _resolve_agent(name: Optional[str], last_agent: Optional[str]) -> Optional[str]:
    """Resolve a pronoun against the last actor; keep a name as written."""
    if not name:
        return None
    if name.lower() in _PRONOUN_AGENTS:
        return last_agent
    return name


def _match_belief_agent(agent: str, beliefs: Dict[str, Dict[str, str]]) -> Optional[str]:
    """Match an agent reference across determiner variations ('A technician' vs 'the technician')."""
    if agent in beliefs:
        return agent
    low_ag = re.sub(r"^(?:a|an|the)\s+", "", agent.strip(), flags=re.IGNORECASE).lower()
    for key in beliefs:
        key_low = re.sub(r"^(?:a|an|the)\s+", "", key.strip(), flags=re.IGNORECASE).lower()
        if key_low == low_ag:
            return key
    return None


def _canonical_entity(name: Optional[str], known: Dict[str, str]) -> Optional[str]:
    """Unify short noun references like 'book' with existing 'red book'."""
    if not name:
        return None
    if name in known:
        return name
    matches = [k for k in known if k.endswith(f" {name}")]
    if len(matches) == 1:
        return matches[0]
    return name
def _resolve_object(name: Optional[str], last_object: Optional[str]) -> Optional[str]:
    """Resolve a pronoun against the last moved object; normalise the rest."""
    if not name:
        return None
    if name.lower() in _PRONOUN_OBJECTS:
        return last_object
    return _strip_determiner(name)


def _events(text: str) -> Tuple[
    Dict[str, str],
    Dict[str, Dict[str, str]],
    List[Dict[str, object]],
    List[Tuple[int, str]],
    Optional[str],
    Optional[str],
]:
    """Walk the text once and record where things are and who knows what.

    Returns (actual locations, per-agent beliefs, move history, absence
    events, last actor, last object).
    """
    actual: Dict[str, str] = {}
    beliefs: Dict[str, Dict[str, str]] = {}
    moves: List[Dict[str, object]] = []
    absences: List[Tuple[int, str]] = []
    last_agent: Optional[str] = None
    last_object: Optional[str] = None

    # Normalize telegraphic/lowercase actor + missing 'to' ("ravi put ball in basket then he go out. anil move it box. where ravi look?")
    norm_text = re.sub(
        r"(^|[.!?]\s+|\bthen\s+)([a-z]{2,15})(?=\s+(?:put|puts|placed|places|move|moves|moved|took|takes|hid|hides|left|leaves|look|looks)\b)",
        lambda m: m.group(1) + m.group(2).title(),
        text,
    )
    norm_text = re.sub(
        r"\b(where)\s+([a-z]{2,15})\s+(look)\b",
        lambda m: f"{m.group(1)} {m.group(2).title()} {m.group(3)}",
        norm_text,
        flags=re.IGNORECASE,
    )
    norm_text = re.sub(
        r"\b(move|moves|moved|put|puts)\s+(it|them)\s+(?!(?:in|into|inside|to|on|onto|at|under|from)\b)([a-z][a-z0-9_-]+)\b",
        r"\1 \2 to \3",
        norm_text,
        flags=re.IGNORECASE,
    )

    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+|(?=\bthen\s+(?:he|she|they)\b)", norm_text)
        if part.strip()
    ]
    for index, sentence in enumerate(sentences):
        # Seed last_object from possession statements ("Kiran has a bike.")
        # so a following pronoun move ("Kiran carried it to the garage.") resolves cleanly.
        m_own_obj = re.match(rf"^{_AGENT}\s+(?i:has|have|had|owns?|owned|got|bought|holds?)\s+{_DET}(?P<own_obj>[a-z][a-z0-9_-]{{1,25}})[.!]*$", sentence.strip())
        if m_own_obj and m_own_obj.group("own_obj").lower() not in _PRONOUN_OBJECTS:
            last_object = _strip_determiner(m_own_obj.group("own_obj"))
        s_clean_temp = re.sub(
            r"^(?:(?:later|then|now|eventually|afterwards|subsequently|if|actually|maybe|wait(?:\s+no)?)\s*,?\s+)+",
            "",
            sentence.strip(),
            flags=re.IGNORECASE,
        )
        s_clean_temp = re.sub(
            r"^(?:i\s+(?:thought|think|believe|guess|recall|remember)(?:\s+that)?)\s+",
            "",
            s_clean_temp,
            flags=re.IGNORECASE,
        )

        absence = _ABSENCE_RE.search(sentence) if not _MOVE_RE.search(sentence) else None
        if absence is None and _MOVE_RE.search(sentence):
            m_comp_abs = re.match(rf"^{_AGENT}\b.*?\band\s+(?i:walks?|steps?|goes?|went|leaves?|left)\s+(?i:outside|out|away)\b", sentence)
            if m_comp_abs:
                comp_ag = _resolve_agent(m_comp_abs.group("agent"), last_agent)
                if comp_ag:
                    absences.append((index, comp_ag))
        if absence:
            agent = _resolve_agent(absence.group("agent"), last_agent)
            if agent:
                last_agent = agent
                absences.append((index, agent))
                # An agent present up to their departure knows the current
                # object locations before they left.
                for k, v in actual.items():
                    beliefs.setdefault(agent, {}).setdefault(k, v)

        # Observation clauses ("A robot observes a key inside a drawer") record both actual state and observer's belief.
        m_obs = re.match(
            rf"^(?:(?i:later|then)\s+)?{_AGENT}\s+(?i:observes?|observed|sees?|saw|finds?|found|spots?|spotted|notices?|noticed)\s+{_DET}(?P<object>{_NOUN})\s+{_PREP}\s+{_DET}(?P<location>{_NOUN})[.!]*$",
            s_clean_temp,
        )
        if m_obs:
            o_ag = _resolve_agent(m_obs.group("agent"), last_agent)
            o_obj = _canonical_entity(_resolve_object(m_obs.group("object"), last_object), actual)
            o_loc = _canonical_entity(_strip_determiner(m_obs.group("location")), actual) or m_obs.group("location").lower()
            if o_ag and o_obj and o_loc:
                actual[o_obj] = o_loc
                beliefs.setdefault(o_ag, {})[o_obj] = o_loc
                last_agent = o_ag
                last_object = o_obj

        # Trailing absence clause inside a move sentence ("... while the first robot is absent")
        m_while_abs = re.search(rf"\bwhile\s+{_AGENT}\s+(?i:is|was)\s+(?i:absent|away|out|gone)\b", sentence)
        if m_while_abs:
            w_ag = _resolve_agent(m_while_abs.group("agent"), last_agent)
            if w_ag:
                # Map ordinal back-references like "the first robot" -> existing agent of role "robot"
                m_ord = re.match(r"^(?:the\s+)?(?:first|initial|original)\s+([a-z]+)$", w_ag, re.IGNORECASE)
                if m_ord:
                    role_w = m_ord.group(1).lower()
                    matched_existing = next((ag for ag in beliefs if role_w in ag.lower().split()), None)
                    if matched_existing:
                        w_ag = matched_existing
                absences.append((index, w_ag))

        init_loc = re.match(
            rf"^(?:the\s+|a\s+|an\s+|my\s+)?([a-z0-9 _-]{{2,25}}?)\s+(?:(?:is|are|was|were)\s+(?:parked\s+|located\s+)?({location_prep_pattern()}|outside)|lives\s+(in|at))\s+(?:the\s+|a\s+|an\s+|my\s+)?([a-z0-9 _-]{{2,30}}?)[.!]*$",
            s_clean_temp,
            flags=re.IGNORECASE,
        )
        if not init_loc:
            # Handle "The car is parked outside."
            parked_m = re.match(
                r"^(?:the\s+|a\s+|an\s+)?([a-z0-9 _-]{2,25}?)\s+is\s+(?:parked|located)\s+(outside|inside)[.!]*$",
                s_clean_temp,
                flags=re.IGNORECASE,
            )
            if parked_m:
                i_obj = _resolve_object(parked_m.group(1), None)
                i_loc = parked_m.group(2).strip().lower()
                if i_obj and i_loc and i_obj not in actual:
                    actual[i_obj] = i_loc
                    last_object = i_obj
        if init_loc and not _ABSENCE_RE.search(sentence) and not _PASSIVE_MOVE_RE.match(s_clean_temp) and not re.search(r"\b(?:says?|said|thinks?|thought|believes?|remembers?)\b", init_loc.group(1), flags=re.IGNORECASE):
            i_obj = _resolve_object(init_loc.group(1), None)
            i_loc = init_loc.group(4).strip().lower()
            if i_obj and i_loc and i_obj not in actual:
                actual[i_obj] = i_loc
                last_object = i_obj

        # Intransitive agent/entity relocation: "John moved to Mumbai." / "John arrived in Mumbai."
        intrans_m = re.match(
            rf"^{_AGENT}\s+(?i:moved|relocated|arrived)\s+(?i:to|into|in|at)\s+{_DET}(?P<location>{_NOUN})[.!]*$",
            s_clean_temp,
        )
        if intrans_m:
            ag = intrans_m.group("agent")
            loc = intrans_m.group("location").lower()
            prev = actual.get(ag.lower())
            actual[ag.lower()] = loc
            beliefs.setdefault(ag, {})[ag.lower()] = loc
            moves.append({"object": ag.lower(), "agent": ag, "from": prev, "to": loc, "prep": "in", "sentence": index, "verb": "moved"})
            last_agent = ag
            last_object = ag.lower()

        # Handle standalone "I brought it inside." / "Wait no, I brought it inside."
        if re.search(rf"\b{_AGENT}\s+(?i:brought|took|carried|moved|put)\s+(?i:it|them)\s+(inside|outside|home|upstairs|downstairs)\b", s_clean_temp):
            m_st = re.search(rf"\b{_AGENT}\s+(?P<st_verb>(?i:brought|took|carried|moved|put))\s+(?i:it|them)\s+(?P<st_loc>inside|outside|home|upstairs|downstairs)\b", s_clean_temp)
            if m_st and last_object:
                st_ag = _resolve_agent(m_st.group("agent"), last_agent)
                st_loc = m_st.group("st_loc").lower()
                prev = actual.get(last_object)
                actual[last_object] = st_loc
                if st_ag:
                    beliefs.setdefault(st_ag, {})[last_object] = st_loc
                    last_agent = st_ag
                moves.append({"object": last_object, "agent": st_ag or "Someone", "from": prev, "to": st_loc, "prep": "in", "sentence": index, "verb": m_st.group("st_verb").lower()})

        # Handle "John removes the red book from the blue box and places it in a backpack"
        # and "John removes the book and puts it into a backpack"
        # and "Mary takes the backpack out of the closet and puts it in a car"
        rem_compound = re.search(
            rf"\b(?P<rem_ag>{_AGENT})\s+(?i:removes?|took|takes)\s+{_DET}(?P<rem_obj>{_NOUN})(?:\s+(?i:from|out\s+of)\s+{_DET}(?P<rem_loc>{_NOUN}))?\s+(?i:and)\s+(?P<act2>{_VERB})\s+(?i:it|them)\b",
            sentence,
        )
        if rem_compound:
            rem_obj_c = _canonical_entity(_resolve_object(rem_compound.group("rem_obj"), None), actual)
            rem_loc_raw = rem_compound.group("rem_loc")
            rem_loc_c = _canonical_entity(_strip_determiner(rem_loc_raw), actual) if rem_loc_raw else None
            if rem_obj_c and rem_loc_c and rem_obj_c not in actual:
                actual[rem_obj_c] = rem_loc_c
        norm_sent = re.sub(
            rf"\b({_AGENT})\s+(?i:removes?|took|takes)\s+{_DET}(?P<rem_obj>{_NOUN})(?:\s+(?i:from|out\s+of)\s+{_DET}{_NOUN})?\s+(?i:and)\s+(?P<act2>{_VERB})\s+(?i:it|them)\b",
            r"\1 \g<act2> \g<rem_obj>",
            s_clean_temp,
        )
        # Also handle passive compound: "If the red box is removed from the drawer and placed on a shelf"
        norm_sent = re.sub(
            rf"(?:(?i:if)\s+)?({_DET}(?P<p_obj>{_NOUN}))\s+(?i:is|was)\s+(?i:removed|taken|moved)(?:\s+(?i:from|out\s+of)\s+{_DET}{_NOUN})?\s+(?i:and)\s+(?P<p_act2>(?i:put|placed|moved|stored|taken))\s+(?={_PREP}\b)",
            r"\1 is \g<p_act2> ",
            norm_sent,
        )
        # Also handle "Mike moves the key from the cabinet to a backpack"
        norm_sent = re.sub(
            rf"\b({_AGENT}\s+{_VERB}\s+{_DET}{_NOUN})\s+(?i:from|out\s+of)\s+{_DET}{_NOUN}\s+(?={_PREP}\b)",
            r"\1 ",
            norm_sent,
        )

        _p_norm_str = re.sub(r"^(?:later|then|now|eventually|afterwards|subsequently|if)\s*,?\s+", "", norm_sent.strip(), flags=re.IGNORECASE)
        p_match = _PASSIVE_MOVE_RE.match(_p_norm_str)
        if p_match:
            p_obj = _canonical_entity(_resolve_object(p_match.group("object"), last_object), actual)
            p_loc = p_match.group("location").lower()
            if p_obj and p_loc:
                previous = actual.get(p_obj)
                actual[p_obj] = p_loc
                moves.append(
                    {
                        "object": p_obj,
                        "agent": last_agent or "Someone",
                        "from": previous,
                        "to": p_loc,
                        "prep": (p_match.group("prep") or "in").lower(),
                        "sentence": index,
                        "verb": (p_match.group("verb") or "").lower(),
                    }
                )
                # Follow chained passive clauses on the same subject:
                # "The sample was stored in Storage C, later shifted to Laboratory B, and finally relocated to Laboratory A."
                _tail_s = _p_norm_str[p_match.end():]
                for _cm in re.finditer(
                    rf"(?:,\s*(?:and\s+)?|\s+and\s+)(?:(?i:later|then|subsequently|afterwards|eventually|finally)\s+)?{_VERB}\s+{_PREP}\s+{_DET}(?P<location>{_NOUN})",
                    _tail_s,
                ):
                    _c_loc = (_cm.group("location") or "").lower().strip()
                    if _c_loc and _c_loc != actual.get(p_obj):
                        _c_prev = actual.get(p_obj)
                        actual[p_obj] = _c_loc
                        moves.append(
                            {
                                "object": p_obj,
                                "agent": last_agent or "Someone",
                                "from": _c_prev,
                                "to": _c_loc,
                                "prep": (_cm.group("prep") or "in").lower(),
                                "sentence": index,
                                "verb": (_cm.group("verb") or "").lower(),
                            }
                        )
                last_object = p_obj

        # Handle initial belief statements: "A person believes the chocolate is in the fridge."
        believes_m = re.match(
            rf"^(?P<believer>(?:(?:A|An|The)\s+[a-z]{{2,20}}|{_AGENT}))\s+(?i:believes?|thinks?|assumes?)\s+(?:that\s+)?"
            rf"{_DET}(?P<object>{_NOUN})\s+(?i:is|was)\s+{_PREP}\s+{_DET}(?P<location>{_NOUN})",
            s_clean_temp,
        )
        if believes_m:
            b_ag = _strip_determiner(believes_m.group("believer")).title() if believes_m.group("believer").lower().startswith(("a ", "an ", "the ")) else _resolve_agent(believes_m.group("believer"), last_agent)
            b_obj = _canonical_entity(_strip_determiner(believes_m.group("object")), actual) or believes_m.group("object").lower()
            b_loc = _canonical_entity(_strip_determiner(believes_m.group("location")), actual) or believes_m.group("location").lower()
            if b_ag and b_obj and b_loc:
                beliefs.setdefault(b_ag, {})[b_obj] = b_loc
                actual.setdefault(b_obj, b_loc)
                last_agent = b_ag
                last_object = b_obj

        # Handle initial object location: "A coin starts in a drawer." / "A book begins on a desk."
        m_start_loc = re.match(
            rf"^(?P<obj>{_DET}{_NOUN})\s+(?i:starts?|begins?|began|started)\s+{_PREP}\s+{_DET}(?P<loc>{_NOUN})(?=\s*[.,;!?\n]|$)",
            s_clean_temp,
        )
        if m_start_loc:
            s_obj = _canonical_entity(_strip_determiner(m_start_loc.group("obj")), actual) or _strip_determiner(m_start_loc.group("obj")).lower()
            s_loc = _canonical_entity(_strip_determiner(m_start_loc.group("loc")), actual) or m_start_loc.group("loc").lower()
            if s_obj and s_loc:
                actual[s_obj] = s_loc
                last_object = s_obj

        # Handle "while <Agent> isn't watching / sleeps / is away / is outside" or "without <Agent> observing/seeing"
        m_while_abs = re.search(
            r"\b(?i:while)\s+(?P<w_ag>[A-Z][a-z]+|[Hh]e|[Ss]he|[Tt]hey)\s+(?:isn't\s+watching|is\s+not\s+watching|sleeps?|is\s+sleeping|is\s+(?:away|outside|absent))\b",
            s_clean_temp,
        )
        if not m_while_abs:
            m_while_abs = re.search(
                r"\b(?i:without)\s+(?:"
                r"(?i:telling|informing|notifying)\s+(?P<w_ag1>(?:[Mm]y\s+(?:brother|sister|father|mother|friend)|[A-Z][a-z]+|[Hh]im|[Hh]er|[Tt]hem))"
                r"|(?P<w_ag2>(?:the\s+)?(?:first\s+|second\s+)?[a-z]{3,20}|[A-Z][a-z]+)\s+(?i:observing|seeing|watching|knowing)"
                r")\b",
                s_clean_temp,
            )
        if m_while_abs:
            gd_w = m_while_abs.groupdict()
            raw_w_ag = (gd_w.get("w_ag") or gd_w.get("w_ag1") or gd_w.get("w_ag2") or "").strip()
            w_ag = _resolve_agent(raw_w_ag, last_agent)
            if not w_ag or w_ag.lower() in {"the", "first", "second", "him", "her", "them"}:
                # Match existing agent in beliefs (e.g. "the first robot" -> "A robot", or pronoun)
                if raw_w_ag.lower() in {"him", "her", "them"} and beliefs:
                    w_ag = next(iter(beliefs.keys()))
                else:
                    w_ag = next((ag for ag in beliefs if raw_w_ag.lower().split()[-1] in ag.lower()), None)
            if w_ag:
                absences.append((w_ag, index))
                if last_object and last_object in actual and w_ag not in beliefs:
                    beliefs.setdefault(w_ag, {})[last_object] = actual[last_object]
        # Strip unobserved-move modifiers ("secretly", "without telling X", "without knowing/seeing")
        # so _MOVE_RE parses the underlying move cleanly regardless of adverb placement.
        norm_sent = re.sub(
            r"\b(?i:without\s+(?:telling|informing|notifying)\s+(?:[Mm]y\s+[a-z]+|[A-Z][a-z]+|[Hh]im|[Hh]er|[Tt]hem)|without\s+(?:[A-Za-z]+\s+)?(?:observing|seeing|watching|knowing)|secretly|quietly)\b,?\s*",
            "",
            norm_sent,
        ).strip()

        # Handle "Leo sees a coin in a cup." -> Leo knows initial location
        m_sees_loc = re.match(
            rf"^(?P<w_ag>{_AGENT})\s+(?i:sees|saw)\s+{_DET}(?P<obj>{_NOUN})\s+{_PREP}\s+{_DET}(?P<loc>{_NOUN})(?=\s*[.,;!?\n]|$)",
            s_clean_temp,
        )
        if m_sees_loc:
            w_ag = _resolve_agent(m_sees_loc.group("w_ag"), last_agent)
            s_obj = _canonical_entity(_strip_determiner(m_sees_loc.group("obj")), actual) or m_sees_loc.group("obj").lower()
            s_loc = _canonical_entity(_strip_determiner(m_sees_loc.group("loc")), actual) or m_sees_loc.group("loc").lower()
            if w_ag and s_obj and s_loc:
                actual.setdefault(s_obj, s_loc)
                beliefs.setdefault(w_ag, {})[s_obj] = s_loc
                last_agent = w_ag
                last_object = s_obj

        # Handle "Liam hears from Ava that the ball is now in the cabinet."
        m_hears = re.match(
            rf"^(?P<listener>{_AGENT})\s+(?i:hears|heard)\s+from\s+(?P<speaker>[A-Z][a-z]+)\s+that\s+"
            rf"{_DET}(?P<obj>{_NOUN})\s+(?i:is|was)\s+(?:(?i:now|currently)\s+)?{_PREP}\s+{_DET}(?P<loc>{_NOUN})(?=\s*[.,;!?\n]|$)",
            s_clean_temp,
        )
        if m_hears:
            l_ag = _resolve_agent(m_hears.group("listener"), last_agent)
            h_obj = _canonical_entity(_strip_determiner(m_hears.group("obj")), actual) or m_hears.group("obj").lower()
            h_loc = _canonical_entity(_strip_determiner(m_hears.group("loc")), actual) or m_hears.group("loc").lower()
            if l_ag and h_obj and h_loc:
                actual[h_obj] = h_loc
                beliefs.setdefault(l_ag, {})[h_obj] = h_loc
                last_agent = l_ag
                last_object = h_obj

        # Handle "Ben is later informed." / "Later Arjun tells Maya what he did."
        m_passive_inf = re.match(r"^(?P<listener>[A-Z][a-z]+)\s+(?i:is|was)\s+(?:(?i:later)\s+)?(?i:informed|told|notified)\b", s_clean_temp)
        if m_passive_inf and last_object and last_object in actual:
            beliefs.setdefault(m_passive_inf.group("listener"), {})[last_object] = actual[last_object]
        m_tells_what = re.match(
            r"^(?:(?i:later|then)\s+)?(?P<speaker>[A-Z][a-z]+)\s+(?i:tells|told)\s+(?P<listener>[A-Z][a-z]+)(?:\s+what\s+(?:he|she|they)\s+did)?\s*[.!]*$",
            s_clean_temp,
        )
        if m_tells_what and last_object and last_object in actual:
            beliefs.setdefault(m_tells_what.group("listener"), {})[last_object] = actual[last_object]

        # Handle witness observation: "Sita sees Anil move the ball to the box."
        witness_m = re.match(rf"^(?P<witness>{_AGENT})\s+(?i:sees|saw|watches|watched|notices|noticed)\s+(?P<rest>.+)$", s_clean_temp)
        witness_agent = None
        if witness_m:
            witness_agent = _resolve_agent(witness_m.group("witness"), last_agent)
            s_clean_temp = witness_m.group("rest").strip()
            norm_sent = s_clean_temp

        # Handle communication updates: "Leo tells Maya that he moved the coin to the drawer."
        tell_m = re.match(
            r"^(?P<speaker>[A-Za-z][A-Za-z0-9_-]{1,25})\s+(?i:tells|told|informs|informed|notifies|notified|reminds|reminded)\s+"
            r"(?P<listener>[A-Za-z][A-Za-z0-9_-]{1,25})\s+(?:that\s+)?(?P<rest>.+)$",
            s_clean_temp,
        )
        told_listener = None
        if tell_m:
            told_listener = _resolve_agent(tell_m.group("listener"), last_agent)
            speaker_agent = _resolve_agent(tell_m.group("speaker"), last_agent)
            rest_txt = re.sub(r"^(?:he|she|they)\b", speaker_agent or "someone", tell_m.group("rest").strip(), flags=re.IGNORECASE)
            s_clean_temp = rest_txt
            norm_sent = rest_txt
            if witness_agent is None:
                witness_agent = told_listener
            # Also handle static location claims inside "tells X that the coin is in the drawer"
            if not _MOVE_RE.search(norm_sent):
                for _im in _STATIC_LOC_RE.finditer(norm_sent):
                    _iobj = _canonical_entity(_resolve_object(_im.group("object"), last_object), actual)
                    _iloc = _canonical_entity(_strip_determiner(_im.group("location")), actual) or _im.group("location").lower()
                    if told_listener and _iobj and _iloc:
                        beliefs.setdefault(told_listener, {})[_iobj] = _iloc

        # Expand elliptical sequential moves ("Then to his bag." / "Then into a backpack." / "into a backpack.")
        m_ellip = re.match(
            rf"^(?:(?i:and\s+)?(?i:then|next|later|afterwards|subsequently),?\s+)?{_PREP}\s+{_DET}(?P<location>{_NOUN})[.!]*$",
            norm_sent.strip(),
        )
        if m_ellip and last_object:
            ellip_ag = last_agent or "Someone"
            ellip_prep = (m_ellip.group("prep") or "in").lower()
            ellip_loc = m_ellip.group("location").strip()
            norm_sent = f"{ellip_ag} moves {last_object} {ellip_prep} {ellip_loc}"

        for match in _MOVE_RE.finditer(norm_sent):
            agent = _resolve_agent(match.group("agent"), last_agent)
            obj = _canonical_entity(_resolve_object(match.group("object"), last_object), actual)
            location = _canonical_entity(_strip_determiner(match.group("location")), actual) or match.group("location").lower()
            if not agent or not obj or not location:
                continue
            previous = actual.get(obj)
            # If the actor moves a container, they also observe what is currently inside it.
            for contained_obj, container_loc in list(actual.items()):
                if container_loc == obj:
                    beliefs.setdefault(agent, {})[contained_obj] = obj
            actual[obj] = location
            # Only the actor (and any explicit witness) learns the new location.
            beliefs.setdefault(agent, {})[obj] = location
            if witness_agent:
                beliefs.setdefault(witness_agent, {})[obj] = location
            moves.append(
                {
                    "object": obj,
                    "agent": agent,
                    "from": previous,
                    "to": location,
                    "prep": (match.group("prep") or "in").lower(),
                    "sentence": index,
                    "verb": (match.group("verb") or "").lower(),
                }
            )
            last_agent = agent
            last_object = obj

        for p_match in _PASSIVE_MOVE_RE.finditer(norm_sent):
            p_obj = _canonical_entity(_resolve_object(p_match.group("object"), last_object), actual)
            p_loc = _canonical_entity(_strip_determiner(p_match.group("location")), actual) or p_match.group("location").lower()
            if not p_obj or not p_loc:
                continue
            p_prev = actual.get(p_obj)
            actual[p_obj] = p_loc
            moves.append(
                {
                    "object": p_obj,
                    "agent": None,
                    "from": p_prev,
                    "to": p_loc,
                    "prep": (p_match.group("prep") or "in").lower(),
                    "sentence": index,
                    "verb": (p_match.group("verb") or "moved").lower(),
                }
            )
            last_object = p_obj
            tail = norm_sent[p_match.end():]
            for m_then in re.finditer(rf",\s*then\s+{_PREP}\s+{_DET}(?P<loc>{_NOUN})", tail):
                t_loc = _canonical_entity(_strip_determiner(m_then.group("loc")), actual) or m_then.group("loc").lower()
                if t_loc:
                    t_prev = actual.get(p_obj)
                    actual[p_obj] = t_loc
                    moves.append(
                        {
                            "object": p_obj,
                            "agent": None,
                            "from": t_prev,
                            "to": t_loc,
                            "prep": (m_then.group("prep") or "in").lower(),
                            "sentence": index,
                            "verb": "moved",
                        }
                    )

    return actual, beliefs, moves, absences, last_agent, last_object


def solve_false_belief(text: str, mind: Any = None) -> Optional[str]:
    """Answer a where-is-it / where-will-X-look question strictly under Core authority."""
    from ..cognitive_architecture import ensure_core_cycle

    if mind is None or not ensure_core_cycle(mind, "FalseBeliefSolver", "solve_false_belief"):
        return None
    clean = str(text or "").strip()
    low_clean = clean.lower()
    if not clean:
        return None
    raw_lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if len(raw_lines) >= 3 and sum(1 for ln in raw_lines if ln.rstrip().endswith("?")) == len(raw_lines):
        return None
    clean = normalize_messy_text(clean)
    low_clean = clean.lower()
    if len(re.findall(r"(?:^|\s)\d+[.)]\s+", clean)) >= 2 and len(re.findall(r"\?", clean)) >= 2:
        return None
    if (
        (
            re.search(r"\b(?:at|before)\s+(?:noon|\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", low_clean)
            or len(re.findall(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low_clean)) >= 2
        )
        and not re.search(r"\b(?:will\s+[a-z]+\s+look|where\s+(?:does|will)\s+[a-z]+\s+(?:think|believe))\b", low_clean)
    ):
        return None
    # Handle event cancellation ("The meeting is tomorrow. The meeting was cancelled. When is the meeting?")
    cancel_m = re.search(
        r"\b(?:the|a|an)\s+([a-z0-9 _-]{2,25}?)\s+(?:was|is|has\s+been)\s+(cancelled|canceled)\b",
        low_clean,
    )
    if cancel_m and ("when " in low_clean or "what " in low_clean or "status" in low_clean):
        subj = cancel_m.group(1).strip()
        return f"**The {subj} was {cancel_m.group(2)}** — it is no longer scheduled."
    # Handle delivery completion ("The package is at a warehouse. It was delivered. Where should it be now?")
    deliv_m = re.search(
        r"\b(?:the|a|an)\s+([a-z0-9 _-]{2,25}?)\s+is\s+(?:at|in)\s+(?:the|a|an)\s+([a-z0-9 _-]{2,25}?)\.\s*(?:it|the\s+[a-z0-9 _-]+)\s+(?:was|has\s+been)\s+delivered\b",
        low_clean,
    )
    if deliv_m and "where" in low_clean:
        subj, orig_loc = deliv_m.group(1).strip(), deliv_m.group(2).strip()
        return f"**The {subj} has been delivered** — it is no longer at the {orig_loc} (it should now be at its destination / with the recipient)."
    if not any(k in low_clean for k in ("where", "believe", "think", "beliefs", "evidence", "uncertain", "originally", "check first", "check second", "check next", "checked next", "ruled out", "ruled-out", "strongest", "weakest", "confident", "confidence", "most likely", "best guess", "summarize", "summary", "know", "who said", "who thinks", "who believes", "is the ", "are the ", "could the ")):
        return None

    # Counterfactual: "If Carl never moved the book, where would it be?" / "What if Carl hadn't moved..."
    never_m = re.search(
        rf"\b(?i:if|what\s+if|suppose)\s+(?P<nag>{_AGENT})\s+(?i:never|didn'?t|did\s+not|had\s+not|hadn'?t)\s+(?i:move|moved|take|put)\s+{_DET}(?P<nobj>{_NOUN})\b",
        clean,
    )
    if never_m:
        neg_agent = never_m.group("nag")
        filtered_text = re.sub(
            rf"[^.!?\n]*\b{re.escape(neg_agent)}\s+{_VERB}\b[^.!?\n]*[.!?]?",
            "",
            clean[:never_m.start()],
        )
        cf_actual, _, cf_moves, _, _, cf_last_obj = _events(filtered_text)
        nobj = _canonical_entity(_resolve_object(never_m.group("nobj"), cf_last_obj), cf_actual)
        if nobj and nobj in cf_actual:
            cf_last_move = next((m for m in reversed(cf_moves) if m["object"] == nobj), None)
            cf_prep = _prep_display(str(cf_last_move.get("prep"))) if cf_last_move else "in"
            return (
                f"**The {nobj} would be {cf_prep} the {cf_actual[nobj]}** "
                f"(if {neg_agent} had not moved it)."
            )

    # Counterfactual negative location: "If the charger wasn't in the drawer, where would it be?"
    neg_loc_m = re.search(
        rf"\b(?i:if|what\s+if|suppose)\s+{_DET}(?P<nl_obj>{_NOUN})\s+(?i:wasn't|was\s+not|isn't|is\s+not|weren't|were\s+not)\s+{_PREP}\s+{_DET}(?P<nl_loc>{_NOUN})\b",
        clean,
    )
    if neg_loc_m:
        cf_actual, _, cf_moves, _, _, cf_last_obj = _events(clean[:neg_loc_m.start()])
        nl_obj = _canonical_entity(_resolve_object(neg_loc_m.group("nl_obj"), cf_last_obj), cf_actual)
        nl_loc = _strip_determiner(neg_loc_m.group("nl_loc"))
        if nl_obj:
            alt_locs: List[str] = []
            for m in cf_moves:
                if m["object"] == nl_obj:
                    for cand in (m.get("from"), m.get("to")):
                        if cand and cand != nl_loc and cand not in alt_locs:
                            alt_locs.append(str(cand))
            if alt_locs:
                return (
                    f"**If the {nl_obj} wasn't in the {nl_loc}**, the most likely alternative location is "
                    f"**the {alt_locs[-1]}** (prior/alternative candidate: {', '.join(alt_locs)})."
                )
            return f"**If the {nl_obj} wasn't in the {nl_loc}**, its location cannot be determined without another candidate place."

    sit = parse_situation(clean, prep_fn=_prep_display)
    src_claims = [
        (c.source, c.obj, c.location, c.weight, c.prep, c.raw_sentence)
        for c in sit.claims
    ]
    ruled_out_locs = sit.ruled_out
    initial_belief_note = sit.initial_belief
    ev_last_obj = sit.last_object
    # Defer to StateTransitionEngine when a planned future action ("tomorrow" / "plans to") co-occurs
    # with a present action and an explicit stale/erroneous record-correction question.
    if (
        re.search(r"\b(?:plans?\s+to|scheduled\s+to|tomorrow)\b", clean, re.IGNORECASE)
        and re.search(r"\b(?:stale|incorrect(?:ly)?|erroneous|wrong)\b.*\b(?:record|entry|log|claim)\b", clean, re.IGNORECASE)
    ):
        return None

    last_q_pre = re.split(r"(?<=[.!?])\s+|\n+", clean)[-1].lower()
    if sit.unparsed_claims and not src_claims and not ruled_out_locs and re.search(r"\bwhere\b", last_q_pre):
        return f"I could not parse the reported claim(s): `{'`; `'.join(sit.unparsed_claims)}`."
    if (
        len(src_claims) == 1
        and not ruled_out_locs
        and src_claims[0][0].lower() not in ("i", "you")
        and re.search(r"\b(?:says?|said|claims?|claimed|reports?|reported)\b", src_claims[0][5], flags=re.IGNORECASE)
        and re.search(r"\bwhere\b", last_q_pre)
    ):
        c0 = src_claims[0]
        q_m1 = re.search(r"\bwhere\s+(?:is|are)\s+(?:the\s+|my\s+|a\s+|an\s+)?([a-z0-9 _-]{2,25}?)(?:\s+(?:actually|now|currently))?\??$", last_q_pre)
        t1 = _strip_determiner(q_m1.group(1)) if q_m1 and q_m1.group(1).strip() not in _PRONOUN_OBJECTS else None
        if t1 and c0[1] != t1 and not c0[1].endswith(f" {t1}"):
            return None
        unp_note = f" *(unparsed claim: `{'`; `'.join(sit.unparsed_claims)}`)*" if sit.unparsed_claims else ""
        return (
            f"**{c0[0]}** reported that the {c0[1]} is {c0[4]} the {c0[2]} "
            f"(unverified — single hearsay source, not confirmed as fact).{unp_note}"
        )
    if len(src_claims) >= 2 or ruled_out_locs or (len(src_claims) == 1 and re.search(r"\b(?:who\s+(?:said|says|thinks?|believes?)|strongest|weakest|confiden(?:t|ce))\b", last_q_pre)):
        last_q = re.split(r"(?<=[.!?])\s+|\n+", clean)[-1].lower()
        q_obj_m = re.search(r"\bwhere\s+(?:is|are)\s+(?:the\s+|my\s+|a\s+|an\s+)?([a-z0-9 _-]{2,25}?)(?:\s+(?:actually|now|currently|most\s+likely))?\??$", last_q)
        target_obj = _strip_determiner(q_obj_m.group(1)) if q_obj_m and q_obj_m.group(1).strip() not in _PRONOUN_OBJECTS else None
        relevant_claims = [
            c for c in src_claims
            if not target_obj or c[1] == target_obj or c[1].endswith(f" {target_obj}")
        ]
        # Filter out ruled-out locations (scoped to target_obj when known)
        active_ruled = {
            loc for loc, r_obj in ruled_out_locs.items()
            if not target_obj or not r_obj or r_obj == target_obj or r_obj.endswith(f" {target_obj}")
        }
        if target_obj and not relevant_claims and not active_ruled:
            return None
        active_claims = [c for c in relevant_claims if c[2] not in active_ruled]
        by_loc: Dict[str, float] = {}
        loc_prep: Dict[str, str] = {}
        for who, sobj, sloc, w, sprep, _ in active_claims:
            by_loc[sloc] = by_loc.get(sloc, 0.0) + w
            loc_prep[sloc] = sprep
        ranked = sorted(by_loc.items(), key=lambda kv: kv[1], reverse=True)
        subj_disp = target_obj or ev_last_obj or (relevant_claims[0][1] if relevant_claims else "item")

        # "Who said the key is in the bag?" / "Who thinks the key is in the box?"
        m_who_q = re.search(r"\bwho\s+(?P<qverb>said|says|thinks?|believes?)\s+(?:that\s+)?(?:the\s+|my\s+)?([a-z0-9 _-]{2,25}?)\s+(?:is|was)\s+(?:in|on|at|inside)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9 _-]{2,25})\?", last_q)
        if m_who_q and src_claims:
            q_obj = _strip_determiner(m_who_q.group(2))
            q_loc = _strip_determiner(m_who_q.group(3))
            who_match = next((c[0] for c in reversed(src_claims) if c[2] == q_loc), None)
            if who_match:
                qv = m_who_q.group("qverb").lower()
                return f"**{who_match}** {qv} the {q_obj} is in the {q_loc}."

        # "Is the key in the drawer?" / "Are the scissors on the table?" / "Could the key be in the bag now?"
        m_yn_loc = re.search(rf"\b(?:is|are|could)\s+(?:the\s+|my\s+)?([a-z0-9 _-]{{2,25}}?)\s+(?:be\s+)?(?P<qprep>{location_prep_pattern()})\s+(?:the\s+|a\s+|an\s+)?([a-z0-9 _-]{{2,25}}?)(?:\s+now)?\??$", last_q)
        if m_yn_loc:
            yn_obj = _strip_determiner(m_yn_loc.group(1))
            yn_prep = _prep_display(m_yn_loc.group("qprep"))
            yn_loc = _strip_determiner(m_yn_loc.group(3))
            yn_cop = "are" if yn_obj.endswith("s") and not yn_obj.endswith("ss") else "is"
            yn_ruled = {loc for loc, r_obj in ruled_out_locs.items() if not r_obj or r_obj == yn_obj}
            yn_claims = [c for c in active_claims if c[1] == yn_obj or c[1].endswith(f" {yn_obj}")]
            if yn_loc in yn_ruled:
                return f"**No** — the {yn_obj} {yn_cop} not {yn_prep} the {yn_loc}."
            if any(c[2] == yn_loc and prepositions_compatible(c[4], yn_prep) for c in yn_claims):
                return f"**Yes** — based on the latest report, the {yn_obj} could be {yn_prep} the {yn_loc}."

        if "originally" in last_q and "believe" in last_q and initial_belief_note:
            return f"**You originally believed the {initial_belief_note[0]} was in the {initial_belief_note[1]}** (later ruled out when it wasn't there)."
        if ("weakest" in last_q) and src_claims:
            bot_c = min(src_claims, key=lambda c: c[3])
            return (
                f"**Weakest Source: {bot_c[0]}** (`{bot_c[5]}`) — "
                f"older memory or unverified belief carries lower weight than recent observations or direct checks."
            )
        if ("strongest" in last_q or "evidence matters most" in last_q) and src_claims:
            top_c = max(active_claims or src_claims, key=lambda c: c[3])
            return (
                f"**Strongest Source: {top_c[0]}** (`{top_c[5]}`) — "
                f"direct action/recent observation outweighs older memory or passive sightings."
            )
        if ("enough evidence" in last_q or "confident" in last_q or "confidence" in last_q) and ranked:
            distinct_locs = len(by_loc)
            max_w = max((c[3] for c in active_claims), default=0.0)
            if distinct_locs >= 2 or max_w < 0.65:
                top_c = max(active_claims or src_claims, key=lambda c: c[3])
                others = [f"**{c[0]}** ({c[2]})" for c in active_claims if c is not top_c]
                reasons = []
                if ruled_out_locs:
                    reasons.append(f"  • Ruled out: **{', '.join(sorted(ruled_out_locs))}**.")
                reasons.append(f"  • Strongest remaining lead: **{top_c[0]}** reported **{top_c[2]}** (`{top_c[5]}`).")
                if others:
                    reasons.append(f"  • Other possibilities: {'; '.join(others)}.")
                reasons.append("  • Current location remains unverified directly.")
                conf_label = "Low" if max_w < 0.65 else "Moderate"
                return f"**Confidence: {conf_label}** *(not yet directly verified)*\n**Reason:**\n" + "\n".join(reasons)
            return f"**Confidence: High** — all active sources agree on **{ranked[0][0]}**."
        if "summarize" in last_q or "summary" in last_q:
            copula_s = "were" if initial_belief_note and initial_belief_note[0].endswith("s") and not initial_belief_note[0].endswith("ss") else "was"
            init_part = (
                f"You initially believed the {subj_disp} {copula_s} in **{initial_belief_note[1]}**"
                + (" (ruled out)" if initial_belief_note[1] in ruled_out_locs else "")
                + ". "
                if initial_belief_note
                else ""
            )
            other_locs = [c[2] for c in active_claims if c[2] != ranked[0][0]] if ranked else []
            later_part = f"Later reports mention {', '.join(dict.fromkeys(other_locs))}, " if other_locs else "Reports "
            lead_part = f"with **{ranked[0][0]}** as the strongest lead, though the location remains unverified." if ranked else "though the location remains unverified."
            return f"{init_part}{later_part}{lead_part}"
        if "evidence" in last_q:
            ev_list = "; ".join(f"`{c[5]}`" for c in src_claims if c[2] not in ruled_out_locs)
            ruled_txt = f" (ruling out {', '.join(ruled_out_locs)} where it wasn't found)" if ruled_out_locs else ""
            return f"**Supporting Evidence:** {ev_list}{ruled_txt}."
        if "uncertain" in last_q:
            if len(ranked) > 1:
                other_cands = ", ".join(f"**{loc}**" for loc, _ in ranked[1:])
                ruled_note = f" (while **{', '.join(sorted(ruled_out_locs))}** has been ruled out)" if ruled_out_locs else ""
                return (
                    f"**Uncertain / Unverified:** We do not know whether the {subj_disp} remained at **{ranked[0][0]}**, "
                    f"was at {other_cands}, or was moved elsewhere after the last report{ruled_note}."
                )
            return f"**Uncertain / Unverified:** direct visual confirmation of **{ranked[0][0]}** is still missing."
        if ("check second" in last_q or ("second" in last_q and "check" in last_q)) and len(ranked) >= 2:
            return f"**Check the {ranked[1][0]} second** (after **{ranked[0][0]}**) — that is the next-highest weighted candidate."
        if "ruled out" in last_q or "ruled-out" in last_q:
            if active_ruled:
                return f"**Ruled-out location(s):** **{', '.join(sorted(active_ruled))}** (checked and not found there)."
            return "No locations have been definitively ruled out yet."
        if ("check first" in last_q or "check next" in last_q or "checked next" in last_q or "where should i look" in last_q) and ranked:
            fallback = f" (or **{ranked[1][0]}** next)" if len(ranked) > 1 else ""
            return f"**Check the {ranked[0][0]} next**{fallback} — that is the highest-weighted remaining candidate."
        m_who_b = re.search(r"\bwhat\s+might\s+(?:my\s+)?([a-z]+)\s+believe\b", last_q)
        if m_who_b:
            target_who = m_who_b.group(1).lower()
            w_claim = next((c for c in reversed(src_claims) if target_who in c[0].lower()), None)
            if w_claim:
                return f"**{w_claim[0]}** likely believes the {subj_disp} is {w_claim[4]} the **{w_claim[2]}** (based on what they saw/reported)."
        if ("where" in last_q or "most likely" in last_q or "best guess" in last_q) and ranked:
            best_loc = ranked[0][0]
            best_prep = loc_prep.get(best_loc, "in")
            claims_summary = "; ".join(f"**{who}** ({sprep} the {sloc})" for who, _, sloc, _, sprep, _ in active_claims)
            max_w = max((c[3] for c in active_claims), default=0.0)
            is_close = len(ranked) > 1 and (ranked[0][1] - ranked[1][1]) <= 0.15
            if is_close and len(ranked) >= 2:
                return (
                    f"**Conflicting claims:** {claims_summary} — "
                    f"the sources have equal evidence weight, so I cannot tell which is true."
                )
            if max_w < 0.65:
                tier = "Low confidence — only unverified beliefs/possibilities remain"
            else:
                tier = "Likely, not yet directly confirmed"
            copula = "are" if subj_disp.endswith("s") and not subj_disp.endswith("ss") else "is"
            disagree = [f"**{who}** ({sprep} the {sloc})" for who, _, sloc, _, sprep, _ in active_claims if sloc != best_loc]
            disagree_note = f"; disagreement noted: {', '.join(disagree)}" if disagree else ""
            return (
                f"**The {subj_disp} {copula} most likely {best_prep} the {best_loc}** "
                f"*(confidence: **{tier}** — based on recency & evidence across {claims_summary}{disagree_note})*."
            )

    actual, beliefs, moves, absences, last_agent, last_object = _events(clean)

    know_m = re.search(
        rf"\b(?i:does|did)\s+{_AGENT}\s+(?i:know)\s+(?:that\s+)?{_DET}(?P<kobj>{_NOUN})\s+(?i:was|were|is|are|has\s+been|have\s+been)\s+(?i:moved)\b",
        clean,
    )
    if know_m:
        k_agent = _resolve_agent(know_m.group("agent"), last_agent)
        k_obj = _canonical_entity(_resolve_object(know_m.group("kobj"), last_object), actual)
        if k_agent and k_obj and k_obj in actual:
            believed = beliefs.get(k_agent, {}).get(k_obj)
            if believed and believed != actual[k_obj]:
                k_cop = "are" if k_obj.endswith("s") and not k_obj.endswith("ss") else "is"
                k_pron = "they were" if k_cop == "are" else "it"
                return f"**No** — {k_agent} still thinks the {k_obj} {k_cop} in the {believed} (and did not see {k_pron} moved to the {actual[k_obj]})."
            if believed == actual[k_obj]:
                return f"**Yes** — {k_agent} knows the {k_obj} is in the {actual[k_obj]}."

    if "belief" in low_clean and "differ" in low_clean and (beliefs or moves):
        b_parts = []
        for ag, bmap in beliefs.items():
            for o, loc in bmap.items():
                b_parts.append(f"**{ag}** thinks the {o} is in/on the **{loc}**")
        if b_parts:
            return (
                "**Why Their Beliefs Differ:** Each person's belief reflects the last state they observed or caused "
                "(people who left or were not present for later moves retain their earlier belief): "
                + "; ".join(b_parts)
                + "."
            )

    clean_look = re.sub(
        r"\b(where)\s+([a-z]{2,15})\s+(look|search|think|believe)\b",
        lambda m: f"{m.group(1)} {m.group(2).title()} {m.group(3)}",
        clean,
        flags=re.IGNORECASE,
    )
    look_pairs: List[Tuple[Optional[str], Optional[str]]] = []
    for match in _LOOK_RE.finditer(clean_look):
        raw_obj = match.group("object") or match.groupdict().get("expect_obj") or match.group("think_obj") or match.groupdict().get("believe_obj")
        raw_agent = match.group("agent") or match.group("believe_agent")
        if raw_agent and raw_agent.lower() in _PRONOUN_AGENTS:
            # Prefer an absent agent or explicit earlier believer ("Nobody tells Mira ... When she returns") over the most recent mover.
            resolved_ag = None
            m_nobody = re.search(r"\b(?:nobody|no\s+one)\s+(?:tells?|informs?|notifies?)\s+([A-Z][a-z]+)\b", clean)
            if m_nobody and _match_belief_agent(m_nobody.group(1), beliefs):
                resolved_ag = _match_belief_agent(m_nobody.group(1), beliefs)
            elif absences:
                resolved_ag = _match_belief_agent(absences[-1][1], beliefs) or absences[-1][1]
            else:
                resolved_ag = _resolve_agent(raw_agent, last_agent)
        else:
            resolved_ag = _resolve_agent(raw_agent, last_agent)
        look_pairs.append(
            (
                resolved_ag,
                _resolve_object(raw_obj, last_object),
            )
        )

    asked_objects = [
        _resolve_object(
            _clean_object(match.group("object")) if match.group("object") else match.group("live_agent").lower(),
            last_object,
        )
        for match in _ACTUAL_RE.finditer(clean)
    ]

    answered_looks: List[Tuple[str, str, str]] = []
    for agent, obj in look_pairs:
        if not agent:
            continue
        if agent not in beliefs:
            matched_role = _match_belief_agent(agent, beliefs)
            if matched_role:
                agent = matched_role
            else:
                m_ord = re.match(r"^(?:the\s+)?(?:first|initial|original)\s+([a-z]+)$", agent, re.IGNORECASE)
                if m_ord:
                    role_w = m_ord.group(1).lower()
                    matched_existing = next((ag for ag in beliefs if role_w in ag.lower().split()), None)
                    if matched_existing:
                        agent = matched_existing
        if obj is None and len(beliefs.get(agent, {})) == 1:
            obj = next(iter(beliefs[agent]))
        elif obj is None and len(actual) == 1:
            obj = next(iter(actual))
        if not obj:
            continue
        obj = _canonical_entity(obj, beliefs.get(agent, {})) or _canonical_entity(obj, actual)
        location = beliefs.get(agent, {}).get(obj)
        if location:
            answered_looks.append((agent, obj, location))

    answered_actuals: List[Tuple[str, str]] = []
    for obj in asked_objects:
        if not obj:
            continue
        if obj not in actual:
            suffix_match = next((k for k in actual if k.endswith(f" {obj}")), None)
            if suffix_match:
                obj = suffix_match
        location = actual.get(obj)
        if location:
            chain_locs = [location]
            cur_l = location
            seen_l = {obj, cur_l}
            while cur_l in actual and actual[cur_l] not in seen_l:
                cur_l = actual[cur_l]
                seen_l.add(cur_l)
                chain_locs.append(cur_l)
            if len(chain_locs) > 1:
                last_container_move = next((m for m in reversed(moves) if m["object"] == chain_locs[-2]), None)
                c_prep = _prep_display(str(last_container_move.get("prep"))) if last_container_move else "inside"
                c_prep_label = "on" if c_prep == "on" else "inside"
                full_loc = f"{chain_locs[0]} ({c_prep_label} the {' → '.join(chain_locs[1:])})"
            else:
                full_loc = location
            answered_actuals.append((obj, full_loc))

    if not answered_looks and not answered_actuals:
        m_orig = re.search(
            r"\bwhere\s+was\s+(?:the\s+|my\s+)?([a-z0-9 _-]{2,25}?)\s+(?:originally|initially|at\s+first|in\s+the\s+beginning)\??$",
            low_clean,
        )
        if m_orig:
            o_obj = _canonical_entity(_strip_determiner(m_orig.group(1)), actual) or _strip_determiner(m_orig.group(1))
            orig_loc = None
            for mv in moves:
                if mv.get("object") == o_obj:
                    orig_loc = mv.get("from") or mv.get("to")
                    break
            if not orig_loc:
                orig_loc = actual.get(o_obj)
            if orig_loc:
                return f"Originally, the **{o_obj}** was in/on the **{orig_loc}**."

        m_who_knows = re.search(
            r"\bwho\s+(?:knows|believes)\s+(?:where\s+(?:the\s+|my\s+)?([a-z0-9 _-]{2,25}?)\s+is|(?:the\s+|my\s+)?([a-z0-9 _-]{2,25}?)'s\s+(?:current\s+)?location)\??$",
            low_clean,
        )
        if m_who_knows and beliefs:
            raw_k_obj = m_who_knows.group(1) or m_who_knows.group(2) or ""
            k_obj = _canonical_entity(_strip_determiner(raw_k_obj), actual) or _strip_determiner(raw_k_obj)
            act_loc = actual.get(k_obj)
            knowers = [ag for ag, bmap in beliefs.items() if act_loc and bmap.get(k_obj) == act_loc]
            unaware = [(ag, bmap.get(k_obj)) for ag, bmap in beliefs.items() if bmap.get(k_obj) and bmap.get(k_obj) != act_loc]
            if knowers or unaware:
                lines_wk: List[str] = []
                if knowers:
                    lines_wk.append(f"**Knows the actual location ({act_loc}):** {', '.join(knowers)}.")
                if unaware:
                    lines_wk.append("**Still holds an outdated belief:** " + "; ".join(f"{ag} believes **{loc}**" for ag, loc in unaware) + ".")
                return "\n".join(lines_wk)

        m_yn_act = re.search(
            rf"\b(?:is|are|could)\s+(?:the\s+|my\s+)?([a-z0-9 _-]{{2,25}}?)\s+(?:be\s+)?(?P<qprep>{location_prep_pattern()})\s+(?:the\s+|a\s+|an\s+)?([a-z0-9 _-]{{2,25}}?)(?:\s+now)?\??$",
            low_clean,
        )
        if m_yn_act:
            yn_obj = _strip_determiner(m_yn_act.group(1))
            yn_prep = _prep_display(m_yn_act.group("qprep"))
            yn_loc = _strip_determiner(m_yn_act.group(3))
            yn_cop = "are" if yn_obj.endswith("s") and not yn_obj.endswith("ss") else "is"
            if yn_obj not in actual:
                yn_obj = next((k for k in actual if k.endswith(f" {yn_obj}")), yn_obj)
            act_loc = actual.get(yn_obj)
            if act_loc:
                if act_loc == yn_loc:
                    return f"**Yes** — the {yn_obj} {yn_cop} {yn_prep} the {yn_loc}."
                return f"**No** — the {yn_obj} {yn_cop} at/in the {act_loc}, not {yn_prep} the {yn_loc}."
        return None

    parts: List[str] = []
    for agent, obj, location in answered_looks:
        own_move = next(
            (
                move
                for move in reversed(moves)
                if move["object"] == obj and move["agent"] == agent
            ),
            None,
        )
        if own_move is not None:
            clause = (
                f"**{agent} will look "
                f"{_prep_display(str(own_move.get('prep')))} the {location}**"
            )
            phrase = _ACTION_PHRASE.get(str(own_move["verb"]), "put it there")
            clause += f" — {agent} {phrase}."
            # If the object was moved on by somebody else while this agent
            # was already gone, the stale belief has a stated cause instead
            # of being asserted without evidence.
            other_move = next(
                (
                    move
                    for move in moves
                    if move["object"] == obj
                    and move["agent"] != agent
                    and int(move["sentence"]) > int(own_move["sentence"])
                ),
                None,
            )
            left_before = next(
                (
                    index
                    for index, absent_agent in absences
                    if absent_agent == agent
                ),
                None,
            )
            if (
                other_move is not None
                and left_before is not None
                and left_before < int(other_move["sentence"])
            ):
                clause = clause.rstrip(".") + (
                    f". {agent} had already left when the {obj} was moved "
                    f"{other_move.get('prep')} the {other_move['to']}."
                )
        else:
            clause = f"**{agent} will look in the {location}**."
            left_before = next(
                (index for index, absent_agent in absences if absent_agent == agent),
                None,
            )
            if left_before is not None:
                later_move = next(
                    (
                        move
                        for move in moves
                        if move["object"] == obj
                        and move["agent"] != agent
                        and int(move["sentence"]) > left_before
                    ),
                    None,
                )
                if later_move is not None:
                    clause = clause.rstrip(".") + (
                        f" — {agent} had already left when the {obj} was moved "
                        f"{later_move.get('prep')} the {later_move['to']}."
                    )
        parts.append(clause)

    low_text = text.lower()
    wants_full_history = any(
        k in low_text
        for k in ("explain your reasoning", "what changed", "step by step", "history", "timeline", "state transitions")
    )
    for obj, location in answered_actuals:
        obj_moves = [move for move in moves if move["object"] == obj]
        last_move = obj_moves[-1] if obj_moves else None
        preposition = _prep_display(
            str(last_move.get("prep")) if last_move else "in"
        )
        loc_phrase = location if location in ("inside", "outside", "home", "upstairs", "downstairs") else f"{preposition} the {location}"
        cop = "are" if obj.endswith("s") and not obj.endswith("ss") else "is"
        if answered_looks:
            clause = f"**The {obj} {cop} actually {loc_phrase}**"
        elif "live" in low_text and any(str(m.get("agent", "")).lower() == obj for m in obj_moves):
            clause = f"**{obj.title()} lives in {location.title()}**"
            history = next(
                (move for move in reversed(moves) if move["object"] == obj and move["from"] and move["from"] != move["to"]),
                None,
            )
            if history is not None:
                clause += f" — {obj.title()} moved from {str(history['from']).title()} to {str(history['to']).title()}."
            else:
                clause += "."
            parts.append(clause)
            continue
        else:
            clause = f"**The {obj} {cop} {loc_phrase}**"
            if not re.search(r"\bat\s+\d", last_q_pre):
                _m_pl = re.search(
                    rf"\bplans?\s+to\s+(?:move|put|place|shift|relocate|transfer|carry|bring|take|store)\s+"
                    rf"(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+)?{re.escape(obj)}\s+"
                    rf"(?:to|in|into|onto|on|inside)\s+(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+)?([A-Za-z][A-Za-z0-9_-]*)",
                    clean,
                    flags=re.IGNORECASE,
                )
                if _m_pl:
                    _pl_loc = _m_pl.group(1).strip().lower()
                    if _pl_loc and _pl_loc != location.lower():
                        clause += f" *(a planned move to **{_pl_loc}** has not happened yet)*"

        if wants_full_history and obj_moves:
            timeline_steps: List[str] = []
            first_from = next((m["from"] for m in obj_moves if m.get("from")), None)
            if first_from:
                timeline_steps.append(f"  1. Initial state: **{obj}** was in/on the **{first_from}**.")
            for m in obj_moves:
                actor = m.get("agent") or "Someone"
                verb = m.get("verb") or "moved"
                frm = m.get("from")
                to_loc = m.get("to")
                m_prep = m.get("prep") or "into"
                if frm:
                    timeline_steps.append(
                        f"  {len(timeline_steps) + 1}. Event (`move({obj}, {frm} -> {to_loc})`): **{actor}** {verb} the **{obj}** from the **{frm}** {m_prep} the **{to_loc}**."
                    )
                else:
                    timeline_steps.append(
                        f"  {len(timeline_steps) + 1}. Event: **{actor}** placed the **{obj}** {m_prep} the **{to_loc}**."
                    )
            first_loc = first_from or obj_moves[0].get("to")
            clause += (
                f" — it was moved from the {obj_moves[-1]['from']} {obj_moves[-1].get('prep')} the {obj_moves[-1]['to']}.\n\n"
                f"**State Change History & Reasoning (`{first_loc} → {location}`):**\n"
                + "\n".join(timeline_steps)
            )
        else:
            history = next(
                (
                    move
                    for move in reversed(moves)
                    if move["object"] == obj and move["from"] and move["from"] != move["to"]
                ),
                None,
            )
            if history is not None:
                clause += (
                    f" — it was moved from the {history['from']} "
                    f"{history.get('prep')} the {history['to']}."
                )
            else:
                clause += "."
        parts.append(clause)

    return " ".join(parts) if parts else None
