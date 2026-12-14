"""Offline word-meaning table for opposites, location prepositions, and comparatives."""

from __future__ import annotations

import re
from typing import Dict, Optional, Set, Tuple

# Bidirectional state/adjective opposites (including phrasal states).
_RAW_OPPOSITE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("open", "shut"),
    ("open", "closed"),
    ("on", "off"),
    ("switched on", "switched off"),
    ("turned on", "turned off"),
    ("powered on", "powered off"),
    ("plugged in", "unplugged"),
    ("running", "stopped"),
    ("running", "idle"),
    ("working", "broken"),
    ("active", "inactive"),
    ("active", "idle"),
    ("busy", "idle"),
    ("locked", "unlocked"),
    ("connected", "disconnected"),
    ("hot", "cold"),
    ("warm", "cool"),
    ("bright", "dark"),
    ("full", "empty"),
    ("wet", "dry"),
    ("alive", "dead"),
    ("awake", "asleep"),
    ("present", "absent"),
    ("loud", "quiet"),
    ("heavy", "light"),
    ("tall", "short"),
    ("fast", "slow"),
    ("rich", "poor"),
    ("young", "old"),
    ("brave", "timid"),
    ("calm", "anxious"),
    ("true", "false"),
    ("clean", "dirty"),
    ("safe", "dangerous"),
    ("occupied", "vacant"),
    ("charged", "dead"),
    ("charged", "drained"),
)

ANTONYMS: Dict[str, Set[str]] = {}
for _a, _b in _RAW_OPPOSITE_PAIRS:
    ANTONYMS.setdefault(_a, set()).add(_b)
    ANTONYMS.setdefault(_b, set()).add(_a)

_STATE_SYNONYMS: Dict[str, str] = {
    "closed": "shut",
    "shut": "shut",
    "lit": "bright",
    "illuminated": "bright",
    "halted": "stopped",
    "paused": "stopped",
    "idle": "stopped",
    "unfastened": "open",
    "ajar": "open",
    "chilly": "cool",
    "freezing": "cold",
    "boiling": "hot",
    "soaked": "wet",
    "damp": "wet",
}


def are_opposites(state_a: str, state_b: str) -> bool:
    """Return True if two state phrases are semantic opposites or explicit negations."""
    a = re.sub(r"\s+", " ", (state_a or "").strip().lower())
    b = re.sub(r"\s+", " ", (state_b or "").strip().lower())
    if not a or not b or a == b:
        return False
    if a == f"not {b}" or b == f"not {a}":
        return True
    if a.startswith("not ") and a[4:].strip() == _STATE_SYNONYMS.get(b, b):
        return True
    if b.startswith("not ") and b[4:].strip() == _STATE_SYNONYMS.get(a, a):
        return True
    if b in ANTONYMS.get(a, ()):
        return True
    if a in (f"un{b}", f"in{b}", f"dis{b}") or b in (f"un{a}", f"in{a}", f"dis{a}"):
        return True
    if (a.startswith("switched ") and b.startswith("switched ")) or (a.startswith("turned ") and b.startswith("turned ")):
        return are_opposites(a.split(" ", 1)[1], b.split(" ", 1)[1])
    return False


# Location prepositions ordered longest-first so multi-word phrases match greedily.
LOCATION_PREPOSITIONS: Tuple[str, ...] = (
    "on top of",
    "in front of",
    "inside of",
    "next to",
    "close to",
    "away from",
    "beneath",
    "underneath",
    "inside",
    "behind",
    "beside",
    "between",
    "against",
    "towards",
    "toward",
    "across",
    "around",
    "beyond",
    "opposite",
    "within",
    "amidst",
    "among",
    "above",
    "below",
    "under",
    "along",
    "amid",
    "into",
    "onto",
    "near",
    "atop",
    "in",
    "on",
    "at",
    "to",
)

CANONICAL_PREPOSITION: Dict[str, str] = {
    "beneath": "under",
    "underneath": "under",
    "under": "under",
    "below": "below",
    "inside": "in",
    "inside of": "in",
    "into": "in",
    "to": "in",
    "in": "in",
    "on top of": "on",
    "atop": "on",
    "onto": "on",
    "on": "on",
    "next to": "beside",
    "beside": "beside",
    "close to": "near",
    "near": "near",
    "behind": "behind",
    "above": "above",
    "in front of": "in front of",
    "at": "at",
}


def location_prep_pattern() -> str:
    """Return a regex alternation matching all supported location prepositions/phrases."""
    return "(?:" + "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in LOCATION_PREPOSITIONS) + ")"


def prepositions_compatible(p1: str, p2: str) -> bool:
    """Return True if two location prepositions denote compatible spatial relations."""
    c1 = CANONICAL_PREPOSITION.get((p1 or "").strip().lower(), (p1 or "").strip().lower())
    c2 = CANONICAL_PREPOSITION.get((p2 or "").strip().lower(), (p2 or "").strip().lower())
    return c1 == c2


# Comparative/superlative mapping: comparative -> (top_superlative, bottom_superlative, direction)
# direction = 1 means "A rel than B" puts A above B; direction = -1 means A below B (e.g. "less brave").
COMPARATIVE_BASE_PAIRS: Dict[str, Tuple[str, str]] = {
    "older": ("oldest", "youngest"),
    "younger": ("youngest", "oldest"),
    "taller": ("tallest", "shortest"),
    "shorter": ("shortest", "tallest"),
    "heavier": ("heaviest", "lightest"),
    "lighter": ("lightest", "heaviest"),
    "faster": ("fastest", "slowest"),
    "slower": ("slowest", "fastest"),
    "higher": ("highest", "lowest"),
    "lower": ("lowest", "highest"),
    "larger": ("largest", "smallest"),
    "smaller": ("smallest", "largest"),
    "bigger": ("biggest", "smallest"),
    "richer": ("richest", "poorest"),
    "poorer": ("poorest", "richest"),
    "stronger": ("strongest", "weakest"),
    "weaker": ("weakest", "strongest"),
    "longer": ("longest", "shortest"),
    "wider": ("widest", "narrowest"),
    "narrower": ("narrowest", "wider"),
    "hotter": ("hottest", "coldest"),
    "colder": ("coldest", "hottest"),
    "better": ("best", "worst"),
    "worse": ("worst", "best"),
    "further": ("furthest", "nearest"),
    "farther": ("farthest", "nearest"),
}


def superlative_labels(rel: str) -> Tuple[str, str]:
    """Return (top_label, bottom_label) for any comparative relation."""
    r = re.sub(r"\s+", " ", (rel or "").strip().lower())
    if r in COMPARATIVE_BASE_PAIRS:
        return COMPARATIVE_BASE_PAIRS[r]
    if r.startswith("more "):
        adj = r[5:].strip()
        return (f"most {adj}", f"least {adj}")
    if r.startswith("less "):
        adj = r[5:].strip()
        return (f"least {adj}", f"most {adj}")
    if r.endswith("er") and len(r) > 4:
        if r.endswith("ier"):
            base = r[:-3] + "y"
            return (f"{r[:-2]}est", f"least {base}")
        # e.g. braver -> brave / bravest, calmer -> calm / calmest
        silent_e = len(r) > 5 and r[-3] in "vcgszlnrt" and r[-4] in "aeiou"
        base = r[:-1] if silent_e else r[:-2]
        top = f"{r[:-1]}st" if silent_e else f"{r[:-2]}est"
        return (top, f"least {base}")
    return ("first", "last")


def is_least_or_bottom_query(query_low: str, bot_word: str) -> bool:
    """Return True if the question asks for the bottom/least element of the ordering."""
    if bot_word and bot_word in query_low:
        return True
    return bool(re.search(r"\bleast\s+[a-z]+\b", query_low))


_SHORT_FORM_MAP: Dict[str, str] = {
    "whr": "where",
    "wher": "where",
    "whre": "where",
    "u": "you",
    "ur": "your",
    "pls": "please",
    "plz": "please",
    "didnt": "didn't",
    "isnt": "isn't",
    "wasnt": "wasn't",
    "arent": "aren't",
    "werent": "weren't",
    "couldnt": "couldn't",
    "wont": "won't",
    "cant": "can't",
    "doesnt": "doesn't",
    "dont": "don't",
    "whats": "what's",
    "whos": "who's",
    "wheres": "where's",
    "craete": "create",
    "crete": "create",
    "calculater": "calculator",
    "calclator": "calculator",
}

_TYPO_VOCAB: Tuple[str, ...] = (
    "where", "which", "beneath", "underneath", "inside", "behind", "beside",
    "above", "below", "between", "against", "around", "across", "toward",
    "towards", "within", "suppose", "because", "actually",
)


def _edit_dist_1(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = [i for i, (c1, c2) in enumerate(zip(a, b)) if c1 != c2]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i, j = diffs
            return a[i] == b[j] and a[j] == b[i]
        return False
    if len(a) < len(b):
        a, b = b, a
    for i in range(len(a)):
        if a[:i] + a[i + 1 :] == b:
            return True
    return False


_COMMON_SAFE_WORDS: Set[str] = {
    "there", "their", "these", "those", "three", "every", "other", "about",
    "after", "under", "above", "below", "while", "being", "could", "would",
    "should", "think", "thing", "place", "house", "world", "check", "found",
    "moved", "table", "chair", "shelf", "stand", "floor", "never", "still",
    "first", "third", "bench", "couch", "trunk", "chest", "pouch", "watch",
}


def normalize_messy_text(text: str) -> str:
    """Normalize short forms, missing apostrophes, and 1-char typos in structural words."""
    if not text:
        return text

    def _fix_tok(m: re.Match) -> str:
        tok = m.group(0)
        low = tok.lower()
        if low in _SHORT_FORM_MAP:
            rep = _SHORT_FORM_MAP[low]
            return rep.title() if tok[0].isupper() else rep
        if len(low) >= 5 and low not in _TYPO_VOCAB and low not in _COMMON_SAFE_WORDS and low.isalpha():
            matches = [v for v in _TYPO_VOCAB if _edit_dist_1(low, v)]
            if len(matches) == 1:
                rep = matches[0]
                return rep.title() if tok[0].isupper() else rep
        return tok

    return re.sub(r"\b[A-Za-z]{1,16}\b", _fix_tok, text)
