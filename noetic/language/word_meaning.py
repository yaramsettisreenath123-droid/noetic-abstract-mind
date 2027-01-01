"""Offline word-meaning table for opposites, location prepositions, and comparatives."""

from __future__ import annotations

import re
from typing import Dict, Iterable, Optional, Set, Tuple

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
    _exact = {
        "more": ("most", "least"),
        "less": ("least", "most"),
        "fewer": ("fewest", "most"),
        "greater": ("greatest", "least"),
        "higher": ("highest", "lowest"),
        "lower": ("lowest", "highest"),
        "larger": ("largest", "smallest"),
        "smaller": ("smallest", "largest"),
        "taller": ("tallest", "shortest"),
        "shorter": ("shortest", "tallest"),
        "farther": ("farthest", "nearest"),
        "further": ("furthest", "nearest"),
    }
    if r in _exact:
        return _exact[r]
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
    return ("most", "least")


def is_least_or_bottom_query(query_low: str, bot_word: str) -> bool:
    """Return True if the question asks for the bottom/least element of the ordering."""
    if bot_word and re.search(rf"\b{re.escape(bot_word)}\b", query_low):
        return True
    return bool(re.search(
        r"\b(?:least|lowest|fewest|minimum|min|bottom|last|smallest|shortest|youngest|slowest|lightest|poorest|weakest|darkest|coldest|nearest|closest)\b",
        query_low,
    ))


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
}

_TYPO_VOCAB: Tuple[str, ...] = (
    "the", "what", "where", "when", "who", "which", "why", "how",
    "time", "weather", "forecast", "language", "python", "programming",
    "calculator", "create", "write", "generate", "make", "build", "code",
    "program", "automatic", "chess", "think", "about", "explain", "name",
    "tell", "greatest", "best", "worst", "batsman", "cricket",
    "beneath", "underneath", "inside", "behind", "beside",
    "above", "below", "between", "against", "around", "across", "toward",
    "towards", "within", "suppose", "because", "actually", "tomorrow",
    "today", "yesterday",
)


def _damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        row_min = max_dist + 1
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            val = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, d[i - 2][j - 2] + 1)
            d[i][j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist and i < la:
            pass
    return d[la][lb]


_COMMON_SAFE_WORDS: Set[str] = {
    "there", "their", "these", "those", "three", "every", "other", "about",
    "after", "under", "above", "below", "while", "being", "could", "would",
    "should", "think", "thing", "place", "house", "world", "check", "found",
    "moved", "table", "chair", "shelf", "stand", "floor", "never", "still",
    "first", "third", "bench", "couch", "trunk", "chest", "pouch", "watch",
    "them", "then", "they", "than", "that", "this", "here", "were", "with",
    "from", "have", "will", "your", "does", "done", "live", "life", "like",
    "love", "work", "word", "take", "give", "know", "show", "find", "look",
    "read", "book", "list", "test", "chat", "user", "help", "good", "fine",
    "true", "some", "more", "most", "many", "much", "very", "only", "also",
    "just", "even", "into", "onto", "near", "next", "last", "each", "both",
    "such", "same", "else", "well", "high", "long", "deep", "wide", "tall",
    "fast", "slow", "cold", "warm", "dark", "full", "open", "shut", "turn",
    "says", "said", "told", "left", "puts", "seen", "tree", "free", "play",
    "game", "city", "area", "team", "year", "part", "real", "case", "week",
    "fact", "plan", "step", "idea", "mind", "goal", "rule", "line", "mean",
    "need", "want", "feel", "seem", "keep", "hold", "come", "came", "goes",
    "went", "used", "uses", "made", "for", "and", "are", "but", "not", "you",
    "all", "can", "had", "her", "was", "one", "our", "out", "day", "get",
    "has", "him", "his", "how", "man", "new", "now", "old", "see", "two",
    "way", "who", "boy", "did", "its", "let", "put", "say", "she", "too",
    "calculate", "calculated", "calculates", "calculating",
    "created", "creates", "creating", "times", "programs", "coded", "codes",
    "coding", "explains", "explained", "explaining", "builds", "building",
    "makes", "making", "named", "names", "tells", "telling", "thinks",
    "thinking", "languages", "learned", "learning", "changed", "changes",
    "changing", "started", "starts", "starting", "stopped", "stops", "stopping",
    "worked", "works", "working", "opened", "opens", "opening", "closed",
    "closes", "closing", "bought", "gives", "gave", "giving", "taken", "takes",
    "taking", "moved", "moves", "moving", "lived", "lives", "living", "asked",
    "asks", "asking", "called", "calls", "calling", "used", "using", "needed",
    "needs", "needing", "wanted", "wants", "wanting", "checked", "checks",
    "checking", "showed", "shows", "showing", "looked", "looks", "looking",
    "helped", "helps", "helping", "turned", "turns", "turning", "stored",
    "stores", "storing", "placed", "places", "placing", "carried", "carries",
    "carrying", "handed", "hands", "handing", "passed", "passes", "passing",
    "picked", "picks", "picking", "dropped", "drops", "dropping", "filled",
    "fills", "filling", "drained", "drains", "draining", "added", "adds",
    "adding", "removed", "removes", "removing", "reduced", "reduces",
    "reducing", "increased", "increases", "increasing", "decreased",
    "decreases", "decreasing", "doubled", "doubles", "doubling", "halved",
    "halves", "halving", "painted", "paints", "painting", "wrote", "written",
    "writes", "writing", "designed", "designs", "designing", "invented",
    "invents", "inventing", "developed", "develops", "developing", "built",
    "solves", "solved", "solving", "proves", "proved", "proving", "causes",
    "caused", "causing", "prevents", "prevented", "preventing", "requires",
    "required", "requiring", "contains", "contained", "containing", "includes",
    "included", "including", "weighs", "weighed", "weighing", "costs", "cost",
    "costing", "sells", "sold", "selling", "buys", "buying", "spends", "spent",
    "spending", "earns", "earned", "earning", "loses", "lost", "losing",
    "wins", "won", "winning", "runs", "running", "walks", "walked", "walking",
    "leaves", "leaving", "returns", "returned", "returning", "arrives",
    "arrived", "arriving", "lasts", "lasted", "lasting", "ends", "ended",
    "ending", "begins", "began", "beginning", "finishes", "finished",
    "finishing", "reptile", "reptiles", "mammal", "mammals", "insect",
    "insects", "planet", "planets", "sensor", "sensors", "battery", "batteries",
    "sticker", "stickers", "minutes", "minute", "hours", "hour", "seconds",
    "second", "days", "weeks", "months", "years", "dollars", "percent",
    "discount", "shirts", "shirt", "pumps", "pump", "tanks", "tank", "boxes",
    "office", "drawer", "clouds", "slippery", "feathers", "feather", "studied",
    "studies", "study", "passed", "exam", "exams", "waterproof", "power",
    "fuel", "energy", "water", "grass", "lawn", "keys", "folder", "meeting",
    "python", "system", "model", "models", "server", "config", "deploy",
    "memory", "cache", "logic", "rules", "facts", "claim", "claims", "belief",
    "beliefs", "reason", "reasons", "answer", "answers", "question", "questions",
    "problem", "problems", "result", "results", "value", "values", "number",
    "numbers", "total", "weight", "price", "prices", "store", "stores",
    "teal", "crate", "crates", "orange", "purple", "yellow", "silver", "bronze",
    "tire", "tires", "automaton", "automated", "cricketer", "auroras",
    "use", "may", "ask", "big", "end", "far", "off", "own", "run", "set",
    "try", "yes", "yet", "any", "eat", "sit", "top", "box", "car", "key",
    "red", "blue", "bag", "dog", "cat", "hat", "pen", "cup", "map", "bus",
    "van", "jar", "toy", "fox", "owl", "rat", "cow", "hen", "bee", "ant",
}


_KNOWN_WORD_CACHE: Dict[str, bool] = {}
_OFFLINE_VOCAB: Optional[Set[str]] = None


def _has_wordnet() -> bool:
    cached = _KNOWN_WORD_CACHE.get("__wordnet_available__")
    if cached is not None:
        return cached
    try:
        from nltk.corpus import wordnet as wn
        _ = wn.synsets("time")
        ok = True
    except Exception:
        ok = False
    _KNOWN_WORD_CACHE["__wordnet_available__"] = ok
    return ok


def _get_offline_vocab() -> Set[str]:
    """Lazily build a conservative English word set from bundled data corpora when WordNet is absent."""
    global _OFFLINE_VOCAB
    if _OFFLINE_VOCAB is not None:
        return _OFFLINE_VOCAB
    import collections
    import pathlib

    counts: collections.Counter = collections.Counter()
    data_dir = pathlib.Path(__file__).resolve().parent.parent / "data"
    for fn in ("dailydialog_cache.json", "human_qa_10k_cache.json", "persona_chat_cache.json"):
        p = data_dir / fn
        if p.exists():
            try:
                counts.update(re.findall(r"[a-z]{3,16}", p.read_text(encoding="utf-8", errors="ignore").lower()))
            except OSError:
                continue
    # Frequency >= 2 filters out one-off typos while covering ~18k real English words.
    _OFFLINE_VOCAB = {w for w, c in counts.items() if c >= 2}
    return _OFFLINE_VOCAB


def _is_known_english_word(word: str) -> bool:
    if word in _COMMON_SAFE_WORDS:
        return True
    # Protect simple inflections of safe words (e.g., plural -s/-es, past -ed, -ing)
    # Deliberately excludes -er so typos like "calculater" still correct to "calculator".
    for suf in ("es", "s", "ed", "d", "ing", "ly"):
        if len(word) > len(suf) + 2 and word.endswith(suf):
            stem = word[:-len(suf)]
            if stem in _COMMON_SAFE_WORDS or (stem + "e") in _COMMON_SAFE_WORDS:
                return True
    cached = _KNOWN_WORD_CACHE.get(word)
    if cached is not None:
        return cached
    known = False
    if _has_wordnet():
        try:
            from nltk.corpus import wordnet as wn
            known = bool(wn.synsets(word))
        except Exception:
            known = False
    else:
        ov = _get_offline_vocab()
        if word in ov:
            known = True
        else:
            for suf in ("es", "s", "ed", "d", "ing", "ly"):
                if len(word) > len(suf) + 2 and word.endswith(suf):
                    stem = word[:-len(suf)]
                    if stem in ov or (stem + "e") in ov:
                        known = True
                        break
    _KNOWN_WORD_CACHE[word] = known
    return known


def normalize_messy_text(text: str, extra_vocab: Optional[Iterable[str]] = None) -> str:
    """Normalize short forms, missing apostrophes, smart quotes, and edit-distance typos."""
    if not text:
        return text
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[ \t]{2,}", " ", text)
    base_vocab: Set[str] = set(_TYPO_VOCAB)
    vocab: Set[str] = set(_TYPO_VOCAB)
    if extra_vocab:
        for item in extra_vocab:
            for w in re.findall(r"[a-z]{4,16}", str(item or "").lower()):
                vocab.add(w)
    wordnet_ok = _has_wordnet()

    def _fix_tok(m: re.Match) -> str:
        tok = m.group(0)
        low = tok.lower()
        if low in _SHORT_FORM_MAP:
            rep = _SHORT_FORM_MAP[low]
            return rep.title() if tok[0].isupper() else rep
        if len(low) < 3 or low in vocab or _is_known_english_word(low) or not low.isalpha():
            return tok
        # Preserve mid-sentence capitalized proper nouns (e.g. names/places).
        if tok[0].isupper() and not tok.isupper() and m.start() > 0:
            return tok
        # When WordNet is unavailable, never rewrite a word that is merely a different
        # inflection or suffix of a vocabulary word (e.g. "created" -> "create",
        # "calculate" -> "calculator", "times" -> "time").
        if not wordnet_ok:
            for v in base_vocab:
                if low == v + "s" or low == v + "es" or low == v + "ed" or low == v + "d" or low == v + "ing":
                    return tok
                if low.endswith("ate") and v.endswith("ator") and low[:-3] == v[:-4]:
                    return tok
        search_vocab = vocab if tok.islower() else base_vocab
        max_dist = 2 if len(low) >= 7 else 1
        scored = []
        for v in search_vocab:
            if len(low) <= 4 and (abs(len(low) - len(v)) > 1 or v[0] != low[0]):
                continue
            cand_max = max_dist
            if (
                len(low) >= 7
                and v[0] == low[0]
                and v[-1] == low[-1]
                and abs(len(low) - len(v)) <= 1
                and len(set(low) & set(v)) >= len(set(v)) - 1
            ):
                cand_max = 3
            elif max_dist == 2 and abs(len(low) - len(v)) <= 2 and v[0] != low[0]:
                # Only allow dist=2 when the first character matches.
                cand_max = 1
            dist = _damerau_levenshtein(low, v, cand_max)
            if dist <= cand_max:
                scored.append((dist, v))
        if scored:
            scored.sort(key=lambda x: x[0])
            best_dist = scored[0][0]
            best_matches = [v for d, v in scored if d == best_dist]
            if len(best_matches) == 1:
                rep = best_matches[0]
                return rep.title() if tok[0].isupper() else rep
        return tok

    return re.sub(r"\b[A-Za-z]{1,16}\b", _fix_tok, text)
