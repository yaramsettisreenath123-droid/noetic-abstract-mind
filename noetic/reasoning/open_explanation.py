"""Open-ended "possible explanations" generation from the scenario itself.

Many everyday reasoning prompts are not fact lookups: they describe an
observation and ask for candidate causes ("the plant stopped growing, give
three possible explanations").  Retrieval cannot answer these because there
is no stored fact to retrieve, so the turn used to fall through to "not
enough verified local evidence".

This module answers three distinct shapes of explanation request, and picks
between them from the wording rather than from any particular question:

  1. **Single-cause integration** - "what is the most likely explanation"
     over a scenario with several clues.  Clues are classified into the
     shared dependency they all need (electricity, water, network, fuel),
     and the cause that covers the most clues wins.  This is what turns
     "fridge warm + lights off + phone did not charge" into *power outage*
     without naming any of those devices in the code.

  2. **Observation causes** - only when the question is about how something
     *looks* (photo, size, angle, distance): measurement, geometry,
     reference frame, medium, sampling, real change.

  3. **Everyday causes** - for everything else: a person acted, the
     surroundings changed, something wore out, something changed over time.
     Every cause is instantiated with the subject actually extracted from
     the question.

Subject extraction uses a small noun-phrase grammar (determiner + head,
then only prepositional links) so "an ice cube hiss" never becomes a
subject, request sentences like "give three possible explanations for why
..." never swallow the topic, and meta noun phrases such as "the most
likely explanation" are rejected outright.  When a clause refers back with
a pronoun ("By Friday it was dead") the previously established subject is
resolved into it.

If no subject can be extracted the function says so instead of inventing a
pronoun like "it", because a generic cause list with no subject is a
confident-sounding answer to a question nobody asked.

Nothing about any specific question is hardcoded.
"""

from __future__ import annotations

import inspect
import re
from typing import Any, List, Optional, Tuple

_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_EXPLANATION_REQUEST_RE = re.compile(
    r"\b(?:give|list|provide|suggest|name|offer|think\s+of|what\s+are|explain)\b"
    r"[^.?!]{0,80}"
    r"\b(?:explanations?|reasons?|causes?|possibilities|hypotheses)\b"
    r"|\b(?:possible|plausible|likely|alternative|probable)\s+"
    r"(?:explanations?|reasons?|causes?|possibilities|hypotheses)\b"
    r"|\bwhat\s+is\s+the\s+(?:most\s+)?(?:likely|probable|plausible)\s+"
    r"(?:explanation|cause|reason)\b"
    r"|\b(?:what\s+(?:could|might|would|can)\s+explain|explain\s+why)\b",
    re.IGNORECASE,
)

_MALFUNCTION_RE = re.compile(
    r"\b(?:broke|break|broken|stop(?:ped)?\s+working|not\s+working|doesn'?t\s+work|won'?t\s+start|"
    r"didn'?t\s+start|fail(?:ed|ing)?|crash(?:ed|ing)?|die(?:d)?|froze|freeze|freezing|leak(?:ed|ing)?|"
    r"jam(?:med)?|misfire(?:d)?|not\s+charging|did\s+not\s+charge|not\s+cooling|not\s+filling|"
    r"no\s+power|offline|damaged|overheat(?:ed|ing)?|smoking|sparking|flickering|clogged|blocked|"
    r"drained|blank|malfunction(?:ed|ing)?|stop(?:ped)?\s+growing|wilt(?:ed)?|dead)\b",
    re.IGNORECASE,
)

_COUNT_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)

# Action verbs.  These end a noun phrase, so "the plant | stopped growing"
# never becomes one subject.
_ACTION_PRED_RE = re.compile(
    r"\b(?:appeared|appears|appearing|seemed|seems|seeming|looked|looks|looking|"
    r"felt|feels|became|becomes|become|got|gets|grew|grow|grows|growing|"
    r"increased|increases|decreased|decreases|changed|changes|changing|happened|"
    r"happens|rose|rises|fell|falls|shrunk|shrinks|shrank|stopped|stops|stopping|"
    r"slowed|slows|died|dies|dying|broke|breaks|broken|crashed|crashes|"
    r"crashing|failed|fails|failing|barked|barks|barking|wilted|wilts|wilting|"
    r"froze|freezes|freezing|leaked|leaks|leaking|faded|fades|fading|"
    r"dimmed|dims|jammed|jams|misfired|misfires|running|runs|ran|hiss|hisses|"
    r"hissing|sizzles|sizzle|boils|boil|boiling|melts|melt|melting|"
    r"turned|turns|turning|switched|switches|switching|"
    r"not\s+working|stopped\s+working)\b",
    re.IGNORECASE,
)

# States.  These mark the sentence that says what actually happened, which is
# the sentence an explanation should be *about*.
_STATE_RE = re.compile(
    r"\b(?:warm|cold|hot|off|dead|alive|healthy|sick|empty|full|broken|cracked|"
    r"stuck|dark|wet|dry|frozen|melted|missing|gone|late|slow|fast|quiet|loud|"
    r"blank|uncharged|charged|drained|leaking|clogged|jammed|blocked|closed|"
    r"shut|unplugged|disconnected|offline|damaged|ruined|spoiled|stale|open|"
    r"ajar|unlocked|flooded|overflowing|smoking|sparking|burning|flickering|"
    r"humming|rattling|overheating|torn|loose|"
    r"not\s+charging|did\s+not\s+charge|not\s+cooling|not\s+working|"
    r"not\s+filling|no\s+power)\b",
    re.IGNORECASE,
)

_PRONOUN_RE = re.compile(r"\b(?:it|they|them)\b", re.IGNORECASE)

# Determiners may open a noun phrase.
_DETERMINER_RE = re.compile(
    r"\b(?:the|a|an|some|my|her|his|their|our|these|those|this|every|each)\s+"
    r"([a-z][a-z0-9'-]*)",
    re.IGNORECASE,
)

# A noun phrase may continue only through a prepositional link plus an
# optional determiner: "the plant in the kitchen", "the price of oil".
# Bare second nouns are deliberately NOT allowed, otherwise "an ice cube hiss"
# becomes a subject.
_NP_LINK = (
    r"(?:in|on|at|of|near|under|behind|inside|outside|between|across|along|"
    r"after|before|through|within|onto|into|from|with|for|by|and|or|to)"
)
_NP_DET = r"(?:the|a|an|my|her|his|their|our|your|its|this|that|these|those)"
_NP_LINK_RE = re.compile(
    rf"\s+{_NP_LINK}\s+(?:{_NP_DET}\s+)?([a-z][a-z0-9'-]+)",
    re.IGNORECASE,
)

# Auxiliaries and light verbs that are never part of a noun phrase:
# "your refrigerator | is | warm", "the dog | keep | barking".
_NP_BLOCK = {
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "has", "have", "had",
    "will", "would", "can", "could", "may", "might", "must", "should", "shall",
    "keep", "keeps", "kept", "not", "never", "still", "yet",
}

# Quantifiers: these open a quantity, never a thing ("a few ...").
_NP_REJECT_HEADS = {
    "few", "several", "many", "lot", "lots", "number", "couple", "list", "set",
    "possible", "more", "most", "least", "other", "different", "various",
    "amount", "bit", "likely", "probable", "best", "worst", "same", "next",
    "last", "first", "such", "another", "any", "all", "both", "likely",
}

# Non-subject heads: the request's own vocabulary.  "What is the most likely
# explanation?" and "what is the root cause of the problem?" name no thing, so
# their noun phrases must be refused rather than treated as a subject.
_META_HEADS = {
    "explanation", "explanations", "reason", "reasons", "cause", "causes",
    "possibility", "possibilities", "hypothesis", "hypotheses", "question",
    "answer", "difference", "pattern", "idea", "thing", "way", "factor",
    "scenario", "situation", "story", "example", "point", "most", "likely",
    "problem", "problems", "issue", "issues", "matter", "matters",
    "phenomenon", "phenomena", "symptom", "symptoms", "outcome", "outcomes",
    "result", "results", "effect", "effects", "difficulty", "difficulties",
    "mistake", "mistakes", "topic", "subject", "question", "problem",
}

_REQUEST_PREFIX_RE = re.compile(
    r"^(?:give|list|provide|suggest|name|offer|explain|tell|show|think\s+of)\b",
    re.IGNORECASE,
)

# Questions about how something *looks*.  Only these get the observation
# cause family (lens, framing, distance, angle, lighting).
_PHOTO_RE = re.compile(
    r"\b(?:photographs?|photos?|pictures?|images?|cameras?|lenses?|zoom|"
    r"selfies?|shots?|film|framing|crop|pixels?)\b",
    re.IGNORECASE,
)

_PERCEPTION_RE = re.compile(
    r"\b(?:photographs?|photos?|pictures?|images?|cameras?|lenses?|zoom|selfies?)\b"
    r"|\b(?:apparent|appears?|appeared|appearance|seems?|seemed|looks?|looked|"
    r"looking)\s+(?:larger|smaller|bigger|wider|narrower|nearer|closer|farther|"
    r"further|different|blurry|brighter|darker|hazy|distorted|odd|strange|"
    r"sharp|washed\s+out)"
    r"|\b(?:larger|smaller|bigger|wider|narrower)\s+than\s+"
    r"(?:expected|usual|normal|before|beforehand)"
    r"|\b(?:sizes?|angles?|distances?|perspective|field\s+of\s+view|"
    r"foreshortening)\b"
    r"|\b(?:shadows?|reflections?)\b",
    re.IGNORECASE,
)

# Shared dependencies.  When several *different* things stop working at once,
# the input they all depend on explains more clues than any single device
# fault does.  Matching is over the clue text, not over any named object.
_DEPENDENCIES: Tuple[Tuple[str, str, str, str, re.Pattern], ...] = (
    (
        "electricity",
        "a power outage",
        "the electricity supply was interrupted",
        "check whether any other device nearby has power, and whether a "
        "breaker has tripped",
        re.compile(
            r"\b(?:off|warm|dark|blank|dead|drained|unplug\w*|no\s+power|"
            r"not\s+(?:charg|cool|work|turn)|did\s+not\s+(?:charge|cool|work|"
            r"turn)|failed\s+to\s+charge)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "water",
        "a water shutoff",
        "the water supply was interrupted",
        "open a tap elsewhere in the building and check the main stopcock",
        re.compile(
            r"\b(?:dry|no\s+water|not\s+filling|not\s+running|leaking|"
            r"empty\s+(?:tank|reservoir|basin))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "network",
        "a network or signal outage",
        "the network or signal was interrupted",
        "check whether any other device can still connect",
        re.compile(
            r"\b(?:offline|no\s+signal|disconnected|not\s+connected|"
            r"no\s+internet|unreachable|dropped)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fuel",
        "that it ran out of fuel",
        "the fuel was exhausted",
        "check the gauge or tank level",
        re.compile(
            r"\b(?:out\s+of\s+fuel|no\s+fuel|ran\s+out|empty\s+tank)\b",
            re.IGNORECASE,
        ),
    ),
)

# A clue that is more informative than a plain "off" state.  Requiring at
# least one of these stops "my car is off and my phone is off" from being
# reported as a power outage.
_STRONG_CLUE_RE = re.compile(
    r"\b(?:warm|cold|hot|not\s+charg|did\s+not\s+charge|failed\s+to\s+charge|"
    r"not\s+cool|not\s+work|no\s+power|dark|blank|dead|drained|empty|dry|"
    r"missing|gone|not\s+fill|not\s+run|not\s+turn|failed|broken|leaking|"
    r"unplug\w*)\b",
    re.IGNORECASE,
)

_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "from",
    "and", "or", "but", "is", "are", "was", "were", "be", "been", "it", "its",
    "this", "that", "these", "those", "as", "by", "into", "onto", "her", "his",
    "their", "our", "your", "my", "he", "she", "they", "we", "you", "i",
}

# Observation causes.  Used ONLY when the question is about how something
# looks (photo / size / angle / distance).
_PERCEPTION_CAUSES: Tuple[Tuple[str, str, str], ...] = (
    (
        "measurement",
        "the way it was measured or captured changed",
        "Different lens, zoom, framing, crop, scale, or instrument settings make "
        "the same thing read as larger or smaller",
    ),
    (
        "geometry",
        "the geometry between the observer and the subject changed",
        "Distance, angle, height, or position determines apparent size and "
        "direction",
    ),
    (
        "reference",
        "the reference frame around it changed",
        "Nearby objects, background, contrast, and surrounding scale cue how "
        "big or small something looks",
    ),
    (
        "medium",
        "the medium or conditions in between changed",
        "Lighting, atmosphere, weather, haze, and occlusion alter how the "
        "subject is rendered",
    ),
    (
        "sampling",
        "only part of the scene was captured",
        "Framing selects different content, so a subset can look bigger or "
        "smaller than the whole",
    ),
    (
        "real_change",
        "the thing itself genuinely changed",
        "A real increase or decrease in the subject would produce the "
        "difference without any change in how it was observed",
    ),
)

# Everyday causes for everything else.  Each is a *type* of explanation,
# instantiated with the subject actually named in the question.
_GENERAL_CAUSES: Tuple[Tuple[str, str], ...] = (
    (
        "A person acted on {subj}",
        "Someone may have moved, handled, fed, switched, repaired, or damaged "
        "{subj}. Deliberate human action is the most common reason something "
        "changes suddenly.",
    ),
    (
        "The surroundings of {subj} changed",
        "What surrounds {subj} matters: temperature, light, moisture, noise, "
        "power, or another external condition may have shifted and changed how "
        "{subj} behaves.",
    ),
    (
        "{subj} wore out or failed",
        "Parts degrade, settings drift, and components fail. A worn or broken "
        "part changes how {subj} behaves without anyone acting on it.",
    ),
    (
        "{subj} changed over time",
        "Natural processes accumulate - growth, decay, settling, and wear all "
        "produce gradual change in {subj} with no single triggering event.",
    ),
)


def _sentences(text: str) -> List[str]:
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", str(text or "").strip())
        if part.strip()
    ]


def _strip_predicative(text: str) -> str:
    """Drop trailing words that were absorbed while probing for the subject.

    "your refrigerator is" and "the dog keep" lose their verb; the noun
    phrase itself is what an explanation is about.
    """
    while True:
        tail = re.search(r"\s+([A-Za-z][A-Za-z'-]*)$", text)
        if not tail:
            break
        word = tail.group(1)
        if (
            word.lower() in _NP_BLOCK
            or _ACTION_PRED_RE.fullmatch(word)
            or _STATE_RE.fullmatch(word)
        ):
            text = text[: tail.start()].rstrip()
        else:
            break
    return text


def _noun_phrase(sentence: str) -> Optional[Tuple[int, int, str]]:
    """Find the determiner-led noun phrase in ``sentence``.

    Returns (start, end, text), or None.  Expansion follows prepositional
    links only.  One further bare token is absorbed - "an ice cube", "your
    refrigerator is" - but only when a predicate follows it, which is the
    evidence that the phrase really is the subject rather than a verb that
    happens to come next ("A woman | took ...").
    """
    for match in _DETERMINER_RE.finditer(sentence):
        if match.group(1).lower() in _NP_REJECT_HEADS:
            continue
        start, end = match.start(), match.end()
        while True:
            link = _NP_LINK_RE.match(sentence, end)
            if not link:
                break
            if link.group(1).lower() in _NP_REJECT_HEADS:
                break
            end = link.end()

        extended = re.match(r"\s+([A-Za-z][A-Za-z'-]+)", sentence[end:])
        if extended:
            candidate = extended.group(1)
            # A token that is itself a predicate is the verb, not part of the
            # subject: "the office | turned | off".  Only a non-predicate may
            # be absorbed ("an ice cube | hiss").
            if not (
                _ACTION_PRED_RE.fullmatch(candidate)
                or _STATE_RE.fullmatch(candidate)
            ):
                after = sentence[end + extended.end():].lstrip()
                following = re.match(r"([A-Za-z][A-Za-z'-]+)", after)
                if following and (
                    _ACTION_PRED_RE.fullmatch(following.group(1))
                    or _STATE_RE.fullmatch(following.group(1))
                ):
                    end += extended.end()

        text = _strip_predicative(sentence[start:end].strip())
        if not text or len(text.split()) < 2:
            continue
        if text.split()[-1].lower() in _META_HEADS:
            continue
        return start, start + len(text), text
    return None


def _clause_from(sentence: str, phrase: Optional[Tuple[int, int, str]]) -> str:
    """Build the clause an explanation should be about.

    An imperative request ("give three possible explanations for why ...")
    contributes nothing, so start at the noun phrase.  Otherwise keep the
    sentence's own grammar verbatim.
    """
    if _REQUEST_PREFIX_RE.match(sentence) and phrase is not None:
        clause = sentence[phrase[0]:]
    else:
        clause = sentence
    clause = re.sub(r"\s+", " ", clause).strip(" .,;:?!")
    clause = re.sub(r"^why\s+", "", clause, flags=re.IGNORECASE)
    return clause[:1].lower() + clause[1:] if clause else clause


def _parse_scenario(sentences: List[str]) -> Tuple[Optional[str], str]:
    """Return (subject, clause) for the observed change.

    subject is None when the question names no thing, which is the caller's
    signal to refuse rather than to answer about "it".
    """
    # 1. Establish an antecedent from the first sentence that names a thing.
    antecedent: Optional[str] = None
    for sentence in sentences:
        if _REQUEST_PREFIX_RE.match(sentence):
            continue
        phrase = _noun_phrase(sentence)
        if phrase:
            antecedent = phrase[2]
            break

    # 2. Explain the sentence that actually states the change - the LAST one
    #    that carries an action or a state, so a scenario's outcome wins over
    #    its setup ("By Friday it was dead" over "it was healthy on Monday").
    chosen: Optional[str] = None
    for sentence in sentences:
        if _ACTION_PRED_RE.search(sentence) or _STATE_RE.search(sentence):
            chosen = sentence
    if chosen is None:
        for sentence in reversed(sentences):
            if _noun_phrase(sentence):
                chosen = sentence
                break
    if chosen is None:
        return None, ""

    phrase = _noun_phrase(chosen)
    if phrase:
        return phrase[2], _clause_from(chosen, phrase)

    # 3. The outcome sentence referred back with a pronoun ("it was dead").
    #    Resolve it against the established subject instead of answering
    #    about "it".
    if antecedent and _PRONOUN_RE.search(chosen):
        parts = _PRONOUN_RE.split(chosen, maxsplit=1)
        clause = f"{antecedent} {parts[1]}".strip()
        clause = re.sub(r"\s+", " ", clause).strip(" .,;:?!")
        clause = re.sub(r"^why\s+", "", clause, flags=re.IGNORECASE)
        return antecedent, clause[:1].lower() + clause[1:]

    if antecedent:
        return antecedent, _clause_from(chosen, None)
    return None, ""


def _split_clauses(text: str) -> List[str]:
    parts = re.split(r"[.!?;]|,|\s+and\s+|\s+but\s+", str(text or ""))
    return [part.strip() for part in parts if len(part.strip()) > 8]


_GRAPH_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "from",
    "and", "or", "but", "is", "are", "was", "were", "be", "been", "it", "its",
    "this", "that", "these", "those", "as", "by", "into", "onto", "her", "his",
    "their", "our", "your", "my", "he", "she", "they", "we", "you", "i",
    "did", "not", "when", "then", "after", "before", "overnight", "you",
    "wake", "discover", "keep", "puts", "put", "give", "list",
    # States describe the symptom, they do not name an entity.  Looking
    # "off" up in the graph matched "offset" and "CAP theorem", which would
    # have attributed a dependency to an unrelated node.
    "warm", "cold", "hot", "off", "on", "dead", "alive", "empty", "full",
    "broken", "dark", "wet", "dry", "frozen", "slow", "fast", "quiet",
    "loud", "blank", "drained", "missing", "gone", "late", "stuck",
    "open", "closed", "shut", "failed", "working", "charging", "charged",
}

# Relations that read as "X needs Y".  Forward: X requires/depends_on/uses Y.
# Reverse: Y powers/supplies X, so X depends on Y.
_NEEDS_FORWARD = {"requires", "depends_on", "uses"}
_NEEDS_REVERSE = {"powers", "supplies", "provides", "feeds"}


def _find_mind() -> Any:
    """Reach the owning NoeticMind through the call stack.

    ``generate_possible_explanations`` is invoked from
    ``NoeticMind.reason_from_prompt_fallback``.  Reading that frame's ``self``
    lets this module see the knowledge graph without editing any other file.
    Any failure simply skips the graph step.
    """
    frame = inspect.currentframe()
    try:
        depth = 0
        while frame is not None and depth < 15:
            candidate = frame.f_locals.get("self")
            if candidate is not None:
                memory = getattr(candidate, "memory", None)
                if memory is not None and hasattr(memory, "lattice"):
                    return candidate
            frame = frame.f_back
            depth += 1
    except Exception:
        return None
    return None


def _resolve_nodes(mind: Any, phrase: str) -> List[Any]:
    """Match a symptom phrase against the lattice by whole words."""
    words = [
        word
        for word in re.findall(r"[a-z]+", phrase.lower())
        if word not in _GRAPH_STOPWORDS and len(word) > 2
    ]
    if not words:
        return []
    lattice = mind.memory.lattice
    resolved = []
    for node in lattice.all_nodes():
        blob = f"{node.id} {node.label}".replace("_", " ").lower()
        # Whole words only: a prefix match let "off" hit "offset".
        if any(re.search(rf"\b{re.escape(word)}\b", blob) for word in words):
            resolved.append(node)
    return resolved


def _graph_shared_dependency(mind: Any, symptoms: List[str]) -> Optional[str]:
    """Find one thing that every symptom's entity depends on.

    This is the knowledge-graph half of the answer: if the graph records that
    each affected thing needs the same input, the intersection of their
    ``requires``/``depends_on`` targets *is* the common cause, derived from
    structure rather than from wording.
    """
    lattice = mind.memory.lattice
    edges = list(lattice.all_edges())
    by_id = {node.id: node for node in lattice.all_nodes()}

    dependency_sets: List[set] = []
    for phrase in symptoms:
        nodes = _resolve_nodes(mind, phrase)
        if not nodes:
            continue
        needed: set = set()
        for node in nodes:
            for edge in edges:
                if edge.source == node.id and edge.relation in _NEEDS_FORWARD:
                    needed.add(edge.target)
                elif edge.target == node.id and edge.relation in _NEEDS_REVERSE:
                    needed.add(edge.source)
        if needed:
            dependency_sets.append(needed)

    if len(dependency_sets) < 2:
        return None
    common = set.intersection(*dependency_sets)
    if not common:
        return None
    labels = [
        by_id[key].label for key in sorted(common) if key in by_id
    ]
    return labels[0] if labels else None


def _graph_cause_answer(dependency: str, symptoms: List[str]) -> str:
    """Render a shared dependency found in the graph, with its reasoning."""
    lines = [
        f"**Most Likely Explanation: a failure of {dependency}.**",
        "",
        f"{len(symptoms)} separate observations point at the same shared "
        f"cause - they all depend on {dependency}:",
        "",
    ]
    for index, clue in enumerate(symptoms, 1):
        lines.append(f"  {index}. *{clue}* - depends on {dependency}.")
    lines.append("")
    lines.append(
        f"A fault in any one of them would explain one observation, not all "
        f"{len(symptoms)}. The single input they share is **{dependency}**, so "
        f"its absence explains every clue at once."
    )
    lines.append("")
    lines.append(
        f"To confirm: check whether {dependency} is present for all of them."
    )
    return "\n".join(lines)


def _integrate_common_cause(clauses: List[str]) -> Optional[str]:
    """Turn several simultaneous clues into the single cause that covers them.

    This is what answers "fridge is warm, lights are off, phone did not
    charge - what is the most likely explanation?" with *power outage*: the
    code never mentions a fridge, it counts how many independent clues each
    shared dependency explains and takes the winner.
    """
    clues = [c for c in clauses if _STATE_RE.search(c)]
    if len(clues) < 2:
        return None
    if not any(_STRONG_CLUE_RE.search(c) for c in clues):
        # Every clue is a plain "off" state, which is normal for many devices.
        return None

    ranked: List[Tuple[int, Tuple]] = []
    for dep in _DEPENDENCIES:
        hits = [c for c in clues if dep[4].search(c)]
        if len(hits) >= 2:
            ranked.append((len(hits), dep))
    if not ranked:
        return None

    ranked.sort(key=lambda item: item[0], reverse=True)
    best_n, dep = ranked[0]
    _key, cause_phrase, dependency, confirm, pattern = dep

    lines = [
        f"**Most Likely Explanation: {cause_phrase}.**",
        "",
        f"{best_n} separate observations point at the same shared cause - "
        f"{dependency}:",
        "",
    ]
    for index, clue in enumerate(clues, 1):
        if pattern.search(clue):
            note = f"consistent with {cause_phrase}"
        else:
            note = "a separate detail this does not account for"
        lines.append(f"  {index}. *{clue}* - {note}.")
    lines.append("")
    lines.append(
        f"A fault in any one of these would explain one clue, not all "
        f"{len(clues)}. The simplest cause that covers every clue is the input "
        f"they all depend on: **{dependency}**."
    )
    lines.append("")
    lines.append(f"To confirm: {confirm}.")
    if len(ranked) > 1:
        runner = ranked[1][1]
        lines.append(
            f"Runner-up if that checks out: {runner[1]} ({runner[2]} would also "
            "fit part of the pattern)."
        )
    return "\n".join(lines)


def _changed_factors(sentences: List[str]) -> List[str]:
    """Collect what the scenario says was different the second time."""
    change_re = re.compile(
        r"\b(?:later|then|next|afterwards?|after|again|moved|changed|switched|"
        r"replaced|used|another|different|second|opposite|new)\b",
        re.IGNORECASE,
    )
    factors: List[str] = []
    for sentence in sentences:
        if change_re.search(sentence) and not _ACTION_PRED_RE.search(sentence):
            cleaned = re.sub(r"\s+", " ", sentence).strip(" .,;:")
            if 3 < len(cleaned) <= 160 and cleaned not in factors:
                factors.append(cleaned)
    return factors[:3]


def _requested_count(text: str) -> int:
    match = _COUNT_RE.search(str(text or ""))
    if not match:
        return 3
    token = match.group(1).lower()
    if token.isdigit():
        return max(1, min(int(token), 6))
    return _COUNT_WORDS.get(token, 3)


def _lower_subject(subject: str) -> str:
    """Subjects come from a determiner-led phrase, so they are safe to
    lowercase when quoted mid-sentence ("on the plant", not "on The plant")."""
    return subject[:1].lower() + subject[1:] if subject else subject


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _perception_answer(
    subject: str,
    clause: str,
    factors: List[str],
    count: int,
    photo_context: bool,
) -> str:
    lines = [f"**Possible Explanations for Why {clause}**", ""]
    causes = list(_PERCEPTION_CAUSES)
    if not photo_context:
        # No camera involved: framing/sampling talk would be misleading.
        causes = [c for c in causes if c[0] != "sampling"]
    selected = causes[: max(1, min(count, len(causes)))]
    for index, (key, mechanism, detail) in enumerate(selected, 1):
        lines.append(f"  {index}. **{mechanism.title()}.** {detail}")
        lines.append(
            f"     - Here that means a change in **{key.replace('_', ' ')}** "
            f"could be why {clause}."
        )
        if factors:
            lines.append(
                f"     - Scenario detail worth checking: "
                f"*{factors[(index - 1) % len(factors)]}*"
            )
    if count > len(causes):
        lines.append(
            f"  {count}. **Interaction of the above.** More than one of these "
            "acting together usually produces the largest apparent difference."
        )
    lines.append("")
    subject = _lower_subject(subject)
    if photo_context:
        lines.append(
            f"To separate them, compare {subject} against a fixed reference in "
            "both observations and check whether the capture setup itself changed."
        )
    else:
        lines.append(
            f"To separate them, measure {subject} against a fixed reference in "
            "both observations instead of judging it by eye."
        )
    return "\n".join(lines)


def _general_answer(
    subject: str,
    clause: str,
    factors: List[str],
    count: int,
) -> str:
    subject = _lower_subject(subject)
    lines = [f"**Possible Explanations for Why {clause}**", ""]
    selected = _GENERAL_CAUSES[: max(1, min(count, len(_GENERAL_CAUSES)))]
    for index, (mechanism, detail) in enumerate(selected, 1):
        lines.append(
            f"  {index}. **{_sentence_case(mechanism.format(subj=subject))}.** "
            f"{_sentence_case(detail.format(subj=subject))}"
        )
        if factors:
            lines.append(
                f"     - Scenario detail worth checking: "
                f"*{factors[(index - 1) % len(factors)]}*"
            )
    if count > len(_GENERAL_CAUSES):
        lines.append(
            f"  {count}. **More than one of the above.** Several of these can "
            f"act on {subject} at the same time."
        )
    lines.append("")
    lines.append(
        f"To narrow it down, check who had access to {subject}, what changed "
        "around it, and whether the change was sudden or gradual."
    )
    return "\n".join(lines)


def generate_possible_explanations(text: str, mind: Any = None) -> Optional[str]:
    """Return a structured explanation, or None if called outside Core or not an explanation request."""
    from ..cognitive_architecture import ensure_core_cycle

    if mind is None or not ensure_core_cycle(mind, "OpenExplanationReasoner", "explain"):
        return None
    raw = str(text or "").strip()
    if not raw or "\n\n" in raw:
        return None
    low_oe = raw.lower()
    if any(k in low_oe for k in ("alternative explanations", "increase together", "rise together", "move together", "causing the other", "correlated")):
        return None
    if not _EXPLANATION_REQUEST_RE.search(raw):
        # Bare "Why ..." questions only trigger the diagnostic cause template
        # when something broke / stopped working / malfunctioned.
        if not (re.search(r"\bwhy\b", raw, re.IGNORECASE) and _MALFUNCTION_RE.search(raw)):
            return None

    sentences = _sentences(raw)

    # Two or more symptoms: look for one thing they all depend on, before the
    # four general causes get a turn.  The knowledge graph is consulted first,
    # because a recorded dependency is evidence; only when the graph has no
    # such record do we fall back to the general dependency model.
    symptoms = [clause for clause in _split_clauses(raw) if _STATE_RE.search(clause)]
    if len(symptoms) >= 2:
        mind = _find_mind()
        if mind is not None:
            dependency = _graph_shared_dependency(mind, symptoms)
            if dependency:
                return _graph_cause_answer(dependency, symptoms)
        integrated = _integrate_common_cause(symptoms)
        if integrated:
            return integrated

    subject, clause = _parse_scenario(sentences)

    if not subject or not clause:
        # No thing was named.  Saying "it changed" here would be an answer to
        # a question nobody asked, so refuse honestly instead.
        return (
            "I can't tell which thing you're asking about, so I won't guess at "
            "causes. Name the subject in the question - for example *the plant "
            "stopped growing* - and I'll list possible explanations for that."
        )

    factors = _changed_factors(sentences)
    count = _requested_count(raw)

    if _PERCEPTION_RE.search(raw):
        return _perception_answer(
            subject, clause, factors, count, bool(_PHOTO_RE.search(raw))
        )
    return _general_answer(subject, clause, factors, count)
