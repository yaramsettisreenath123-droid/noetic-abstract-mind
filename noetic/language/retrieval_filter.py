"""Retrieval hygiene, metadata filtering, QA sanitization, and candidate arbitration."""

from __future__ import annotations

import re
from typing import Callable, Optional, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from ..memory.models import ConceptNode


METADATA_DOMAINS = (
    "provenance",
    "epistemic_evidence",
    "dataset_catalog",
    "internal_system",
)

METADATA_ID_PREFIXES = (
    "evidence_",
    "belief_",
    "src_",
    "source_",
    "arch_",
    "dataset_",
    "benchmark_",
    "qa_15k_",
    "sw_app_",
    "world_everything_",
    "nani_50k_",
    "gk_",
    "dsom_",
    "hi_",
    "swe_",
    "sem_",
    "ast_fn_",
    "ast_mod_",
)

DIRECT_QA_EXCLUSIONS = (
    "weather",
    "forecast",
    "time",
    "date",
    "day",
    "my name",
    "remember",
    "about me",
    "quarantine",
    "trustworthy",
    "contradiction",
    "my goal",
    "your goal",
    "active goal",
    "main goal",
    "primary goal",
    "sub-goal",
    "subgoal",
    "knowledge gap",
    "investigated",
    "uncertain",
    "assess yourself",
    "self-assessment",
    "your architecture",
    "your design",
    "going to reach",
    "will you achieve",
    "what do you think of me",
    "what am i like",
    "describe me",
    "what interests do i",
    "what do you think about my ideas",
    "what do you think of my ideas",
    "what patterns do you notice",
    "patterns about me",
    "what is my favorite",
    "in your mind",
    "on your mind",
    "issue you dealing with",
    "issue are you dealing with",
    "problems are you dealing with",
    "know what you are doing",
    "know what your doing",
    "my last question",
    "talking about right now",
    "do i like",
    "do i prefer",
    "who has the ",
    "where does ",
    "one by one",
    "explain each",
    "break it down",
)

_CONTAMINATED_SNIPPETS = (
    "you will be shown several examples",
    "psych101_hf_trials",
    "may refer to:",
    "oh noy, do you eat bugs",
)


def is_metadata_node(node: "ConceptNode") -> bool:
    """Return True if a ConceptNode is internal provenance/ontology metadata rather than user-facing knowledge."""
    return node.domain in METADATA_DOMAINS or node.id.startswith(METADATA_ID_PREFIXES)


def is_direct_qa_excluded(lower: str) -> bool:
    """Return True when a query should bypass direct_qa lookup and route to specialized/dialogue handlers."""
    return any(k in lower for k in DIRECT_QA_EXCLUSIONS)


def sanitize_qa_text(text: str) -> str:
    """Strip internal storage wrappers (raw Q:/A:, [FACT | ...], memory-recall preambles) from a QA answer."""
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"^From what I recall in my memory:\s*", "", cleaned, flags=re.IGNORECASE)
    qa_match = re.match(r"^Q:\s*.*?\bA:\s*(.+)$", cleaned, flags=re.DOTALL)
    if qa_match:
        cleaned = qa_match.group(1).strip()
    cleaned = re.sub(r'"Q:\s*[^"]*?\bA:\s*([^"]+)"', r'"\1"', cleaned)
    cleaned = re.sub(r"\bQ:\s*[^\n]*?\bA:\s*", "", cleaned)
    cleaned = re.sub(r"\[FACT\s*\|\s*[^\]]+\]\s*", "", cleaned)
    cleaned = re.sub(r"\s*\(Wikipedia\s*\([^)]+\)\)\s*$", "", cleaned).strip()
    return cleaned


def _key_terms_covered(q_terms: Set[str], cand_terms: Set[str]) -> bool:
    """Require key content words from the query to be covered (not just one shared word)."""
    if not q_terms:
        return False
    matched = len(q_terms & cand_terms)
    if len(q_terms) <= 3:
        return matched == len(q_terms)
    return matched >= max(3, (len(q_terms) * 3 + 3) // 4)


def _matches_answer_type(query_low: str, candidate: str) -> bool:
    """Ensure candidate matches expected answer type for where/who/yes-no questions."""
    q = query_low.strip()
    cand_low = candidate.lower().strip()
    if not cand_low or cand_low.endswith("?"):
        return False
    if re.match(r"^(?:where|in\s+which\s+place|which\s+location)\b", q):
        has_loc = bool(
            re.search(
                r"\b(?:in|on|at|inside|under|behind|beside|near|above|below|outside|into|onto|to|from)\s+"
                r"(?:the\s+|a\s+|an\s+|my\s+)?[a-z0-9]",
                cand_low,
            )
            or re.search(r"\b(?:located|lives|parked|placed|put|moved|stored|hidden|found|kept|sits|rests)\b", cand_low)
            or re.search(r"[a-z]+\s*\([^)]+\)", cand_low)
        )
        return has_loc
    if re.match(r"^who\b", q):
        has_person = bool(
            re.search(r"\s[A-Z][a-z]{1,25}\b", candidate)
            or re.match(
                r"^[A-Z][a-z]{1,25}\s+(?:is|was|are|were|has|had|did|does|said|says|thinks?|believes?|put|placed|moved|won|wrote|founded|invented|discovered)\b",
                candidate.strip(),
            )
            or re.match(
                r"^(?:the|a|an|my)\s+[a-z][a-z0-9 _-]{1,25}\s+[a-z]{2,20}\b",
                cand_low,
            )
            or re.search(
                r"\b(?:he|she|they|i|my|his|her|their|person|someone|somebody|man|woman|boy|girl|"
                r"doctor|nurse|captain|sailor|pilot|mechanic|chef|baker|teacher|student|"
                r"brother|sister|friend|cousin|mentor|mother|father|parent|author|president|"
                r"mayor|king|queen|leader|founder|inventor|scientist|artist)\b",
                cand_low,
            )
        )
        return has_person
    return True


def arbitrate_candidate(
    user_text: str,
    candidate: str,
    strip_prefix_fn: Callable[[str], str],
    normalize_fn: Callable[[str], str],
    stopwords: Set[str],
) -> bool:
    """Reject dataset prompt leaks, partial single-word overlaps, and answer-type mismatches."""
    if not candidate or not candidate.strip():
        return False
    cand_low = candidate.lower()
    if any(snippet in cand_low for snippet in _CONTAMINATED_SNIPPETS):
        return False
    subj = strip_prefix_fn(normalize_fn(user_text)).strip(" ?!.,")
    subj_terms = {
        _fact_term(w)
        for w in re.findall(r"[a-z0-9]+", subj)
        if len(w) >= 3 and w not in stopwords
    }
    if not subj_terms:
        return False
    cand_words = set(re.findall(r"[a-z0-9]+", cand_low))
    cand_terms = {_fact_term(w) for w in cand_words}
    if not _key_terms_covered(subj_terms, cand_terms):
        return False
    # If the question explicitly names a subject entity (e.g. "Does a sparrow...", "Where does Priya..."),
    # that subject must appear in the candidate so generic word overlap cannot leak unrelated facts.
    m_qsubj = re.match(
        r"^(?:does|do|did|is|are|was|were|has|have|can|where\s+(?:does|did|is|are)|what\s+(?:is|are|color|colour)\s+)"
        r"(?:a|an|the|my)?\s*([a-z][a-z0-9_-]{2,25})(?:'s)?\b",
        user_text.strip().lower(),
    )
    if m_qsubj:
        q_ent = _fact_term(m_qsubj.group(1))
        if q_ent not in stopwords and q_ent not in cand_terms:
            return False
    if "coding" in subj_terms and "encoding" in cand_words and "coding" not in cand_words:
        return False
    if not _matches_answer_type(user_text.lower(), candidate):
        return False
    return True


_USER_FACT_STOPWORDS = {
    "what", "who", "where", "when", "which", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "tell", "me", "about",
    "do", "does", "did", "can", "you", "know", "called", "named",
}


def _fact_term(term: str) -> str:
    if term.endswith("ied") and len(term) > 4:
        return term[:-3] + "y"
    if term.endswith("ed") and len(term) > 4:
        return term[:-2]
    if term.endswith("s") and len(term) > 3:
        return term[:-1]
    return term


def find_user_taught_claim(world_state, lower: str) -> Optional[str]:
    """Return the most relevant user-taught claim (with 2-hop chaining across user claims) for a factual query."""
    if not world_state or not getattr(world_state, "epistemic_log", None):
        return None
    q_terms = {
        _fact_term(w) for w in re.findall(r"[a-z0-9]+", lower)
        if w not in _USER_FACT_STOPWORDS and (len(w) >= 3 or w in ("x", "y", "z"))
    }
    if not q_terms:
        return None

    user_claims: list[str] = []
    seen_claims: set[str] = set()
    for rec in reversed(world_state.epistemic_log):
        src = (getattr(rec, "source", "") or "").lower()
        if "user" not in src:
            continue
        claim = (getattr(rec, "claim", "") or "").strip()
        c_low = claim.lower()
        if (
            not claim
            or claim.endswith("?")
            or re.match(r"^(?:ok\s+|okay\s+)?(?:what|wht|wat|who|where|when|why|how|hw)\s+(?:is|are|was|were|do|does|did|can)\b", c_low)
            or ("user-provided statement" in src and any(rel in c_low for rel in (" causes ", " triggers ", " inhibits ", " reinforces ", " contradicts ")))
        ):
            continue
        is_personal_pref = bool(re.search(r"\b(?:my\s+favorite|i\s+like|i\s+love|i\s+prefer|my\s+name|i\s+live\s+in)\b", c_low))
        query_asks_personal = bool(re.search(r"\b(?:my|favorite|prefer|i\s+like|did\s+i\s+say|did\s+i\s+share|about\s+me)\b", lower))
        if is_personal_pref and not query_asks_personal:
            continue
        if not query_asks_personal and any(
            bk in c_low for bk in ("swe-bench", "benchmark", "instances (", "repositories)", "regression bug", "ecosystem food webs")
        ):
            continue
        if not query_asks_personal and len(q_terms) == 1 and len(claim.split()) > 14:
            _qt = next(iter(q_terms))
            if not re.match(rf"^(?:a\s+|an\s+|the\s+)?{re.escape(_qt)}\s+(?:is|are|refers?\s+to|means?)\b", c_low):
                continue
        if c_low not in seen_claims:
            seen_claims.add(c_low)
            user_claims.append(claim)

    best_score = 0.0
    best_idx = -1
    best_claim: Optional[str] = None
    best_overlap: set[str] = set()
    for idx, claim in enumerate(user_claims):
        c_terms = {
            _fact_term(w)
            for w in re.findall(r"[a-z0-9]+", claim.lower())
        }
        overlap = q_terms & c_terms
        if not overlap:
            continue
        if len(q_terms) == 1 and len(next(iter(overlap))) < 4:
            continue
        score = len(overlap) / max(1, len(q_terms)) + (0.001 / (idx + 1))
        if score > best_score:
            best_score = score
            best_idx = idx
            best_claim = claim
            best_overlap = overlap

    if not best_claim:
        return None

    # 2-hop chaining: if query still has unmatched terms (e.g. "city" in "What city is on the moon of Planet X?"),
    # bridge via entities introduced in hop 1 (e.g. "Nara" -> "Nara contains a city called Helios.")
    unmatched = q_terms - best_overlap
    if unmatched:
        hop1_terms = {
            _fact_term(w)
            for w in re.findall(r"[a-z0-9]+", best_claim.lower())
            if w not in _USER_FACT_STOPWORDS and len(w) >= 3
        } - q_terms
        for idx2, claim2 in enumerate(user_claims):
            if idx2 == best_idx:
                continue
            c2_terms = {
                _fact_term(w)
                for w in re.findall(r"[a-z0-9]+", claim2.lower())
            }
            if (hop1_terms & c2_terms) and (unmatched & c2_terms):
                if _matches_answer_type(lower, claim2):
                    return f"{claim2} (via: {best_claim})"
        return None

    if not _key_terms_covered(q_terms, best_overlap):
        return None
    if not _matches_answer_type(lower, best_claim):
        return None
    return best_claim


_LEAK_SIGNATURES = (
    "psych101_hf_trials",
    "you will be shown several examples",
    "oh noy, do you eat bugs",
    "in your mind (bryan ferry",
)


def validate_final_reply(user_text: str, reply: str) -> str:
    """Final self-check layer: sanitize storage wrappers and block obvious retrieval contamination."""
    if not reply:
        return reply
    cleaned = sanitize_qa_text(reply)
    low = cleaned.lower()
    if any(sig in low for sig in _LEAK_SIGNATURES):
        return (
            "I retrieved a noisy memory that doesn't directly answer your question. "
            "Could you rephrase or teach me the specific fact you're looking for?"
        )
    return cleaned


# Turns that are pure conversation: greetings, welfare checks, thanks, and
# first-person social statements.  Their correct replies are short and rarely
# repeat the question's words, so lexical overlap is the wrong gate.
_SOCIAL_TURN_RE = re.compile(
    r"^(?:"
    r"hi+|hello+|hey+|yo|hru|thanks?|thank\s+you"
    r"|good\s+(?:morning|afternoon|evening)"
    r"|how\s+(?:are|r)\s+\w{1,5}"
    r"|what\s+(?:are|is)\s+you\s+(?:doing|up\s+to)"
    r"|what(?:'s|\s+is)\s+(?:my|the)\s+name"
    r"|(?:what|how)\s+about\s+(?:u|you)"
    r"|i\s+(?:agree|disagree|see|don'?t\s+know)"
    r"|i\s+(?:am|'m|im|feel|am\s+feeling)"
    r")\b[^.!?\n]{0,60}$",
    re.IGNORECASE,
)


def is_social_turn(text: str) -> bool:
    """Return whether a turn is conversational rather than a knowledge request."""
    clean = str(text or "").strip()
    if not clean or "\n" in clean:
        return False
    return bool(_SOCIAL_TURN_RE.match(clean))


# Imperative requests.  These ask for reasoning rather than asserting a fact,
# so they are never a premise themselves ("Give three possible explanations.").
_REQUEST_START_RE = re.compile(
    r"^(?:please\s+)?(?:give|list|provide|suggest|name|offer|explain|describe|"
    r"compare|summarize|define|show|tell\s+me|calculate|compute|derive|prove|"
    r"find|determine|identify|check|verify|rank|order|solve|answer|state|"
    r"write|say|think|recall|remember|note)\b",
    re.IGNORECASE,
)

# A premise asserts a relation, a membership, a comparison, or a change - it
# supplies the facts a question will reason over.  Ordinary content verbs are
# deliberately absent: a sentence like "the report was published in 1998" is
# background, not a premise for anything asked afterwards.
_PREMISE_RE = re.compile(
    r"\b(?:is|are|was|were|am)\b"
    r"|\b(?:has|have|had|contains?|holds?|owns?|needs?|requires?|uses?|"
    r"can|cannot|can't|could|must|should|enables?|prevents?|causes?|implies?|"
    r"learns?|learned|discovers?|discovered|observes?|observed|notices?|noticed|"
    r"remembers?|remembered|recalls?|recalled|believes?|believed|expects?|"
    r"produces?|produced|makes?|made|creates?|created|increases?|increased|"
    r"decreases?|decreased|reduces?|reduced|raises?|raised|lowers?|lowered|"
    r"changes?|changed|alters?|altered|modifies?|modified|travels?|traveled|"
    r"moves?|moved|drives?|drove|walks?|walked|flows?|flowed|supports?|supported)\b"
    r"|\b(?:gave|give|gives|put|puts|placed|place|kept|keep|"
    r"stored|store|lives|live|located|remains?|stays?|belongs?)\b"
    r"|\b(?:older|younger|taller|shorter|larger|smaller|bigger|heavier|lighter|"
    r"faster|slower|higher|lower|before|after|than)\b"
    r"|\b[a-z0-9_]+\s*(?:>=|<=|>|<)\s*[a-z0-9_]+",
    re.IGNORECASE,
)

# A turn is self-contained when it carries its own premises in one sentence
# and asks about them in another.  Retrieval has nothing to add to such a
# turn, and a stale hit carried over from an earlier turn would be actively
# wrong, so these prompts must be reasoned over directly.
def is_self_contained_reasoning(text: str) -> bool:
    """Return whether the prompt supplies the premises it asks us to reason over."""
    clean = str(text or "").strip()
    if not clean:
        return False
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", clean)
        if part.strip()
    ]
    if len(sentences) < 2:
        # A plain single question ("What is the capital of France?") has no
        # premise of its own.  A conditional/hypothetical question supplies
        # its premise in the same sentence, so it is self-contained.
        return bool(
            re.match(r"^\s*(?:if|suppose|assume|imagine|given)\b", clean, re.IGNORECASE)
            and len(clean.split()) >= 5
            and ("?" in clean or _REQUEST_START_RE.match(clean))
        )
    has_premise = False
    has_request = False
    for sentence in sentences:
        # Conditional/hypothetical premises can be the same sentence as the
        # question ("If X requires Y, does Y automatically make X?").  Read
        # the premise clause before treating the sentence as only a request.
        starts_cond = bool(re.match(r"^\s*(?:if|suppose|imagine|assume|given|consider)\b", sentence, re.IGNORECASE))
        if starts_cond and len(sentence.split()) >= 4:
            has_premise = True
        # The request may be interrogative ("Is Felix an animal?") or
        # imperative ("Give three possible explanations."), so both count.
        if "?" in sentence or _REQUEST_START_RE.match(sentence):
            has_request = True
            continue
        if len(sentence.split()) >= 3 and (_PREMISE_RE.search(sentence) or starts_cond):
            has_premise = True
    if has_premise and has_request:
        return True

    # A single conditional sentence can carry its own premise plus question.
    if len(sentences) == 1:
        if re.match(r"^\s*(?:if|suppose|assume|imagine|given)\b", clean, re.IGNORECASE) and (
            "?" in clean or _REQUEST_START_RE.match(clean)
        ):
            return True
        return False

    # Two linked requests about named concepts ("Explain how A and B are
    # similar. Identify one difference that limits the analogy.") need the
    # same reasoning turn even though neither sentence alone states a fact.
    if has_request and re.search(
        r"\b(?:explain|describe|compare|analy[sz]e|identify|state)\b[^.?!]*\b(?:similar|analog|difference|distinction|connection|relationship|like)\b",
        clean,
        re.IGNORECASE,
    ):
        return True
    return False

_RESPONSE_RELEVANCE_STOPWORDS = {
    "what", "who", "where", "when", "why", "how", "which", "is", "are",
    "was", "were", "do", "does", "did", "can", "could", "would", "should",
    "will", "the", "a", "an", "of", "in", "on", "at", "to", "for", "with",
    "from", "by", "about", "and", "or", "not", "this", "that", "it", "my",
    "your", "their", "be", "have", "has", "had", "please", "you", "me",
    "we", "they", "he", "she", "i", "tell", "show", "explain", "describe",
    "list", "give", "find", "use", "used", "based", "facts", "evidence",
}


# Introspection questions are answered from live workspace/executive state, so a
# lexical overlap test between the question and the answer is the wrong check:
# "what is your active goal?" and "No active goal is set yet" share no content
# nouns even though the answer is exactly right.
_META_INTROSPECTION_RE = re.compile(
    r"\bassess\s+yourself\b"
    r"|\bwhat\s+do\s+you\s+think\s+of\s+me\b"
    r"|\bwhat\s+(?:is|'s)\s+(?:my|your|our|the)\s+(?:\w+\s+)?goal\b"
    r"|\bwhat\s+should\s+(?:i|we)\s+focus\s+on\s+next\b"
    r"|\bwhy\s+does\s+(?:it|that|the\s+goal|my\s+goal)\s+matter\b"
    r"|\bwhat\s+are\s+we\s+working\s+on\b"
    r"|\byour\s+(?:own\s+)?architecture\b"
    r"|\bhow\s+are\s+you\s+(?:built|designed|structured)\b"
    r"|\bgoing\s+to\s+reach\b"
    r"|\b(?:knowledge|capability)\s+gaps?\b"
    r"|\bwhat\s+don'?t\s+you\s+know\b"
    r"|\bwhat\s+questions?\s+should\s+(?:be\s+investigated|i|we)\b"
    r"|\bwhich\s+sub[- ]?goal\s+should\s+(?:i|we)\s+prioritize\b"
    r"|\bmy\s+biggest\s+strength\b"
    r"|\bwhat\s+am\s+i\s+like\b"
    r"|\bdescribe\s+me\b",
    re.IGNORECASE,
)


def is_meta_introspection(user_text: str) -> bool:
    """Return whether a turn is a live self-model or architecture question."""
    return bool(_META_INTROSPECTION_RE.search(user_text or ""))


def is_response_relevant(user_text: str, reply: str) -> bool:
    """Reject final responses with no meaningful lexical connection to the active turn."""
    if not reply or any(
        signature in reply.lower() for signature in _LEAK_SIGNATURES
    ):
        return False
    if is_meta_introspection(user_text):
        return True
    # Social/small-talk turns are answered from persona state, not from topic
    # overlap.  "how are yoiu" and a "thinking clearly" reply share no content
    # words, but the reply is exactly right.
    if _SOCIAL_TURN_RE.match((user_text or "").strip().lower()):
        return True
    if "Epistemic Status & Investigation" in reply:
        return True
    reply_lower = reply.lower()
    if "learning is disabled" in reply_lower:
        return True
    if "confidence:" in reply_lower and "reasoning trace:" in reply_lower:
        return True
    # A bare numeric result is acceptable for a calculation prompt; digits alone do not establish relevance.
    if (
        re.search(r"\b(?:calculate|compute|what\s+is|how\s+much|how\s+many|solve)\b", user_text, re.I)
        and re.search(r"\d", user_text)
        and re.fullmatch(r"\s*[\*`_]*\s*-?\d+(?:\.\d+)?(?:\s*%?)\s*[\*`_.,! ]*\s*", reply)
    ):
        return True

    def _norm_term(term: str) -> str:
        # Cheap plural stemming so "Sources ... Contradictions" matches
        # "sources ... contradictions" without a full NLP dependency.
        if len(term) > 3 and term.endswith("ies"):
            return term[:-3] + "y"
        if len(term) > 3 and term.endswith("es") and term[-3] in "sxzh":
            return term[:-2]
        if len(term) > 2 and term.endswith("s") and not term.isdigit():
            return term[:-1]
        return term

    query_terms = {
        _norm_term(term)
        for term in re.findall(r"[a-z0-9]+", (user_text or "").lower())
        if (len(term) > 2 or term.isdigit())
        and term not in _RESPONSE_RELEVANCE_STOPWORDS
    }
    query_terms = {
        {"kidney": "kidney", "anotomy": "anatomy"}.get(term, term)
        for term in query_terms
    }
    if not query_terms:
        return True
    reply_terms = {
        _norm_term(term) for term in re.findall(r"[a-z0-9]+", reply.lower())
    }
    overlap = query_terms & reply_terms
    required = 1 if len(query_terms) <= 3 else max(2, (len(query_terms) + 7) // 8)
    return len(overlap) >= required


_REL_STOPWORDS = {
    "what", "who", "where", "when", "why", "how", "which", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "would", "should", "will", "the", "a", "an",
    "of", "in", "on", "at", "to", "for", "with", "from", "by", "about", "and", "or",
    "not", "this", "that", "it", "my", "your", "their", "be", "have", "has", "had",
}


def score_retrieval_relevance(query: str, passage: str) -> float:
    """Compute query-to-passage content-term coverage score (0.0 - 1.0)."""
    q_terms = {
        w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())
        if w not in _REL_STOPWORDS
    }
    if not q_terms:
        return 1.0
    p_low = (passage or "").lower()
    p_terms = set(re.findall(r"[a-z0-9]{3,}", p_low))
    if not p_terms:
        return 0.0
    matched = sum(1 for qt in q_terms if qt in p_terms or any(qt in pt for pt in p_terms))
    return round(matched / len(q_terms), 3)


def filter_relevant_passages(
    query: str,
    passages: List[Any],
    min_relevance: float = 0.25,
) -> List[Any]:
    """Filter retrieved passages/tuples so off-topic hits and ungrounded entity matches are dropped."""
    # Identify capitalized target entities beyond the sentence-initial word (e.g., Xarvonia, Mars)
    words = (query or "").strip().split()
    target_entities = [
        re.sub(r"[^a-zA-Z0-9]", "", w).lower()
        for w in words[1:]
        if len(w) >= 3 and w[0].isupper()
    ]
    kept: List[Any] = []
    for item in passages or []:
        text = item[1] if isinstance(item, (tuple, list)) and len(item) >= 2 else str(item)
        t_low = text.lower()
        if target_entities and not all(ent in t_low for ent in target_entities):
            continue
        if score_retrieval_relevance(query, text) >= min_relevance:
            kept.append(item)
    return kept
