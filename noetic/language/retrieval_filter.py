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


def arbitrate_candidate(
    user_text: str,
    candidate: str,
    strip_prefix_fn: Callable[[str], str],
    normalize_fn: Callable[[str], str],
    stopwords: Set[str],
) -> bool:
    """Reject dataset prompt leaks and zero-subject-overlap candidates."""
    if not candidate or not candidate.strip():
        return False
    cand_low = candidate.lower()
    if any(snippet in cand_low for snippet in _CONTAMINATED_SNIPPETS):
        return False
    subj = strip_prefix_fn(normalize_fn(user_text)).strip(" ?!.,")
    subj_terms = {w for w in re.findall(r"[a-z0-9]+", subj) if len(w) > 3 and w not in stopwords}
    if not subj_terms:
        return False
    cand_words = set(re.findall(r"[a-z0-9]+", cand_low))
    if any(
        user_text.lower().strip().startswith(p)
        for p in ("what is ", "what are ", "who is ", "what do you think", "what do think", "tell me about ")
    ):
        if not (subj_terms & cand_words):
            return False
        if "coding" in subj_terms and "encoding" in cand_words and "coding" not in cand_words:
            return False
    elif not any(t[:4] in cand_low for t in subj_terms):
        return False
    return True


_USER_FACT_STOPWORDS = {
    "what", "who", "where", "when", "which", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "tell", "me", "about",
    "do", "does", "did", "can", "you", "know", "called", "named",
}


def find_user_taught_claim(world_state, lower: str) -> Optional[str]:
    """Return the most relevant user-taught claim (with 2-hop chaining across user claims) for a factual query."""
    if not world_state or not getattr(world_state, "epistemic_log", None):
        return None
    q_terms = {
        w for w in re.findall(r"[a-z0-9]+", lower)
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
        c_terms = set(re.findall(r"[a-z0-9]+", claim.lower()))
        overlap = q_terms & c_terms
        if not overlap:
            continue
        if len(q_terms) >= 2 and len(overlap) < 2:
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
            w for w in re.findall(r"[a-z0-9]+", best_claim.lower())
            if w not in _USER_FACT_STOPWORDS and len(w) >= 3
        } - q_terms
        for idx2, claim2 in enumerate(user_claims):
            if idx2 == best_idx:
                continue
            c2_terms = set(re.findall(r"[a-z0-9]+", claim2.lower()))
            if (hop1_terms & c2_terms) and (unmatched & c2_terms):
                return f"{claim2} (via: {best_claim})"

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


def is_response_relevant(user_text: str, reply: str) -> bool:
    """Reject final responses with no meaningful lexical connection to the active turn."""
    if not reply or any(
        signature in reply.lower() for signature in _LEAK_SIGNATURES
    ):
        return False
    if _META_INTROSPECTION_RE.search(user_text or ""):
        return True
    if "Epistemic Status & Investigation" in reply:
        return True
    reply_lower = reply.lower()
    if "learning is disabled" in reply_lower:
        return True
    if "confidence:" in reply_lower and "reasoning trace:" in reply_lower:
        return True
    if re.search(r"\b\d+(?:\.\d+)?\s*(?:\*|x|×|/|\+|-|times)\s*\d+(?:\.\d+)?\b", user_text, re.I):
        return True

    query_terms = {
        term for term in re.findall(r"[a-z0-9]+", (user_text or "").lower())
        if (len(term) > 2 or term.isdigit())
        and term not in _RESPONSE_RELEVANCE_STOPWORDS
    }
    query_terms = {
        {"kidneys": "kidney", "anotomy": "anatomy"}.get(term, term)
        for term in query_terms
    }
    if not query_terms:
        return True
    reply_terms = set(re.findall(r"[a-z0-9]+", reply.lower()))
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
