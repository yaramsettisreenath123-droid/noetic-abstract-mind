"""
Answer Verifier, Critic & Confidence Scoring Module for Noetic Mind.

Evaluates candidate answers before emission using explicit confidence metrics:
  - subject_overlap (0.0 - 1.0)
  - intent_alignment (0.0 - 1.0)
  - grounding_strength (0.0 - 1.0)
  - contamination_penalty (0.0 - 1.0)
  - overall_confidence (0.0 - 1.0)
  - verdict: "ACCEPT" | "LOW_CONFIDENCE" | "REJECT"
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Set


_CRITIC_STOPWORDS: Set[str] = {
    "what", "who", "where", "when", "why", "how", "which", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "would", "should", "will", "the", "a", "an",
    "of", "in", "on", "at", "to", "for", "with", "from", "by", "about", "and", "or",
    "not", "this", "that", "it", "my", "your", "their", "his", "her", "its", "be",
    "have", "has", "had", "if", "then", "else", "please", "tell", "me", "explain",
    "exact", "condition", "life", "long", "thing",
}

_LEAK_MARKERS = (
    "[fact |", "django bug report", "just an animal? but it has life too",
    "my project keeps breaking sometimes i think i should quit",
)


@dataclass
class AnswerVerificationReport:
    subject_overlap: float
    intent_alignment: float
    grounding_strength: float
    contamination_penalty: float
    overall_confidence: float
    verdict: str  # "ACCEPT" | "LOW_CONFIDENCE" | "REJECT"
    reasons: List[str] = field(default_factory=list)


class AnswerCritic:
    """Critiques candidate responses and computes calibrated answer-confidence metrics."""

    def __init__(self, accept_threshold: float = 0.60, reject_threshold: float = 0.42) -> None:
        self.accept_threshold = accept_threshold
        self.reject_threshold = reject_threshold
        self.learned_mistakes: List[tuple] = []

    def record_mistake(self, user_query: str, bad_candidate: str) -> None:
        """Persist a rejected or user-flagged (query_terms, candidate_terms) pair so similar mistakes are blocked."""
        q_terms = self._content_terms(user_query)
        a_terms = self._content_terms(bad_candidate)
        if q_terms and a_terms:
            self.learned_mistakes.append((q_terms, a_terms))
            self.learned_mistakes = self.learned_mistakes[-50:]

    @staticmethod
    def _content_terms(text: str) -> Set[str]:
        return {
            w for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower())
            if w not in _CRITIC_STOPWORDS
        }

    def evaluate(
        self,
        user_query: str,
        candidate_answer: str,
        intent: str = "FACT_LOOKUP",
        grounding_score: Optional[float] = None,
        forbidden_context_terms: Optional[Set[str]] = None,
    ) -> AnswerVerificationReport:
        q_low = (user_query or "").lower().strip()
        a_low = (candidate_answer or "").lower().strip()
        reasons: List[str] = []

        if not a_low:
            return AnswerVerificationReport(
                subject_overlap=0.0,
                intent_alignment=0.0,
                grounding_strength=0.0,
                contamination_penalty=1.0,
                overall_confidence=0.0,
                verdict="REJECT",
                reasons=["Empty candidate answer"],
            )

        # 1. Contamination & Leak Penalty
        contam = 0.0
        for marker in _LEAK_MARKERS:
            if marker in a_low and marker not in q_low:
                contam = 1.0
                reasons.append(f"Leak marker detected: {marker!r}")
                break
        if contam == 0.0 and re.search(r"(?:^|\n)\s*q:\s*", a_low):
            contam = 1.0
            reasons.append("Raw QA wrapper 'Q:' detected")
        if forbidden_context_terms:
            leaked = [t for t in forbidden_context_terms if t in a_low and t not in q_low]
            if leaked:
                contam = max(contam, 0.85)
                reasons.append(f"Cross-situation term leak: {leaked[:3]}")

        # Check previously learned mistakes
        q_terms_now = self._content_terms(q_low)
        a_terms_now = self._content_terms(a_low)
        for mq, ma in self.learned_mistakes:
            if len(q_terms_now & mq) >= min(2, len(mq)) and len(a_terms_now & ma) >= min(2, len(ma)):
                contam = max(contam, 0.85)
                reasons.append("Matched previously learned critic mistake pattern")
                break

        # 2. Subject Overlap (meaningful for factual / situational / multi-word queries)
        q_terms = self._content_terms(q_low)
        a_terms = self._content_terms(a_low)
        if not q_terms or any(p in a_low for p in ("don't have a stored fact", "missing context", "need a bit more detail")):
            subj_overlap = 1.0 if intent in ("SOCIAL_CHAT", "CLARIFY") else 0.75
        else:
            matched = sum(1 for qt in q_terms if qt in a_terms or any(qt in at for at in a_terms))
            subj_overlap = round(matched / len(q_terms), 3)
            if subj_overlap < 0.25 and intent in ("FACT_LOOKUP", "MEDICAL", "SITUATION"):
                reasons.append(f"Low query-answer subject overlap ({matched}/{len(q_terms)})")

        # 3. Intent Alignment
        intent_align = 1.0
        if intent == "SOCIAL_CHAT":
            if any(p in a_low for p in ("let's look at **", "noted —", "rule ", "at its core, **")):
                intent_align = 0.1
                reasons.append("Social chat hijacked by concept/rule output")
        elif intent == "CLARIFY":
            if not any(p in a_low for p in ("detail", "missing context", "clarify", "specific", "mean")):
                intent_align = 0.2
                reasons.append("Underspecified query answered without clarification")
        elif intent == "SITUATION":
            if not any(p in a_low for p in ("1.", "start with", "options", "next steps", "situation assessment", "contingency")):
                intent_align = 0.3
                reasons.append("Situational query lacks actionable steps/options")
        elif intent in ("FACT_LOOKUP", "MEDICAL", "GENERAL", "COGNITIVE_LOOP"):
            if "don't have a stored fact" in a_low:
                # Honest gap admission is aligned, though low factual coverage
                intent_align = 0.85
            elif (
                any(m in a_low for m in ("let's look at **", "from my saved knowledge:", "supporting passages from local memory:"))
                and subj_overlap < 0.15
                and len(q_terms) >= 2
            ):
                intent_align = 0.15
                contam = max(contam, 0.75)
                reasons.append("Retrieved topic does not match query subject")

        # 3b. Human-language readability check via linked verbalizer
        verb = getattr(self, "_verbalizer", None)
        if verb is not None and hasattr(verb, "score_human_readability"):
            hr = verb.score_human_readability(candidate_answer)
            if not hr.get("is_human_friendly", True):
                intent_align = min(intent_align, 0.5)
                reasons.append(f"Machine-language telemetry leaked: {hr.get('leaks', [])[:2]}")

        # 4. Grounding Strength
        if grounding_score is not None:
            g_strength = min(1.0, max(0.0, grounding_score / 4.0))
        else:
            g_strength = 0.75 if subj_overlap >= 0.3 else 0.35

        # Aggregate weighted confidence
        if intent in ("SOCIAL_CHAT", "CLARIFY"):
            overall = max(0.0, min(1.0, 0.70 * intent_align + 0.30 * subj_overlap - 0.80 * contam))
        else:
            overall = max(
                0.0,
                min(1.0, 0.40 * subj_overlap + 0.35 * intent_align + 0.25 * g_strength - 0.75 * contam),
            )
        overall = round(overall, 3)

        if contam >= 0.7 or overall < self.reject_threshold:
            verdict = "REJECT"
        elif overall < self.accept_threshold:
            verdict = "LOW_CONFIDENCE"
        else:
            verdict = "ACCEPT"

        return AnswerVerificationReport(
            subject_overlap=subj_overlap,
            intent_alignment=intent_align,
            grounding_strength=round(g_strength, 3),
            contamination_penalty=contam,
            overall_confidence=overall,
            verdict=verdict,
            reasons=reasons,
        )
