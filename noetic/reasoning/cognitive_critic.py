"""
Cognitive Critic, Episodic Fact Cross-Checker & Self-Reflection Loop for NoeticMind.

Implements the middle & closing stages of the Persistent Cognitive Evaluation Loop:
  Observe -> Retrieve -> Reason -> [Evaluate -> Revise] -> Answer -> [Self-Reflect & Learn]
"""

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional


@dataclass
class CognitiveEvaluation:
    verdict: str  # "ACCEPT" | "REVISED" | "LOW_CONFIDENCE"
    confidence: float
    contradictions: List[str] = field(default_factory=list)
    supporting_evidence: List[str] = field(default_factory=list)
    revised_answer: Optional[str] = None
    reflection_note: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "confidence": round(self.confidence, 3),
            "contradictions": list(self.contradictions),
            "supporting_evidence": list(self.supporting_evidence),
            "revised": self.revised_answer is not None,
            "reflection_note": self.reflection_note,
            "timestamp": self.timestamp,
        }


class CognitiveCritic:
    """Internal judge that checks candidate answers against beliefs & episodes, revises contradictions, and reflects."""

    _PREF_FACT_RE = re.compile(
        r"\bmy\s+favorite\s+(?P<topic>[a-z][a-z0-9\s_-]{1,30}?)\s+is\s+(?P<val>[a-z0-9#+-]+(?:\s+[a-z0-9#+-]+)?)\s*[.!?]*$",
        re.IGNORECASE,
    )
    _PREF_QUERY_RE = re.compile(
        r"\b(?:which|what)\s+(?P<topic>[a-z][a-z0-9\s_-]{1,30}?)\s+(?:do\s+i\s+like|is\s+my\s+favorite)\b",
        re.IGNORECASE,
    )

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.structured_episodes: List[Dict[str, Any]] = []
        self.reflection_log: List[Dict[str, Any]] = []
        self.confidence_history: List[Dict[str, Any]] = []
        self.learned_lessons: List[Dict[str, Any]] = []
        self.evaluations_run: int = 0
        self.revisions_made: int = 0
        self.beliefs_updated: int = 0

    def observe_user_input(self, user_text: str) -> Optional[Dict[str, Any]]:
        """Extract high-importance user statements into structured Episodic Memory & Belief Management."""
        text = (user_text or "").strip()
        m = self._PREF_FACT_RE.search(text)
        if not m:
            return None
        topic = re.sub(r"\s+", "_", m.group("topic").strip().lower())
        val = m.group("val").strip()
        ep_id = len(self.structured_episodes) + 1
        episode = {
            "episode_id": f"Episode #{ep_id}",
            "utterance": text,
            "importance": "High",
            "topic": f"favorite_{topic}",
            "value": val,
            "confidence": 0.97,
            "timestamp": time.time(),
        }
        self.structured_episodes.append(episode)
        self.structured_episodes = self.structured_episodes[-200:]

        if self.mind is not None and hasattr(self.mind, "world_state"):
            belief_id = f"favorite_{topic}"
            self.mind.world_state.beliefs[belief_id] = {
                "claim_id": belief_id,
                "claim": f"User's favorite {topic.replace('_', ' ')} is {val}.",
                "confidence": 0.97,
                "status": "supported",
                "supporting_evidence": [episode["episode_id"]],
                "contradicting_evidence": [],
                "supporting_sources": ["user_explicit"],
                "contradicting_sources": [],
                "evidence_ids": [episode["episode_id"]],
                "last_updated": episode["timestamp"],
            }
            if hasattr(self.mind, "governance"):
                self.mind.governance.register(
                    belief_id,
                    "belief",
                    source="verified:user_explicit",
                    trust_score=0.97,
                    note=episode["episode_id"],
                )
        return episode

    def evaluate_and_revise(self, user_text: str, candidate_answer: str) -> CognitiveEvaluation:
        """Evaluate candidate answer against beliefs & structured episodes; revise if contradicted; log self-reflection."""
        self.evaluations_run += 1
        q_low = (user_text or "").lower()
        a_low = (candidate_answer or "").lower()
        contradictions: List[str] = []
        supporting: List[str] = []
        revised: Optional[str] = None
        conf = 0.82
        verdict = "ACCEPT"

        # 1. Check preference/fact queries against explicit structured episodes & beliefs
        matched_bkey: Optional[str] = None
        qm = self._PREF_QUERY_RE.search(q_low)
        if qm and self.structured_episodes:
            q_topic = qm.group("topic").strip().lower()
            matched_eps = [
                ep for ep in reversed(self.structured_episodes)
                if q_topic in ep["topic"].replace("_", " ") or ep["topic"].replace("favorite_", "").replace("_", " ") in q_topic
            ]
            if matched_eps:
                best_ep = matched_eps[0]
                matched_bkey = best_ep["topic"]
                expected_val = best_ep["value"]
                supporting.append(f"{best_ep['episode_id']}: \"{best_ep['utterance']}\" (conf={best_ep['confidence']:.2f})")
                if expected_val.lower() not in a_low:
                    contradictions.append(
                        f"Candidate answer omitted or contradicted explicit preference '{expected_val}' from {best_ep['episode_id']}."
                    )
                    verdict = "REVISED"
                    conf = best_ep["confidence"]
                    self.revisions_made += 1
                    topic_clean = best_ep["topic"].replace("favorite_", "").replace("_", " ")
                    revised = (
                        f"Your favorite {topic_clean} is **{expected_val}** "
                        f"*(verified from {best_ep['episode_id']}: \"{best_ep['utterance']}\", confidence={best_ep['confidence']:.2f})*."
                    )
                    if self.mind is not None and hasattr(self.mind, "answer_critic"):
                        self.mind.answer_critic.record_mistake(user_text, candidate_answer)
                else:
                    conf = best_ep["confidence"]

        # 1b. Belief-store consistency: a superseded value must not survive in a
        # final answer, regardless of which retrieval path produced it.
        if revised is None:
            belief_revision = self._belief_consistency_revision(user_text, candidate_answer)
            if belief_revision is not None:
                revised, belief_reason = belief_revision
                contradictions.append(belief_reason)
                verdict = "REVISED"
                conf = max(conf, 0.92)
                self.revisions_made += 1
                self.beliefs_updated += 1

        # 2. Cross-check AnswerCritic confidence if available & actively revise rejected off-topic replies
        if revised is None and self.mind is not None and hasattr(self.mind, "answer_critic"):
            rep = self.mind.answer_critic.evaluate(user_text, candidate_answer, intent="COGNITIVE_LOOP")
            conf = round((conf + rep.overall_confidence) / 2.0, 2)
            if rep.verdict == "REJECT":
                contradictions.extend(rep.reasons)
                self.rejections_count = getattr(self, "rejections_count", 0) + 1
                if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
                    from ..workspace import CognitiveEventType
                    evt = getattr(CognitiveEventType, "ANSWER_REJECTED", None)
                    if evt is not None:
                        self.mind.workspace.bus.emit(
                            evt,
                            source="cognitive_critic",
                            payload={"reason": rep.reasons[0] if rep.reasons else "rejected_by_critic"},
                        )
                if rep.contamination_penalty >= 0.70 or rep.overall_confidence < 0.42:
                    verdict = "REVISED"
                    self.revisions_made += 1
                    # Strict Core authority: critic delegates recovery through Core (never directly invoking fallback modules).
                    if hasattr(self.mind, "request_core_retry") and getattr(self.mind, "_in_core_cycle", False):
                        rec_res = self.mind.request_core_retry(user_text, strategy="critic_fallback", reason="critic_low_confidence")
                    else:
                        rec_res = None
                    if isinstance(rec_res, tuple) and len(rec_res) >= 2 and rec_res[0]:
                        revised, eng_name = str(rec_res[0]), str(rec_res[1])
                        if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
                            from ..workspace import CognitiveEventType
                            evt_fb = getattr(CognitiveEventType, "REASONING_FALLBACK_ACTIVATED", None)
                            if evt_fb is not None:
                                self.mind.workspace.bus.emit(evt_fb, source="cognitive_critic", payload={"engine": eng_name})
                    elif hasattr(self.mind, "classify_epistemic_insufficiency"):
                        revised, _ep_src = self.mind.classify_epistemic_insufficiency(user_text)
                    else:
                        is_factual_q = (
                            user_text.rstrip().endswith("?")
                            or bool(re.match(r"^(?:what|who|where|when|why|how|define|explain|tell\s+me\s+about)\b", q_low.strip()))
                        ) and len(user_text) < 220
                        if is_factual_q:
                            revised = (
                                "I don't know (Insufficient Knowledge) — I don't have a reliable stored fact for that exact topic yet, "
                                "and I want to avoid giving you an unrelated answer. Could you share more context or teach me directly?"
                            )
                        else:
                            revised = (
                                "Cannot determine confidently from the prompt (Insufficient Reasoning Evidence) — "
                                "could you specify the key premises or what you'd like me to focus on?"
                            )
                else:
                    verdict = "LOW_CONFIDENCE"

        # 3. Belief Updates & Mistake Learning
        if self.mind is not None and hasattr(self.mind, "world_state") and self.mind.world_state.beliefs:
            gov = getattr(self.mind, "governance", None)
            if supporting and matched_bkey:
                belief = self.mind.world_state.beliefs.get(matched_bkey)
                if belief is not None and not (gov and gov.is_protected(matched_bkey)):
                    belief["confidence"] = min(0.99, round(float(belief.get("confidence", 0.9)) + 0.01, 3))
                    belief["last_updated"] = time.time()
                    self.beliefs_updated += 1

        if verdict in ("REVISED", "LOW_CONFIDENCE") or contradictions:
            q_terms = sorted(set(re.findall(r"[a-z0-9]{3,}", q_low)))[:6]
            self.learned_lessons.append({
                "turn": self.evaluations_run,
                "query_terms": q_terms,
                "cause": contradictions[0] if contradictions else "low_confidence_thought",
                "correction": revised[:140] if revised else "require_stronger_grounding",
                "timestamp": time.time(),
            })
            self.learned_lessons = self.learned_lessons[-50:]

        # Track calibrated confidence trajectory
        self.confidence_history.append({
            "turn": self.evaluations_run,
            "query": user_text[:80],
            "confidence": conf,
            "verdict": verdict,
        })
        self.confidence_history = self.confidence_history[-100:]

        # 4. Self-Reflection & Learning from Outcome
        why = (
            f"Revised answer because draft contradicted {supporting[0]}"
            if (revised is not None and supporting)
            else (
                f"Rejected and revised low-grounding draft ({contradictions[0] if contradictions else 'AnswerCritic rejection'})"
                if revised is not None
                else f"Accepted answer (confidence={conf:.2f}, contradictions={len(contradictions)})"
            )
        )
        improve = (
            "Check structured_episodes & beliefs before associative recall on user-preference queries."
            if revised is not None
            else "Maintain belief-first verification and bounded attention."
        )
        reflection = {
            "turn": self.evaluations_run,
            "query": user_text[:100],
            "verdict": verdict,
            "confidence": conf,
            "why": why,
            "cause_of_error": contradictions[0] if contradictions else "none",
            "improvement": improve,
            "timestamp": time.time(),
        }
        self.reflection_log.append(reflection)
        self.reflection_log = self.reflection_log[-100:]

        if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
            try:
                from ..workspace import CognitiveEventType
                evt_c = getattr(CognitiveEventType, "COGNITIVE_CRITIC_EVALUATED", None)
                if evt_c is not None:
                    self.mind.workspace.bus.emit(
                        evt_c,
                        source="cognitive_critic",
                        payload={"verdict": verdict, "confidence": conf, "revised": revised is not None},
                    )
            except Exception:
                pass

        return CognitiveEvaluation(
            verdict=verdict,
            confidence=conf,
            contradictions=contradictions,
            supporting_evidence=supporting,
            revised_answer=revised,
            reflection_note=f"{why}. Improvement: {improve}",
        )

    def _belief_consistency_revision(
        self, user_text: str, candidate_answer: str
    ) -> Optional[tuple[str, str]]:
        """Return (corrected_answer, reason) when a draft still names a superseded belief."""
        beliefs = getattr(self.mind, "beliefs", None)
        if beliefs is None or not hasattr(beliefs, "supersessions"):
            return None
        answer = candidate_answer or ""
        low = answer.lower()
        user_low = (user_text or "").lower()
        if re.search(r"\b(?:before|previously|originally|used\s+to|formerly|earlier)\b", user_low):
            return None
        for old, new in beliefs.supersessions():
            if not old.object or old.object == new.object:
                continue
            if str(old.object).strip().lower() in ("yes", "no", "true", "false"):
                continue
            if not re.search(rf"\b{re.escape(old.object)}\b", low):
                continue
            if re.search(rf"\b{re.escape(new.object)}\b", low):
                continue
            rel_tokens = [t for t in re.split(r"[\s_]+", str(getattr(old, "relation", "") or "").lower()) if len(t) >= 3]
            if rel_tokens and not any(rt in user_low or rt in low for rt in rel_tokens):
                continue
            subject_tokens = [t for t in old.subject.split() if len(t) >= 3]
            if not (
                any(tok in user_low for tok in subject_tokens)
                or any(tok in low for tok in subject_tokens)
            ):
                continue
            replacement = " ".join(word.capitalize() for word in new.object.split())
            corrected = re.sub(
                rf"\b{re.escape(old.object)}\b", replacement, answer, flags=re.IGNORECASE
            )
            return corrected, (
                f"Belief check: '{old.object}' was superseded by '{new.object}' "
                f"(source={new.source}, confidence={new.confidence:.2f})."
            )
        return None

    def explain_belief_confidence(self, query: str) -> Dict[str, Any]:
        """Return structured (belief, confidence, evidence, explanation_of_confidence) for a query."""
        from .abstract_reasoner import confidence_tier

        q_low = (query or "").lower()
        q_terms = set(re.findall(r"[a-z0-9]{3,}", q_low)) - {
            "what", "your", "belief", "confidence", "evidence", "explain", "about", "for", "why", "show", "the", "and",
        }
        belief_obj = None
        if self.mind is not None and hasattr(self.mind, "world_state") and self.mind.world_state.beliefs:
            best_ov = 0.0
            for b in self.mind.world_state.beliefs.values():
                b_terms = set(re.findall(r"[a-z0-9]{3,}", f"{b.get('claim_id', '')} {b.get('claim', '')}".lower()))
                if q_terms and b_terms:
                    ov = len(q_terms & b_terms) / max(1, len(q_terms))
                    if ov > best_ov:
                        best_ov = ov
                        belief_obj = b

        if belief_obj is None:
            return {
                "belief": "No stored belief matches that query.",
                "confidence": 0.20,
                "confidence_band": "Guess",
                "evidence": {"supporting": [], "contradicting": [], "sources": []},
                "explanation_of_confidence": "Confidence is 0.20 (Guess) because no supporting belief or episodic evidence is stored for this query yet.",
            }

        conf = round(float(belief_obj.get("confidence", 0.5)), 3)
        band = confidence_tier(conf)
        sup = list(belief_obj.get("supporting_evidence", []))
        con = list(belief_obj.get("contradicting_evidence", []))
        srcs = list(belief_obj.get("supporting_sources", []))
        gov = getattr(self.mind, "governance", None) if self.mind is not None else None
        is_prot = bool(gov and gov.is_protected(str(belief_obj.get("claim_id", ""))))
        prot_note = " and marked protected=True" if is_prot else ""
        explanation = (
            f"Confidence is {conf:.2f} ({band}) because it is backed by {len(sup)} supporting observation(s) "
            f"from {', '.join(srcs) or 'recorded sources'} with {len(con)} contradiction(s){prot_note}."
        )
        return {
            "belief": str(belief_obj.get("claim", "")),
            "confidence": conf,
            "confidence_band": band,
            "evidence": {"supporting": sup, "contradicting": con, "sources": srcs},
            "explanation_of_confidence": explanation,
        }

    def classify_failure_cause(self, cause_text: str) -> Dict[str, Any]:
        """Distinguish exogenous external shocks from intrinsic strategy flaws."""
        low = (cause_text or "").lower()
        exogenous_hits = [
            k for k in ("meteor", "earthquake", "hurricane", "flood", "lightning", "freak", "external shock", "force majeure", "power grid")
            if k in low
        ]
        if exogenous_hits:
            return {
                "cause_type": "exogenous_shock",
                "penalize_strategy": False,
                "triggers": exogenous_hits,
                "lesson": "Rare external shock detected — do not generalize this failure against the underlying strategy; add operational redundancy instead.",
            }
        return {
            "cause_type": "intrinsic_strategy_flaw",
            "penalize_strategy": True,
            "triggers": [],
            "lesson": "Intrinsic strategy failure — downgrade strategy success probability and diagnose root cause before repeating.",
        }

    def stats(self) -> Dict[str, Any]:
        avg_conf = (
            round(sum(c["confidence"] for c in self.confidence_history) / len(self.confidence_history), 3)
            if self.confidence_history
            else 0.0
        )
        return {
            "evaluations_run": self.evaluations_run,
            "revisions_made": self.revisions_made,
            "beliefs_updated": self.beliefs_updated,
            "learned_lessons_count": len(self.learned_lessons),
            "avg_confidence": avg_conf,
            "structured_episodes": len(self.structured_episodes),
            "reflections": len(self.reflection_log),
            "last_reflection": self.reflection_log[-1] if self.reflection_log else None,
        }
