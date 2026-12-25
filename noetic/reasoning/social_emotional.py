"""
Emotional Reasoning, Deep Social Understanding & Long-Context Conversation Engine.

Models emotional state, intensity, underlying needs, Theory-of-Mind perspective-taking
across interpersonal actors, and long-horizon conversational memory/thread tracking.
Connected to Core, HumanLanguageVerbalizer, ExecutiveController, SemanticTaskInterpreter,
GoalPlannerEngine, NLU, and GlobalWorkspace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional


@dataclass
class EmotionalAssessment:
    primary_emotion: str  # frustrated | anxious | overwhelmed | hurt | angry | burned_out | excited | grateful | neutral
    intensity: str        # low | moderate | high
    underlying_need: str
    response_strategy: str


@dataclass
class SocialSituationModel:
    actors: List[str] = field(default_factory=list)
    user_perspective: str = ""
    other_perspective: str = ""
    core_tension: str = ""
    constructive_steps: List[str] = field(default_factory=list)


class SocialEmotionalEngine:
    """Handles emotional reasoning, interpersonal perspective-taking, and long-context conversation tracking."""

    _EMOTION_RULES = (
        ("burned_out", ("burnout", "burned out", "exhausted", "drained", "running on empty"), "rest, boundary protection, and workload triage", "validate_and_simplify"),
        ("overwhelmed", ("overwhelmed", "too much", "drowning in", "can't keep up", "pulled in every direction"), "clarity on priorities and smaller next steps", "empathize_and_decompose"),
        ("angry", ("furious", "angry", "mad at", "pissed", "resent", "betrayed", "took credit"), "fairness, recognition, and constructive boundary-setting", "deescalate_and_perspective"),
        ("hurt", ("hurt", "left out", "ignored", "dismissed", "unappreciated", "disappointed"), "acknowledgment, respect, and honest dialogue", "empathize_and_reframe"),
        ("anxious", ("anxious", "worried", "nervous", "afraid", "scared", "panic"), "safety, predictability, and a concrete fallback plan", "reassure_and_ground"),
        ("frustrated", ("frustrated", "stuck", "annoyed", "fed up", "nothing works"), "unblocking friction and regaining agency", "acknowledge_and_unblock"),
        ("excited", ("excited", "thrilled", "proud", "happy", "pumped"), "shared celebration and momentum", "celebrate_and_build"),
    )

    _ACTOR_TERMS = (
        "teammate", "colleague", "coworker", "manager", "boss", "cofounder", "founder",
        "client", "customer", "friend", "partner", "spouse", "sibling", "parent", "team",
    )

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._verbalizer: Any = None
        self._executive: Any = None
        self._task_interpreter: Any = None
        self._workspace: Any = None
        self._goal_planner: Any = None
        self.long_context_turns: List[Dict[str, Any]] = []
        self.recurring_themes: Dict[str, int] = {}
        self.social_analyses_count: int = 0

    def analyze_emotion(self, text: str) -> EmotionalAssessment:
        low = (text or "").lower()
        has_personal_cue = bool(re.search(r"\b(?:i|i'm|i am|my|me|we|feeling|feel|stressed|anxious|worried|burnout|burned out|overwhelmed|furious|hurt)\b", low))
        if has_personal_cue:
            for emo, keys, need, strat in self._EMOTION_RULES:
                hits = sum(1 for k in keys if re.search(rf"\b{re.escape(k)}\b", low))
                if hits > 0:
                    intensity = "high" if (hits >= 2 or any(w in low for w in ("furious", "exhausted", "burnout", "burned out", "overwhelmed", "always", "never"))) else "moderate"
                    return EmotionalAssessment(
                        primary_emotion=emo,
                        intensity=intensity,
                        underlying_need=need,
                        response_strategy=strat,
                    )
        return EmotionalAssessment(
            primary_emotion="neutral",
            intensity="low",
            underlying_need="clear and helpful understanding",
            response_strategy="clear_engagement",
        )

    def reason_social_situation(self, text: str) -> Optional[SocialSituationModel]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SocialEmotionalEngine", "reason_social_situation"):
            return None
        low = (text or "").lower()
        actors = [a for a in self._ACTOR_TERMS if re.search(rf"\b{re.escape(a)}s?\b", low)]
        if not actors:
            actors = ["the other person"]

        main_other = actors[0]
        if any(k in low for k in ("took credit", "stole my idea", "claimed my work")):
            tension = "recognition, fairness, and trust"
            user_p = "You put in the real work and deserve visible credit without starting an unproductive blow-up."
            other_p = f"Your {main_other} may have been chasing visibility, panicked under pressure, or assumed the work was shared."
            steps = [
                f"Talk privately with your {main_other} first using specific facts ('I noticed in the meeting that...') rather than accusations.",
                "Document ownership visibly going forward (shared docs, agendas, follow-up summaries) so credit stays clear automatically.",
                "If it repeats, loop in your manager with calm, factual examples rather than emotional framing.",
            ]
        elif "birthday" in low and any(k in low for k in ("forgot", "missed")):
            tension = "hurt feelings and a missed important occasion"
            user_p = "You want to repair the relationship and show your friend they matter."
            other_p = f"Your {main_other} may feel forgotten, even if you did not mean to hurt them."
            steps = [
                "Apologize sincerely and acknowledge that forgetting their birthday hurt them; avoid making excuses.",
                "Ask if they would like to celebrate together, and let them choose a time or gesture that feels right.",
                "Set a reminder for important dates so this is less likely to happen again.",
            ]
        elif any(k in low for k in ("disagree", "argument", "conflict", "tension", "upset with", "won't listen")):
            tension = "misaligned expectations and feeling unheard"
            user_p = "You want your point and constraints respected."
            other_p = f"The {main_other} may feel pressured, misunderstood, or protective of a different priority."
            steps = [
                f"Reflect back the {main_other}'s core concern first so they lower their guard.",
                "State your own constraint clearly in one sentence ('Here is what I need to make this work...').",
                "Propose a small, testable compromise instead of an all-or-nothing debate.",
            ]
        else:
            tension = "boundaries, expectations, and mutual clarity"
            user_p = "You want a healthy, workable outcome without unnecessary friction."
            other_p = f"The {main_other} may be operating from unspoken assumptions or different incentives."
            steps = [
                "Clarify expectations early and explicitly rather than assuming shared context.",
                "Focus the conversation on the shared goal and concrete next steps.",
            ]

        self.social_analyses_count += 1
        return SocialSituationModel(
            actors=actors,
            user_perspective=user_p,
            other_perspective=other_p,
            core_tension=tension,
            constructive_steps=steps,
        )

    def compose_social_emotional_reply(self, text: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SocialEmotionalEngine", "compose_social_emotional_reply"):
            return None
        low = (text or "").lower()
        emo = self.analyze_emotion(text)
        has_social = any(re.search(rf"\b{re.escape(a)}s?\b", low) for a in self._ACTOR_TERMS) and any(
            k in low for k in ("took credit", "credit", "conflict", "upset", "angry", "furious", "disagree", "handle this", "talk to", "won't listen", "ignored", "unfair")
        )
        has_deep_emotion = emo.primary_emotion in ("burned_out", "overwhelmed", "angry", "hurt", "anxious")

        if not has_social and not has_deep_emotion:
            return None

        parts: List[str] = []
        if emo.primary_emotion != "neutral":
            parts.append(
                f"It makes complete sense that you're feeling **{emo.primary_emotion.replace('_', ' ')}** right now — "
                f"at the core, this touches on **{emo.underlying_need}**."
            )

        if has_social:
            soc = self.reason_social_situation(text)
            parts.append(
                f"Looking at both sides of the situation ({soc.core_tension}):\n"
                f"  • **Your side:** {soc.user_perspective}\n"
                f"  • **Their likely angle:** {soc.other_perspective}\n"
                f"  • **Practical way forward:**\n"
                + "\n".join(f"    {i}. {s}" for i, s in enumerate(soc.constructive_steps, 1))
            )
        else:
            parts.append(
                "Take a breath — instead of trying to solve everything at once, pick the one smallest boundary or step that gives you breathing room today, "
                "and let's tackle that piece first."
            )

        ws = self._workspace or getattr(self.mind, "workspace", None)
        if ws is not None:
            from ..workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "SOCIAL_EMOTIONAL_REASONED", None)
            if evt is not None:
                ws.bus.emit(
                    evt,
                    source="social_emotional",
                    payload={"emotion": emo.primary_emotion, "social": has_social},
                )
        return "\n\n".join(parts)

    def record_conversation_turn(self, user_text: str, reply: str, topic_terms: Optional[List[str]] = None) -> None:
        emo = self.analyze_emotion(user_text)
        terms = list(topic_terms or [])
        if not terms and self._task_interpreter is not None and hasattr(self._task_interpreter, "extract_key_concepts"):
            terms = self._task_interpreter.extract_key_concepts(user_text, limit=5)
        for t in terms:
            self.recurring_themes[t] = self.recurring_themes.get(t, 0) + 1
        self.long_context_turns.append({
            "turn": len(self.long_context_turns) + 1,
            "user": (user_text or "").strip()[:180],
            "reply": (reply or "").strip()[:180],
            "emotion": emo.primary_emotion,
            "themes": terms[:5],
        })
        self.long_context_turns = self.long_context_turns[-100:]

    def summarize_long_context(self, query: str = "") -> Dict[str, Any]:
        top_themes = [k for k, _ in sorted(self.recurring_themes.items(), key=lambda kv: -kv[1])[:6]]
        recent_emotions = [t["emotion"] for t in self.long_context_turns[-5:] if t["emotion"] != "neutral"]
        first_user = self.long_context_turns[0]["user"] if self.long_context_turns else ""
        latest_user = self.long_context_turns[-1]["user"] if self.long_context_turns else ""
        return {
            "total_turns_tracked": len(self.long_context_turns),
            "top_themes": top_themes,
            "recent_emotions": recent_emotions,
            "opening_topic": first_user,
            "latest_topic": latest_user,
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "long_context_turns": len(self.long_context_turns),
            "social_analyses_count": self.social_analyses_count,
            "top_themes": [k for k, _ in sorted(self.recurring_themes.items(), key=lambda kv: -kv[1])[:5]],
            "connected_to_core": self.mind is not None,
        }
