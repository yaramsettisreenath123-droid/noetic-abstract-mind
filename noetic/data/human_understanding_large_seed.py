"""
Large Human Understanding & Social-Emotional Knowledge Seed.

Connects deep human psychology, emotional intelligence, social dynamics,
ethics, cognitive biases, conflict resolution, and everyday human reasoning
directly to NoeticMind's SemanticLattice and OfflineDocumentRAG — plus
indexes high-signal human dialogue experiences from the local JSON caches
when present. 100% offline, zero LLMs, zero external APIs.
"""

import json
import os
from typing import TYPE_CHECKING, Dict, List, Tuple
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


# (id, label, domain, level, aliases, prose)
_HUMAN_UNDERSTANDING_CONCEPTS: List[Tuple[str, str, str, AbstractionLevel, List[str], str]] = [
    ("hu_empathy", "Cognitive & Emotional Empathy", "human_psychology", AbstractionLevel.SCHEMA,
     ["empathy", "compassion", "understanding others", "perspective taking", "feelings"],
     "Empathy combines perspective-taking with emotional resonance, allowing humans to understand another person's inner state and respond with care rather than judgment."),
    ("hu_active_listening", "Active Reflective Listening", "human_communication", AbstractionLevel.CATEGORICAL,
     ["active listening", "listening", "heard", "validation", "communication"],
     "Active listening means focusing fully on what someone is saying, reflecting back their core meaning and emotion, and confirming understanding before offering advice."),
    ("hu_trust_building", "Interpersonal Trust & Reliability", "social_dynamics", AbstractionLevel.SCHEMA,
     ["trust", "honesty", "reliability", "loyalty", "betrayal"],
     "Interpersonal trust is built slowly through consistent honesty, kept promises, and vulnerability, and is easily damaged by deception or inconsistency."),
    ("hu_conflict_resolution", "Constructive Conflict Resolution", "social_dynamics", AbstractionLevel.SCHEMA,
     ["conflict", "argument", "disagreement", "compromise", "mediation", "peace"],
     "Constructive conflict resolution separates the person from the problem, uncovers shared underlying interests, and seeks win-win solutions instead of blame."),
    ("hu_emotional_regulation", "Emotional Self-Regulation", "human_psychology", AbstractionLevel.SCHEMA,
     ["emotional regulation", "anger", "calm", "self control", "impulse", "patience"],
     "Emotional regulation is the ability to pause between stimulus and response, label intense feelings accurately, and choose a measured action over an impulsive reaction."),
    ("hu_intrinsic_motivation", "Intrinsic Motivation & Purpose", "human_psychology", AbstractionLevel.SCHEMA,
     ["motivation", "purpose", "autonomy", "mastery", "drive", "passion"],
     "Human intrinsic motivation flourishes when three psychological needs are met: autonomy over choices, growing mastery of skills, and meaningful connection to others."),
    ("hu_grief_resilience", "Grief Processing & Psychological Resilience", "human_psychology", AbstractionLevel.CATEGORICAL,
     ["grief", "loss", "sadness", "resilience", "healing", "recovery"],
     "Resilience is not the absence of pain; it is the gradual adaptation to loss or adversity through social support, meaning-making, and self-compassion."),
    ("hu_gratitude", "Gratitude & Positive Affect", "human_psychology", AbstractionLevel.CATEGORICAL,
     ["gratitude", "thankful", "appreciation", "happiness", "wellbeing"],
     "Practicing gratitude shifts human attention from scarcity to abundance, strengthening social bonds and buffering against chronic stress and rumination."),
    ("hu_cognitive_dissonance", "Human Cognitive Dissonance", "human_psychology", AbstractionLevel.SCHEMA,
     ["cognitive dissonance", "contradiction", "rationalization", "belief conflict"],
     "When a person's actions clash with their core values, they experience mental discomfort called cognitive dissonance, motivating them either to change behavior or rationalize."),
    ("hu_loss_aversion", "Loss Aversion & Prospect Bias", "behavioral_economics", AbstractionLevel.SCHEMA,
     ["loss aversion", "risk aversion", "fear of loss", "prospect theory"],
     "Humans feel the pain of a loss roughly twice as strongly as the pleasure of an equivalent gain, often causing overly conservative or sunk-cost decisions."),
    ("hu_sunk_cost", "Sunk Cost Fallacy", "behavioral_economics", AbstractionLevel.CATEGORICAL,
     ["sunk cost", "past investment", "quitting", "walk away"],
     "The sunk cost fallacy traps people into continuing a failing course of action simply because they have already invested time, money, or pride."),
    ("hu_social_proof", "Social Proof & Conformity", "social_dynamics", AbstractionLevel.CATEGORICAL,
     ["social proof", "peer pressure", "conformity", "crowd", "norms"],
     "In ambiguous situations, humans look to the behavior of others to decide what is normal or safe, which can spread both wisdom and collective error."),
    ("hu_growth_mindset", "Growth Mindset & Effort Attribution", "human_cognition", AbstractionLevel.SCHEMA,
     ["growth mindset", "learning from failure", "perseverance", "talent", "effort"],
     "A growth mindset treats abilities as trainable through deliberate effort, feedback, and strategy rather than fixed traits."),
    ("hu_burnout", "Chronic Burnout & Recovery", "human_psychology", AbstractionLevel.CATEGORICAL,
     ["burnout", "exhaustion", "overwork", "fatigue", "rest"],
     "Burnout arises from prolonged unrecovered stress and low autonomy, manifesting as emotional exhaustion, cynicism, and reduced effectiveness."),
    ("hu_ethics_reciprocity", "Ethical Reciprocity & Fairness", "ethics", AbstractionLevel.SCHEMA,
     ["ethics", "fairness", "justice", "moral", "reciprocity", "golden rule"],
     "Ethical reciprocity—treating others as one would wish to be treated—anchors human moral systems across cultures and sustains cooperative societies."),
    ("hu_consent_autonomy", "Human Dignity & Personal Autonomy", "ethics", AbstractionLevel.SCHEMA,
     ["autonomy", "dignity", "consent", "respect", "freedom", "rights"],
     "Respecting human dignity means honoring each person's agency, informed consent, and right to make choices aligned with their own values."),
    ("hu_forgiveness", "Forgiveness & Letting Go", "social_dynamics", AbstractionLevel.CATEGORICAL,
     ["forgive", "forgiveness", "grudge", "resentment", "reconciliation"],
     "Forgiveness releases ongoing resentment for one's own peace of mind, though rebuilding full trust still requires accountability and changed behavior."),
    ("hu_habit_loop", "Cue-Routine-Reward Habit Loop", "behavioral_science", AbstractionLevel.SCHEMA,
     ["habit", "routine", "discipline", "addiction", "consistency"],
     "Human habits run on a neurological loop of cue, routine, and reward; lasting behavior change keeps the cue and reward while substituting a healthier routine."),
    ("hu_decision_fatigue", "Decision Fatigue & Choice Overload", "human_cognition", AbstractionLevel.CATEGORICAL,
     ["decision fatigue", "overwhelmed", "too many choices", "willpower"],
     "Making many consecutive decisions depletes cognitive energy, leading people either to avoid choosing or to fall back on impulsive defaults."),
    ("hu_storytelling", "Narrative Identity & Storytelling", "human_communication", AbstractionLevel.CATEGORICAL,
     ["story", "narrative", "meaning", "identity", "metaphor"],
     "Humans organize memory and personal identity as stories with struggle, turning points, and meaning, making narrative far more memorable than raw statistics."),
    ("hu_parenting_attachment", "Secure Attachment & Caregiving", "human_development", AbstractionLevel.CATEGORICAL,
     ["attachment", "parenting", "childhood", "care", "safety"],
     "Consistent, warm responsiveness in early life builds secure attachment, giving humans a stable base for curiosity, intimacy, and stress resilience."),
    ("hu_loneliness_belonging", "Social Belonging & Loneliness", "human_psychology", AbstractionLevel.CATEGORICAL,
     ["loneliness", "belonging", "friendship", "community", "isolation"],
     "Meaningful social belonging is a core biological need; chronic loneliness elevates stress hormones, while genuine connection protects mental and physical health."),
    ("hu_humility", "Intellectual Humility & Curiosity", "human_cognition", AbstractionLevel.SCHEMA,
     ["humility", "open minded", "curiosity", "admit mistake", "learning"],
     "Intellectual humility recognizes the limits of one's own knowledge, making it possible to update beliefs when confronted with stronger evidence."),
    ("hu_delayed_gratification", "Delayed Gratification & Long-Term Planning", "behavioral_science", AbstractionLevel.CATEGORICAL,
     ["delayed gratification", "patience", "future", "long term", "impulse control"],
     "Delayed gratification trades an immediate smaller reward for a larger future outcome, strongly predicting long-term financial, academic, and health stability."),
]

_HUMAN_UNDERSTANDING_EDGES: List[Tuple[str, str, str, float]] = [
    ("hu_empathy", "hu_active_listening", "expressed_through", 0.94),
    ("hu_active_listening", "hu_trust_building", "builds", 0.92),
    ("hu_active_listening", "hu_conflict_resolution", "enables", 0.93),
    ("hu_emotional_regulation", "hu_conflict_resolution", "stabilizes", 0.91),
    ("hu_emotional_regulation", "hu_delayed_gratification", "supports", 0.89),
    ("hu_trust_building", "hu_loneliness_belonging", "prevents", 0.88),
    ("hu_trust_building", "hu_ethics_reciprocity", "grounded_in", 0.90),
    ("hu_intrinsic_motivation", "hu_growth_mindset", "reinforces", 0.92),
    ("hu_growth_mindset", "hu_humility", "requires", 0.90),
    ("hu_humility", "hu_cognitive_dissonance", "resolves", 0.88),
    ("hu_burnout", "hu_emotional_regulation", "impairs", 0.91),
    ("hu_gratitude", "hu_grief_resilience", "strengthens", 0.86),
    ("hu_forgiveness", "hu_conflict_resolution", "completes", 0.87),
    ("hu_habit_loop", "hu_delayed_gratification", "automates", 0.88),
    ("hu_decision_fatigue", "hu_loss_aversion", "amplifies", 0.85),
    ("hu_sunk_cost", "hu_loss_aversion", "driven_by", 0.92),
    ("hu_consent_autonomy", "hu_intrinsic_motivation", "fuels", 0.90),
    ("hu_parenting_attachment", "hu_trust_building", "seeds", 0.91),
    ("hu_storytelling", "hu_empathy", "awakens", 0.88),
]


def seed_human_understanding_large_data(mind: "NoeticMind", max_dialogue_rag: int = 120) -> Dict[str, int]:
    """
    Seed rich human psychology, social, emotional, and ethical understanding into
    NoeticMind's SemanticLattice + OfflineDocumentRAG, and index high-signal
    human dialogue wisdom from local JSON caches (if present).
    """
    added_concepts = 0
    added_edges = 0
    added_docs = 0

    for cid, label, domain, level, aliases, prose in _HUMAN_UNDERSTANDING_CONCEPTS:
        is_new = cid not in mind.memory.lattice.nodes
        mind.perceive_concept(
            cid,
            label,
            domain=domain,
            level=level,
            properties={"aliases": aliases, "human_understanding": True},
            focus=False,
        )
        if is_new:
            added_concepts += 1
        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document(f"human_{domain}_{cid}", prose)
            added_docs += 1

    for src_id, dst_id, rel, weight in _HUMAN_UNDERSTANDING_EDGES:
        if src_id in mind.memory.lattice.nodes and dst_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(src_id, [])
            if not any(e.target == dst_id and e.relation == rel for e in existing):
                mind.link(src_id, dst_id, rel, weight=weight)
                added_edges += 1

    # Bridge to existing cognitive / neuroscience / strategy nodes
    bridges = [
        ("hu_habit_loop", "bio_neuroplasticity", "encoded_by", 0.90),
        ("hu_burnout", "bio_circadian", "disrupts", 0.89),
        ("hu_loss_aversion", "str_opportunity_cost", "distorts", 0.87),
        ("hu_humility", "math_bayesian_inference", "embodies", 0.88),
        ("hu_emotional_regulation", "jrv_pid_control", "analogous_to", 0.84),
    ]
    for src_id, dst_id, rel, weight in bridges:
        if src_id in mind.memory.lattice.nodes and dst_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(src_id, [])
            if not any(e.target == dst_id and e.relation == rel for e in existing):
                mind.link(src_id, dst_id, rel, weight=weight)
                added_edges += 1

    # Index curated human-like DPO / dialogue examples into RAG so core can recall human nuance
    if hasattr(mind, "rag_index") and max_dialogue_rag > 0:
        data_dir = os.path.dirname(os.path.abspath(__file__))
        dpo_path = os.path.join(data_dir, "human_like_dpo_cache.json")
        if os.path.exists(dpo_path):
            try:
                with open(dpo_path, "r", encoding="utf-8") as f:
                    items = json.load(f)
                if isinstance(items, list):
                    for idx, item in enumerate(items[:max_dialogue_rag]):
                        if isinstance(item, dict):
                            prompt = str(item.get("prompt", "")).strip()
                            chosen = str(item.get("chosen", "")).strip()
                            if prompt and chosen and len(chosen) > 25:
                                mind.rag_index.index_document(
                                    f"human_dpo_{idx}",
                                    f"Human Q: {prompt[:160]} | Thoughtful A: {chosen[:280]}",
                                )
                                added_docs += 1
            except (OSError, ValueError):
                pass

        # Index downloaded external human-understanding & explanation datasets (Hugging Face + Wikipedia)
        ext_path = os.path.join(data_dir, "external_human_understanding_cache.json")
        if os.path.exists(ext_path):
            try:
                with open(ext_path, "r", encoding="utf-8") as f:
                    ext_items = json.load(f)
                if isinstance(ext_items, list):
                    for idx, item in enumerate(ext_items):
                        if isinstance(item, dict):
                            prompt = str(item.get("prompt", "")).strip()
                            expl = str(item.get("explanation", "")).strip()
                            src = str(item.get("source", "external")).strip()
                            if prompt and expl:
                                mind.rag_index.index_document(
                                    f"ext_{src}_{idx}",
                                    f"{prompt}: {expl[:420]}",
                                )
                                added_docs += 1
            except (OSError, ValueError):
                pass

    return {
        "concepts": added_concepts,
        "edges": added_edges,
        "rag_documents": added_docs,
    }
