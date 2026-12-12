"""
Human Language, Psychology, Communication & Everyday Life Knowledge Seed.

Enriches NoeticMind's offline Semantic Lattice with everyday human concepts:
language, emotion, empathy, curiosity, stress, sleep, attention, habit formation,
storytelling, logic, decision-making, and social cooperation — giving it deep
built-in human understanding with zero external APIs or LLMs.
"""

from typing import TYPE_CHECKING
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_human_language_knowledge(mind: "NoeticMind") -> None:
    """Populate everyday human cognition, emotion, language, and life-domain concepts."""

    concepts = [
        (
            "hum_language",
            "Human Natural Language",
            "human_communication",
            AbstractionLevel.SCHEMA,
            {"substrate": "symbolic_and_contextual_prosody", "aliases": ["language", "speech", "talking", "words", "conversation", "human language", "dialogue"]},
            {"source": "communicative_intent", "conduits": "syntax_and_metaphor", "regulator": "pragmatic_context", "sink": "shared_mental_model"},
        ),
        (
            "hum_metaphor",
            "Metaphor & Analogical Framing",
            "human_communication",
            AbstractionLevel.SCHEMA,
            {"mechanism": "cross_domain_mapping", "aliases": ["metaphor", "idiom", "figurative", "framing", "storytelling", "story", "narrative"]},
            {"source": "familiar_domain", "conduits": "relational_mapping", "regulator": "relevance", "sink": "novel_insight"},
        ),
        (
            "hum_empathy",
            "Empathy & Perspective Taking",
            "human_psychology",
            AbstractionLevel.SCHEMA,
            {"mechanism": "mirror_resonance", "aliases": ["empathy", "compassion", "understanding others", "feelings", "emotion", "emotions", "kindness"]},
            {"source": "emotional_cue", "conduits": "affective_resonance", "regulator": "emotional_regulation", "sink": "social_trust"},
        ),
        (
            "hum_curiosity",
            "Curiosity & Epistemic Drive",
            "human_psychology",
            AbstractionLevel.SCHEMA,
            {"mechanism": "information_gap_seeking", "aliases": ["curiosity", "wonder", "questioning", "exploring", "exploration", "interest"]},
            {"variants": "open_questions", "filter": "novelty_salience", "retention": "episodic_learning", "adaptation": "expanded_world_model"},
        ),
        (
            "hum_stress",
            "Chronic Psychological Stress",
            "human_psychology",
            AbstractionLevel.CATEGORICAL,
            {"hormone": "cortisol_and_adrenaline", "aliases": ["stress", "anxiety", "burnout", "overwhelm", "pressure", "worry", "panic"]},
            {"trigger": "persistent_threat_perception", "amplifier": "cortisol_loop", "damper": "parasympathetic_rest", "collapse": "cognitive_fatigue"},
        ),
        (
            "hum_focus",
            "Selective Attention & Deep Focus",
            "human_cognition",
            AbstractionLevel.SCHEMA,
            {"capacity": "working_memory_gate", "aliases": ["focus", "attention", "concentration", "flow state", "mindfulness"]},
            {"perimeter": "distraction_filter", "sentinel": "salience_network", "effector": "prefrontal_execution", "archive": "consolidated_skill"},
        ),
        (
            "hum_habit",
            "Habit Loop (Cue-Routine-Reward)",
            "human_behavior",
            AbstractionLevel.SCHEMA,
            {"substrate": "basal_ganglia_striatum", "aliases": ["habit", "habits", "routine", "discipline", "practice", "consistency"]},
            {"variants": "behavioral_trials", "filter": "dopamine_reward_prediction", "retention": "myelinated_pathway", "adaptation": "automatic_execution"},
        ),
        (
            "hum_decision",
            "Human Decision Making & Judgment",
            "human_cognition",
            AbstractionLevel.SCHEMA,
            {"balance": "intuition_and_deliberation", "aliases": ["decision", "decisions", "choice", "judgment", "reasoning", "logic", "problem solving"]},
            {"variants": "candidate_options", "filter": "value_and_risk_constraints", "retention": "outcome_feedback", "adaptation": "calibrated_intuition"},
        ),
        (
            "hum_trust",
            "Social Trust & Cooperation",
            "human_society",
            AbstractionLevel.SCHEMA,
            {"mechanism": "reciprocal_reliability", "aliases": ["trust", "teamwork", "cooperation", "friendship", "relationship", "relationships", "community"]},
            {"source": "shared_vulnerability", "conduits": "honest_communication", "regulator": "accountability", "sink": "collective_resilience"},
        ),
        (
            "hum_fatigue",
            "Mental Fatigue & Sleep Deprivation",
            "human_physiology",
            AbstractionLevel.CATEGORICAL,
            {"symptom": "impaired_prefrontal_control", "aliases": ["tired", "fatigue", "exhaustion", "sleep deprivation", "insomnia", "lack of sleep"]},
            {"trigger": "prolonged_wakefulness", "amplifier": "adenosine_buildup", "damper": "deep_slow_wave_sleep", "collapse": "attention_lapses"},
        ),
    ]

    for cid, label, domain, level, props, roles in concepts:
        mind.perceive_concept(
            cid, label, domain=domain, level=level,
            properties=props, structural_roles=roles, focus=False,
        )

    links = [
        # Taxonomic links to universal archetypes
        ("hum_language", "arch_flow_network", "is_a", 0.85, True),
        ("hum_focus", "arch_boundary_defense", "is_a", 0.85, True),
        ("hum_curiosity", "arch_evolutionary_loop", "is_a", 0.88, True),
        ("hum_habit", "arch_evolutionary_loop", "is_a", 0.88, True),
        ("hum_decision", "arch_evolutionary_loop", "is_a", 0.85, True),
        ("hum_stress", "arch_feedback_cascade", "is_a", 0.88, True),
        ("hum_trust", "arch_flow_network", "is_a", 0.82, True),

        # Causal & functional dynamics across everyday human life
        ("hum_language", "hum_trust", "reinforces", 0.88, False),
        ("hum_empathy", "hum_trust", "causes", 0.90, False),
        ("hum_empathy", "hum_language", "reinforces", 0.85, False),
        ("hum_metaphor", "hum_language", "reinforces", 0.88, False),
        ("hum_metaphor", "psy_aha_insight", "triggers", 0.90, False),
        ("hum_curiosity", "psy_aha_insight", "triggers", 0.88, False),
        ("hum_curiosity", "neuro_plasticity", "reinforces", 0.86, False),
        ("hum_habit", "neuro_plasticity", "causes", 0.85, False),
        ("hum_focus", "hum_decision", "reinforces", 0.88, False),
        ("hum_stress", "hum_focus", "inhibits", 0.88, False),
        ("hum_stress", "hum_fatigue", "causes", 0.85, False),
        ("hum_stress", "bio_immune_system", "inhibits", 0.82, False),
        ("hum_fatigue", "hum_focus", "inhibits", 0.92, False),
        ("hum_fatigue", "hum_decision", "inhibits", 0.86, False),
        ("neuro_sleep_consolidation", "hum_fatigue", "inhibits", 0.92, False),
        ("neuro_sleep_consolidation", "hum_focus", "reinforces", 0.88, False),

        # Cross-domain analogies
        ("hum_language", "comp_internet_routing", "analogous_to", 0.82, False),
        ("hum_focus", "cyber_zero_trust", "analogous_to", 0.80, False),
        ("hum_stress", "bio_cytokine_storm", "analogous_to", 0.82, False),
        ("hum_habit", "comp_genetic_algo", "analogous_to", 0.80, False),
    ]

    for src, tgt, rel, weight, hier in links:
        if src in mind.memory.lattice.nodes and tgt in mind.memory.lattice.nodes:
            mind.link(src, tgt, rel, weight=weight, is_hierarchical=hier)
