"""
English Language & Grammar Knowledge Seed.

Populates NoeticMind's offline Semantic Lattice with comprehensive English
grammar concepts: parts of speech, syntax, tenses, voice, punctuation,
semantics, and pragmatics — 100% offline with zero external APIs.
"""

from typing import TYPE_CHECKING
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_english_grammar_knowledge(mind: "NoeticMind") -> None:
    """Seed English language structure, grammar rules, and linguistic concepts."""

    concepts = [
        (
            "eng_grammar",
            "English Grammar System",
            "english_language",
            AbstractionLevel.ARCHETYPE,
            {"aliases": ["english", "english grammar", "grammar", "syntax", "sentence structure"]},
            {"source": "communicative_intent", "conduits": "syntactic_rules", "regulator": "agreement_and_tense", "sink": "clear_meaning"},
        ),
        (
            "eng_noun",
            "Noun (Person, Place, Thing, or Idea)",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["noun", "nouns", "subject noun", "object noun"]},
            {"role": "entity_or_concept_carrier"},
        ),
        (
            "eng_pronoun",
            "Pronoun (Noun Substitute)",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["pronoun", "pronouns", "he", "she", "they", "it"]},
            {"role": "anaphoric_reference"},
        ),
        (
            "eng_verb",
            "Verb (Action or State of Being)",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["verb", "verbs", "action word", "predicate verb"]},
            {"role": "action_or_state_engine"},
        ),
        (
            "eng_adjective",
            "Adjective (Noun Modifier)",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["adjective", "adjectives", "modifier"]},
            {"role": "attribute_specifier"},
        ),
        (
            "eng_adverb",
            "Adverb (Verb/Adjective Modifier)",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["adverb", "adverbs"]},
            {"role": "manner_time_degree_modifier"},
        ),
        (
            "eng_preposition",
            "Preposition (Spatial/Temporal Linker)",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["preposition", "prepositions", "prepositional phrase"]},
            {"role": "relational_bridge"},
        ),
        (
            "eng_conjunction",
            "Conjunction (Clause & Word Connector)",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["conjunction", "conjunctions", "coordinating conjunction", "subordinating conjunction"]},
            {"role": "logical_joiner"},
        ),
        (
            "eng_determiner",
            "Article & Determiner (a, an, the)",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["article", "articles", "determiner", "determiners"]},
            {"role": "definiteness_marker"},
        ),
        (
            "eng_clause",
            "Clause & Sentence Architecture (Subject + Predicate)",
            "english_language",
            AbstractionLevel.SCHEMA,
            {"aliases": ["clause", "clauses", "independent clause", "dependent clause", "subject", "predicate", "sentence"]},
            {"source": "subject_actor", "conduits": "verb_predicate", "regulator": "tense_and_agreement", "sink": "complete_proposition"},
        ),
        (
            "eng_tense",
            "Verb Tense & Aspect (Past, Present, Future)",
            "english_language",
            AbstractionLevel.SCHEMA,
            {"aliases": ["tense", "tenses", "past tense", "present tense", "future tense", "aspect"]},
            {"role": "temporal_anchoring"},
        ),
        (
            "eng_voice",
            "Active vs. Passive Voice",
            "english_language",
            AbstractionLevel.SCHEMA,
            {"aliases": ["active voice", "passive voice", "voice"]},
            {"role": "perspective_routing"},
        ),
        (
            "eng_punctuation",
            "English Punctuation & Cadence",
            "english_language",
            AbstractionLevel.CATEGORICAL,
            {"aliases": ["punctuation", "comma", "period", "semicolon", "apostrophe", "question mark"]},
            {"role": "structural_delimiter"},
        ),
        (
            "eng_agreement",
            "Subject-Verb Agreement",
            "english_language",
            AbstractionLevel.SCHEMA,
            {"aliases": ["subject verb agreement", "subject-verb agreement", "agreement"]},
            {"role": "morphological_consistency"},
        ),
    ]

    for cid, label, domain, level, props, roles in concepts:
        mind.perceive_concept(
            cid, label, domain=domain, level=level,
            properties=props, structural_roles=roles, focus=False,
        )

    links = [
        ("eng_grammar", "hum_language", "part_of", 0.92, True),
        ("eng_grammar", "arch_flow_network", "is_a", 0.85, True),
        ("eng_clause", "eng_grammar", "part_of", 0.90, True),
        ("eng_noun", "eng_clause", "part_of", 0.90, True),
        ("eng_pronoun", "eng_noun", "analogous_to", 0.88, False),
        ("eng_verb", "eng_clause", "part_of", 0.92, True),
        ("eng_adjective", "eng_noun", "reinforces", 0.85, False),
        ("eng_adverb", "eng_verb", "reinforces", 0.85, False),
        ("eng_preposition", "eng_clause", "part_of", 0.82, True),
        ("eng_conjunction", "eng_clause", "reinforces", 0.88, False),
        ("eng_determiner", "eng_noun", "reinforces", 0.82, False),
        ("eng_tense", "eng_verb", "part_of", 0.90, True),
        ("eng_voice", "eng_clause", "part_of", 0.86, True),
        ("eng_punctuation", "eng_clause", "reinforces", 0.86, False),
        ("eng_agreement", "eng_clause", "reinforces", 0.90, False),
        ("eng_agreement", "eng_noun", "depends_on", 0.85, False),
        ("eng_agreement", "eng_verb", "depends_on", 0.85, False),
    ]

    for src, tgt, rel, weight, hier in links:
        if src in mind.memory.lattice.nodes and tgt in mind.memory.lattice.nodes:
            mind.link(src, tgt, rel, weight=weight, is_hierarchical=hier)
