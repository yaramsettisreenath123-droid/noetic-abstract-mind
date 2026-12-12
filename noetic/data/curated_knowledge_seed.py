"""
Curated Knowledge-to-Text Seed.

Provides high-signal, curated facts across science, biology, computing,
psychology, and logic. Each curated fact is converted into natural human
prose (data -> text) AND integrated into both SemanticLattice and
OfflineDocumentRAG — 100% offline, zero LLMs, zero APIs.
"""

from typing import TYPE_CHECKING, List, Tuple

if TYPE_CHECKING:
    from ..core import NoeticMind


_CURATED_FACTS: List[Tuple[str, str, str, str, str]] = [
    (
        "Mitochondria", "is_a", "Cellular Power Generator", "biology",
        "Mitochondria act as cellular power generators, converting nutrients into usable ATP energy for living cells."
    ),
    (
        "Photosynthesis", "produces", "Glucose Chemical Energy", "biology",
        "Photosynthesis captures solar light to transform water and carbon dioxide into glucose chemical energy and oxygen."
    ),
    (
        "Sleep Deprivation", "causes", "Impaired Working Memory", "neuroscience",
        "Sleep deprivation impairs working memory and reduces the brain's ability to consolidate newly learned concepts."
    ),
    (
        "Deliberate Practice", "reinforces", "Myelinated Neural Pathways", "neuroscience",
        "Deliberate practice repeatedly activates specific circuits, reinforcing myelinated neural pathways for faster skill execution."
    ),
    (
        "Hash Table Indexing", "enables", "Constant Time Lookup", "computing",
        "Hash table indexing maps keys directly to memory buckets, enabling near constant-time lookup regardless of dataset size."
    ),
    (
        "Redundant System Design", "prevents", "Single Point Of Failure", "engineering",
        "Redundant system design distributes load across independent nodes, preventing any single point of failure from halting the network."
    ),
    (
        "Confirmation Bias", "inhibits", "Objective Hypothesis Testing", "psychology",
        "Confirmation bias filters out contradictory evidence, inhibiting objective hypothesis testing and clear judgment."
    ),
    (
        "Socratic Questioning", "triggers", "Critical Self Examination", "philosophy",
        "Socratic questioning probes hidden assumptions, triggering critical self-examination and deeper conceptual clarity."
    ),
    (
        "India", "is_a", "Country", "geography",
        "India is a country in South Asia, known as the world's largest democracy with rich cultural and scientific heritage."
    ),
    (
        "Earth", "is_a", "Planet", "astronomy",
        "Earth is a rocky planet orbiting the Sun within the habitable zone where liquid water sustains life."
    ),
    (
        "Water", "is_a", "Essential Solvent", "chemistry",
        "Water is an essential chemical solvent composed of hydrogen and oxygen that enables cellular metabolism."
    ),
]


def seed_curated_knowledge_as_text(mind: "NoeticMind") -> int:
    """
    Convert curated structured facts into natural text, index them in
    OfflineDocumentRAG, and wire them into SemanticLattice.
    """
    count = 0
    for subj, rel, obj, domain, prose in _CURATED_FACTS:
        s_id = f"cur_{subj.lower().replace(' ', '_')}"
        o_id = f"cur_{obj.lower().replace(' ', '_')}"
        mind.perceive_concept(s_id, subj, domain=domain, focus=False)
        mind.perceive_concept(o_id, obj, domain=domain, focus=False)
        mind.link(s_id, o_id, rel, weight=0.9, is_hierarchical=(rel == "is_a"))

        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document(f"curated_{domain}", prose)
        count += 1
    return count
