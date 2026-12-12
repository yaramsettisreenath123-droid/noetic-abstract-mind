"""
Mathematics & Formal Logic Knowledge Seed.

Populates NoeticMind with structured mathematical and logical concepts
(Arithmetic, Algebra, Probability, Bayes' Theorem, Boolean Logic,
Modus Ponens, Contradiction, Induction, Deduction) and indexes clean
natural-language explanations into OfflineDocumentRAG — 100% offline.
"""

from typing import TYPE_CHECKING, List, Tuple
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


_MATH_LOGIC_FACTS: List[Tuple[str, str, str, str, str]] = [
    (
        "Formal Logic", "is_a", "Deductive Proof System", "mathematics_logic",
        "Formal logic uses explicit axioms and inference rules to derive guaranteed conclusions from valid premises."
    ),
    (
        "Modus Ponens", "enables", "Valid Deductive Inference", "mathematics_logic",
        "Modus ponens states that if P implies Q and P is true, then Q must necessarily be true."
    ),
    (
        "Logical Contradiction", "inhibits", "Sound Reasoning", "mathematics_logic",
        "A logical contradiction occurs when a proposition and its negation are asserted together, breaking sound reasoning."
    ),
    (
        "Probability Theory", "enables", "Reasoning Under Uncertainty", "mathematics_logic",
        "Probability theory quantifies uncertainty on a scale from 0 to 1, allowing rational decisions with incomplete data."
    ),
    (
        "Bayes Theorem", "reinforces", "Belief Updating From Evidence", "mathematics_logic",
        "Bayes' theorem updates prior belief probability mathematically whenever new observed evidence arrives."
    ),
    (
        "Algebraic Variables", "enables", "General Pattern Abstraction", "mathematics_logic",
        "Algebraic variables represent unknown or changing quantities so one equation can solve infinitely many cases."
    ),
    (
        "Correlation", "does_not_prove", "Direct Causation", "mathematics_logic",
        "Statistical correlation measures co-occurrence between variables, which alone does not prove direct causation."
    ),
    (
        "Set Theory", "is_a", "Mathematical Foundation", "mathematics_logic",
        "Set theory groups distinct objects into collections, forming the mathematical foundation for logic and databases."
    ),
]


def seed_math_logic_knowledge(mind: "NoeticMind") -> int:
    """Seed math & logic concepts, synapses, and prose into the core."""
    count = 0
    for subj, rel, obj, domain, prose in _MATH_LOGIC_FACTS:
        s_id = f"math_{subj.lower().replace(' ', '_').replace(chr(39), '')}"
        o_id = f"math_{obj.lower().replace(' ', '_').replace(chr(39), '')}"
        mind.perceive_concept(s_id, subj, domain=domain, level=AbstractionLevel.SCHEMA, focus=False)
        mind.perceive_concept(o_id, obj, domain=domain, level=AbstractionLevel.SCHEMA, focus=False)
        mind.link(s_id, o_id, rel, weight=0.92, is_hierarchical=(rel == "is_a"))
        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document("curated_math_logic", prose)
        count += 1
    return count
