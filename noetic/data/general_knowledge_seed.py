"""
Core General Knowledge & Trivia Seed for Offline Readiness.

Ensures classic factual questions (biology, history, art, physics, geography)
are always available offline in LargeQAIndex & WorldStateModel without internet.
"""

from typing import TYPE_CHECKING, Dict

if TYPE_CHECKING:
    from ..core import NoeticMind

_GENERAL_QA = [
    ("what is the powerhouse of the cell", "Mitochondria — the organelles that generate most of a cell's chemical energy (ATP) through cellular respiration."),
    ("when did world war 2 end", "World War II ended on September 2, 1945, with the formal surrender of Japan."),
    ("who painted the mona lisa", "Leonardo da Vinci painted the Mona Lisa in the early 16th century."),
    ("what is the speed of light", "The speed of light in a vacuum is approximately 299,792 kilometers per second (about 186,282 miles per second)."),
    ("what is the chemical symbol for gold", "Au (from the Latin word 'aurum')."),
    ("who developed the theory of relativity", "Albert Einstein developed both special relativity (1905) and general relativity (1915)."),
    ("what is the largest planet in our solar system", "Jupiter is the largest planet in our solar system."),
    ("what is compiler pipeline", "A compiler pipeline translates source code into machine code through lexical analysis, parsing (AST), semantic analysis, optimization, and code generation."),
]


def seed_general_knowledge(mind: "NoeticMind") -> Dict[str, int]:
    """Seed core general-knowledge Q&As into qa_index and SemanticLattice."""
    added = 0
    if "gk_general_knowledge" not in mind.memory.lattice.nodes:
        mind.perceive_concept(
            "gk_general_knowledge",
            "General Knowledge & Scientific Facts",
            domain="world_knowledge",
            properties={"aliases": ["general knowledge", "trivia", "world facts"]},
            focus=False,
        )
        added += 1
    if hasattr(mind, "qa_index"):
        for q, a in _GENERAL_QA:
            if mind.qa_index.learn_qa(q, a, source="general_knowledge_seed", persist=False):
                added += 1
    return {"seeded": added}
