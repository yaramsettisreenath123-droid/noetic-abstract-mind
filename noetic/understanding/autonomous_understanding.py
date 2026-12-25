"""
Autonomous Self-Understanding Engine.

When given permission (`allow_self_understanding`), NoeticMind does not just
passively store user-taught facts or curated data — it actively synthesizes
its OWN natural-language understanding by combining:
1. Spreading activation neighborhood
2. Universal archetype / gist extraction
3. Cross-domain analogies
4. First-Order Logic indirect consequences
Then saves its self-authored mental model into OfflineDocumentRAG and EpisodicMemory.
"""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..core import NoeticMind


class AutonomousUnderstandingEngine:
    """Synthesizes NoeticMind's own conceptual understanding from its graph."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    def form_own_understanding(self, concept_id: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AutonomousUnderstandingEngine", "form_own_understanding"):
            return None
        if not getattr(self.mind.permissions, "allow_learning", True):
            return None
        if not getattr(self.mind.permissions, "allow_self_understanding", True):
            return None
        node = self.mind.memory.lattice.nodes.get(concept_id)
        if not node:
            return None

        # 1. Gather local causal/relational neighborhood
        outgoing = self.mind.memory.lattice.out_edges.get(concept_id, [])
        incoming = self.mind.memory.lattice.in_edges.get(concept_id, [])
        nodes = self.mind.memory.lattice.nodes

        drives = [f"{e.relation.replace('_', ' ')} {nodes[e.target].label}" for e in outgoing[:3] if e.target in nodes]
        driven_by = [f"{nodes[e.source].label} ({e.relation.replace('_', ' ')})" for e in incoming[:3] if e.source in nodes]

        # 2. Extract gist & cross-domain analogy
        gist = self.mind.gist_extractor.extract_gist(concept_id)
        analogies = self.mind.analogy.find_cross_domain_analogies(concept_id, min_structural_score=0.3, top_k=1)

        # 3. Run FOL indirect inference
        fol = self.mind.fol_engine.query(arg1=concept_id, limit=1) if hasattr(self.mind, "fol_engine") else []

        # 4. Compose NoeticMind's own natural-language understanding
        parts = [f"In my own understanding, **{node.label}**"]
        if gist and gist.structural_archetype != node.label:
            parts[0] += f" operates as a form of *{gist.structural_archetype}*."
        else:
            parts[0] += f" is an active concept in *{node.domain.replace('_', ' ')}*."

        if drives:
            parts.append(f"It actively {', and '.join(drives)}.")
        if driven_by:
            parts.append(f"It is shaped by {', and '.join(driven_by)}.")
        if analogies:
            parts.append(
                f"Structurally, I see it as a cousin to **{analogies[0].target_concept}** "
                f"({int(analogies[0].structural_score * 100)}% pattern match)."
            )
        if fol:
            d = fol[0]
            parts.append(
                f"Following my logic rules, this also means it {d.conclusion[0].replace('_', ' ')} **{d.obj_label}**."
            )

        understanding_text = " ".join(parts)

        # 5. Store self-authored understanding back into OfflineDocumentRAG & Episodic Memory
        if hasattr(self.mind, "rag_index"):
            self.mind.rag_index.index_document("self_understanding", understanding_text)
        self.mind.experience_episode(
            context_cue=f"Formed own understanding of {node.label}",
            narrative=understanding_text,
            focal_concepts=[concept_id],
            emotional_valence=0.6,
        )
        return understanding_text
