"""
Gist & Invariant Extractor (Fuzzy-Trace Abstract Cognition).
Strips concrete sensory details to distill deep structural invariants,
functional archetypes, and transferable mental models.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from ..memory.associative_network import AssociativeMemoryNetwork
from ..memory.models import AbstractionLevel, ConceptNode


@dataclass
class AbstractGist:
    origin_concept: str
    domain: str
    invariant_relations: List[str]
    structural_archetype: str
    stripped_surface_details: List[str]
    transferable_principle: str
    abstraction_depth: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin": self.origin_concept,
            "domain": self.domain,
            "structural_archetype": self.structural_archetype,
            "invariant_relations": self.invariant_relations,
            "transferable_principle": self.transferable_principle,
            "stripped_surface_details": self.stripped_surface_details,
        }


class GistExtractor:
    def __init__(self, memory: AssociativeMemoryNetwork):
        self.memory = memory

    def extract_gist(self, concept_id: str) -> Optional[AbstractGist]:
        """
        Climbs the conceptual hierarchy and abstracts away concrete details
        to yield the invariant cognitive 'gist'.
        """
        lattice = self.memory.lattice
        node = lattice.get_node(concept_id)
        if not node:
            return None

        # Climb ancestors to find highest archetype
        ancestors = lattice.get_ancestors(concept_id)
        highest_archetype = node.label
        max_lvl = node.abstraction_level.value

        for anc in ancestors:
            if anc.abstraction_level.value >= max_lvl:
                max_lvl = anc.abstraction_level.value
                highest_archetype = anc.label

        # Collect relational invariants (ignoring domain-specific surface attributes)
        out_edges = lattice.out_edges.get(concept_id, [])
        invariant_rels = sorted(list({
            f"{e.relation} -> {lattice.nodes[e.target].abstraction_level.name}"
            for e in out_edges if e.target in lattice.nodes
        }))

        # Identify surface properties that are stripped away in abstraction
        surface_details = list(node.properties.keys())

        # Synthesize transferable principle
        roles_desc = ", ".join(node.structural_roles.keys()) if node.structural_roles else "dynamic interaction"
        principle = (
            f"Invariant Principle of '{node.label}': Operates as an instance of '{highest_archetype}' "
            f"governed by [{roles_desc}] independent of '{node.domain}' surface substrate."
        )

        return AbstractGist(
            origin_concept=node.label,
            domain=node.domain,
            invariant_relations=invariant_rels,
            structural_archetype=highest_archetype,
            stripped_surface_details=surface_details,
            transferable_principle=principle,
            abstraction_depth=max_lvl,
        )
