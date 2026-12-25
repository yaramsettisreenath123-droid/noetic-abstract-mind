"""
Deep Abstract Thinking & Multi-Hop Analogy Chaining.

Enables non-linear abstract thinking across multiple hops:
- Transitive structural analogy chains: A <-> B <-> C ==> A <-> C
- Archetypal compression: Collapses dense relational clusters into invariant formulas
- Radical counterfactual projection
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple
from ..memory.models import AbstractionLevel, ConceptNode
from .analogy_engine import AnalogyMapping

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class MultiHopAnalogyChain:
    root_concept: str
    root_domain: str
    intermediate_concept: str
    intermediate_domain: str
    terminal_concept: str
    terminal_domain: str
    cumulative_fit_score: float
    unifying_archetype: str
    philosophical_insight: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain": f"{self.root_concept} [{self.root_domain}] ➔ {self.intermediate_concept} [{self.intermediate_domain}] ➔ {self.terminal_concept} [{self.terminal_domain}]",
            "root": self.root_concept,
            "intermediate": self.intermediate_concept,
            "terminal": self.terminal_concept,
            "fit_score": round(self.cumulative_fit_score, 3),
            "unifying_archetype": self.unifying_archetype,
            "insight": self.philosophical_insight,
        }


class DeepAbstractor:
    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    def discover_multihop_analogy_chains(
        self,
        source_concept_id: str,
        min_cumulative_fit: float = 0.45,
        max_chains: int = 3,
    ) -> List[MultiHopAnalogyChain]:
        """
        Non-linear multi-hop abstract leap:
        Traverses transitive analogical bridges across 3 distinct domains
        (e.g., Human Anatomy -> Ecology -> Computer Networks).
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "DeepAbstractor", "discover_multihop_analogy_chains"):
            return []
        src_node = self.mind.memory.lattice.get_node(source_concept_id)
        if not src_node:
            return []

        # 1st Hop Analogies
        first_hop = self.mind.analogy.find_cross_domain_analogies(source_concept_id, min_structural_score=0.3, top_k=5)
        chains: List[MultiHopAnalogyChain] = []

        for a1 in first_hop:
            # Find intermediate node
            inter_candidates = [n for n in self.mind.memory.lattice.all_nodes() if n.label == a1.target_concept]
            if not inter_candidates:
                continue
            inter_node = inter_candidates[0]

            # 2nd Hop Analogies from intermediate
            second_hop = self.mind.analogy.find_cross_domain_analogies(inter_node.id, min_structural_score=0.3, top_k=5)

            for a2 in second_hop:
                # Terminal must be in a 3rd distinct domain!
                if a2.target_domain in (src_node.domain, inter_node.domain):
                    continue

                cum_fit = a1.structural_score * a2.structural_score * 1.15
                if cum_fit >= min_cumulative_fit:
                    archetype = a1.abstract_archetype or a2.abstract_archetype or "Universal Isomorphic Invariant"

                    insight = (
                        f"Multi-hop abstract isomorphism discovered: '{src_node.label}' ({src_node.domain}) "
                        f"mirrors '{inter_node.label}' ({inter_node.domain}), which in turn mirrors "
                        f"'{a2.target_concept}' ({a2.target_domain}). Across all three domains, the system "
                        f"is governed by the unified invariant: '{archetype}'."
                    )

                    chain = MultiHopAnalogyChain(
                        root_concept=src_node.label,
                        root_domain=src_node.domain,
                        intermediate_concept=inter_node.label,
                        intermediate_domain=inter_node.domain,
                        terminal_concept=a2.target_concept,
                        terminal_domain=a2.target_domain,
                        cumulative_fit_score=min(1.0, cum_fit),
                        unifying_archetype=archetype,
                        philosophical_insight=insight,
                    )
                    chains.append(chain)

                    # Wire a shortcut lateral synaptic bridge in the lattice!
                    term_node = [n for n in self.mind.memory.lattice.all_nodes() if n.label == a2.target_concept]
                    if term_node:
                        self.mind.link(source_concept_id, term_node[0].id, "analogous_to", weight=min(0.9, cum_fit))

        chains.sort(key=lambda c: c.cumulative_fit_score, reverse=True)
        return chains[:max_chains]

    def compress_archetypal_cluster(self, domain: str) -> Dict[str, Any]:
        """
        Compresses all concepts in a domain down to their invariant archetypal schema.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "DeepAbstractor", "compress_archetypal_cluster"):
            return {"domain": domain, "status": "blocked_outside_core"}
        domain_nodes = self.mind.memory.lattice.get_domain_nodes(domain)
        if not domain_nodes:
            return {"domain": domain, "status": "no_nodes"}

        archetype_counts: Dict[str, int] = {}
        shared_roles: Set[str] = set()

        for node in domain_nodes:
            ancestors = self.mind.memory.lattice.get_ancestors(node.id)
            for anc in ancestors:
                if anc.abstraction_level == AbstractionLevel.ARCHETYPE:
                    archetype_counts[anc.label] = archetype_counts.get(anc.label, 0) + 1
            shared_roles.update(node.structural_roles.keys())

        dominant_archetype = max(archetype_counts.items(), key=lambda x: x[1])[0] if archetype_counts else "Dynamic Relational System"

        return {
            "domain": domain,
            "total_nodes": len(domain_nodes),
            "dominant_archetype": dominant_archetype,
            "archetype_distribution": archetype_counts,
            "invariant_structural_roles": list(shared_roles),
            "compressed_formula": f"Domain({domain}) := {dominant_archetype} ⨂ Roles{list(shared_roles)}",
        }
