"""
Structure-Mapping Analogy Engine (Non-Linear Abstract Thinking).
Implements Gentner's Structure-Mapping Theory:
Compares relational graphs and structural roles across completely disparate
domains to discover deep analogies, ignoring surface feature differences.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from ..memory.associative_network import AssociativeMemoryNetwork
from ..memory.models import ConceptNode, AbstractionLevel
from ..metacognition.introspection import MetacognitiveMonitor
from ..metacognition.state_events import CognitiveEventType


@dataclass
class AnalogyMapping:
    source_concept: str
    target_concept: str
    source_domain: str
    target_domain: str
    structural_score: float
    shared_relations: List[str] = field(default_factory=list)
    role_alignments: Dict[str, str] = field(default_factory=dict)
    abstract_archetype: Optional[str] = None
    insight_statement: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": f"{self.source_concept} ({self.source_domain})",
            "target": f"{self.target_concept} ({self.target_domain})",
            "structural_score": round(self.structural_score, 3),
            "shared_relations": self.shared_relations,
            "role_alignments": self.role_alignments,
            "abstract_archetype": self.abstract_archetype,
            "insight_statement": self.insight_statement,
        }


class StructureMappingEngine:
    def __init__(
        self,
        memory: AssociativeMemoryNetwork,
        metacognition: Optional[MetacognitiveMonitor] = None,
        mind: Optional[Any] = None,
    ):
        self.memory = memory
        self.metacognition = metacognition
        self._mind = mind

    def _get_relational_signature(self, node_id: str) -> Dict[str, Set[str]]:
        """
        Extracts the relational topology around a concept:
        both outgoing relation types and structural roles.
        """
        lattice = self.memory.lattice
        out_rels = {e.relation for e in lattice.out_edges.get(node_id, [])}
        in_rels = {e.relation for e in lattice.in_edges.get(node_id, [])}
        node = lattice.get_node(node_id)
        roles = set(node.structural_roles.keys()) if node else set()
        return {
            "out": out_rels,
            "in": in_rels,
            "roles": roles,
        }

    def find_cross_domain_analogies(
        self,
        source_id: str,
        min_structural_score: float = 0.35,
        top_k: int = 3,
    ) -> List[AnalogyMapping]:
        """
        Non-linear abstract leap:
        Scans across ALL OTHER domains to find concepts that share isomorphic
        relational structures, structural roles, or abstract archetypes.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "_mind", None), "StructureMappingEngine", "find_cross_domain_analogies"):
            return []
        lattice = self.memory.lattice
        src_node = lattice.get_node(source_id)
        if not src_node:
            return []

        src_sig = self._get_relational_signature(source_id)
        src_ancestors = {a.id: a for a in lattice.get_ancestors(source_id)}

        mappings: List[AnalogyMapping] = []

        for cand_id, cand_node in lattice.nodes.items():
            if cand_id == source_id or cand_node.label.strip().lower() == src_node.label.strip().lower():
                continue
            # Must be cross-domain for non-linear abstract leaping!
            if cand_node.domain == src_node.domain:
                continue

            cand_sig = self._get_relational_signature(cand_id)

            # 1. Relational topology overlap (Jaccard similarity of relation types)
            src_rels = src_sig["out"] | src_sig["in"]
            cand_rels = cand_sig["out"] | cand_sig["in"]
            rel_union = src_rels | cand_rels
            rel_inter = src_rels & cand_rels
            rel_sim = len(rel_inter) / len(rel_union) if rel_union else 0.0

            # 2. Structural role alignment (e.g. 'attractor', 'orbiter', 'barrier', 'regulator')
            role_inter = src_sig["roles"] & cand_sig["roles"]
            role_union = src_sig["roles"] | cand_sig["roles"]
            role_sim = len(role_inter) / len(role_union) if role_union else 0.0

            # 3. Shared high-level abstract archetype in Tree
            cand_ancestors = {a.id: a for a in lattice.get_ancestors(cand_id)}
            common_ancestors = set(src_ancestors.keys()) & set(cand_ancestors.keys())
            archetype_bonus = 0.3 if common_ancestors else 0.0

            # Combined structural isomorphism score
            structural_score = (rel_sim * 0.4) + (role_sim * 0.45) + archetype_bonus
            # Penalize zero role/relation matches even if ancestor exists
            if not rel_inter and not role_inter and not common_ancestors:
                structural_score = 0.0

            # Avoid already-wired or trivial code-module analogies without real overlap
            already_linked = any(
                e.target == cand_id and e.relation == "analogous_to"
                for e in lattice.out_edges.get(source_id, [])
            )
            if already_linked:
                continue
            if (src_node.label.startswith("Module:") or cand_node.label.startswith("Module:")) and len(role_inter) < 2 and not common_ancestors:
                continue
            if (len(rel_inter) + len(role_inter)) < 2 and not common_ancestors:
                continue

            if structural_score >= min_structural_score:
                role_alignments = {}
                for r in role_inter:
                    role_alignments[r] = f"{src_node.structural_roles[r]} <==> {cand_node.structural_roles[r]}"

                archetype_label = None
                if common_ancestors:
                    top_anc_id = list(common_ancestors)[0]
                    archetype_label = lattice.nodes[top_anc_id].label

                insight = (
                    f"Non-linear structural isomorphism discovered: '{src_node.label}' ({src_node.domain}) "
                    f"mirrors '{cand_node.label}' ({cand_node.domain}) via shared roles {list(role_inter)}"
                )
                if archetype_label:
                    insight += f" under invariant archetype '{archetype_label}'."

                mapping = AnalogyMapping(
                    source_concept=src_node.label,
                    target_concept=cand_node.label,
                    source_domain=src_node.domain,
                    target_domain=cand_node.domain,
                    structural_score=min(1.0, structural_score),
                    shared_relations=sorted(list(rel_inter)),
                    role_alignments=role_alignments,
                    abstract_archetype=archetype_label,
                    insight_statement=insight,
                )
                mappings.append(mapping)

                # Auto-wire an 'analogous_to' latent bridge in memory!
                self.memory.connect(source_id, cand_id, "analogous_to", weight=min(0.95, structural_score))

                if self.metacognition:
                    desc = f"Cross-domain analogy bridged: {src_node.label} <==> {cand_node.label}"
                    recent_descs = {ev.description for ev in self.metacognition.event_stream[-20:]}
                    if desc not in recent_descs:
                        self.metacognition.record_event(
                            event_type=CognitiveEventType.ANALOGY_DISCOVERED,
                            description=desc,
                            details=mapping.to_dict(),
                            entropy_impact=-0.15,
                            salience=0.85,
                        )

        mappings.sort(key=lambda m: m.structural_score, reverse=True)
        return mappings[:top_k]
