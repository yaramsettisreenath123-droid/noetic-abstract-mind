"""
Semantic Lattice: Dual Tree & Graph Memory Structure.

Provides a unified representation combining:
1. Hierarchical Abstraction Trees (taxonomy, generalization, instantiation)
2. Lateral Multi-Relational Knowledge Graphs (causality, analogy, functional correlation)
"""

from typing import Dict, List, Optional, Set, Tuple
from math import isfinite
from .models import ConceptNode, SynapticEdge, AbstractionLevel


class SemanticLattice:
    def __init__(self):
        self.nodes: Dict[str, ConceptNode] = {}
        # Forward and backward edge indexes: source -> [SynapticEdge]
        self.out_edges: Dict[str, List[SynapticEdge]] = {}
        self.in_edges: Dict[str, List[SynapticEdge]] = {}
        # Domain indexing
        self.domains: Dict[str, Set[str]] = {}
        # Tree parent/children cache
        self.tree_parents: Dict[str, Set[str]] = {}
        self.tree_children: Dict[str, Set[str]] = {}

    def add_node(self, node: ConceptNode) -> None:
        previous = self.nodes.get(node.id)
        if previous and previous.domain != node.domain:
            old_domain_ids = self.domains.get(previous.domain)
            if old_domain_ids:
                old_domain_ids.discard(node.id)
                if not old_domain_ids:
                    self.domains.pop(previous.domain, None)
        # store_concept merges into a live node in place, so the node object may
        # already have a new domain before it reaches this method. Drop any
        # stale domain membership that no longer matches the node.
        stale_domains = [
            d for d, ids in self.domains.items()
            if d != node.domain and node.id in ids
        ]
        for d in stale_domains:
            self.domains[d].discard(node.id)
            if not self.domains[d]:
                self.domains.pop(d, None)
        self.nodes[node.id] = node
        if node.id not in self.out_edges:
            self.out_edges[node.id] = []
        if node.id not in self.in_edges:
            self.in_edges[node.id] = []
        if node.id not in self.tree_parents:
            self.tree_parents[node.id] = set()
        if node.id not in self.tree_children:
            self.tree_children[node.id] = set()
        self.domains.setdefault(node.domain, set()).add(node.id)

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        weight: float = 0.7,
        is_hierarchical: bool = False,
        plasticity: float = 0.1,
    ) -> SynapticEdge:
        if source_id not in self.nodes:
            raise KeyError(f"Source concept '{source_id}' not found in lattice.")
        if target_id not in self.nodes:
            raise KeyError(f"Target concept '{target_id}' not found in lattice.")
        if source_id == target_id:
            raise ValueError("Self-loop edges are not allowed in the knowledge graph.")
        if not isfinite(float(weight)):
            raise ValueError("Edge weight must be a finite number.")
        weight = max(0.0, min(1.0, float(weight)))

        # Check if edge already exists
        for edge in self.out_edges.get(source_id, []):
            if edge.target == target_id and edge.relation == relation:
                edge.weight = max(edge.weight, weight)
                return edge

        edge = SynapticEdge(
            source=source_id,
            target=target_id,
            relation=relation,
            weight=weight,
            is_hierarchical=is_hierarchical,
            plasticity=plasticity,
        )
        self.out_edges[source_id].append(edge)
        self.in_edges[target_id].append(edge)

        # Update tree indexes if hierarchical (parent -> child or child is_a parent)
        if is_hierarchical or relation in ("is_a", "subsumes", "instance_of", "generalizes"):
            if relation in ("subsumes", "parent_of"):
                self.tree_parents[target_id].add(source_id)
                self.tree_children[source_id].add(target_id)
            elif relation in ("is_a", "instance_of"):
                self.tree_parents[source_id].add(target_id)
                self.tree_children[target_id].add(source_id)

        return edge

    def sanitize(self) -> Dict[str, int]:
        """Repair stale indexes and discard self-loops, duplicate, and orphan edges."""
        old_edges = [edge for edge_list in self.out_edges.values() for edge in edge_list]
        rebuilt: Dict[Tuple[str, str, str], SynapticEdge] = {}
        removed_self_loops = removed_orphans = merged_duplicates = removed_invalid = 0
        for edge in old_edges:
            if edge.source == edge.target:
                removed_self_loops += 1
                continue
            if edge.source not in self.nodes or edge.target not in self.nodes:
                removed_orphans += 1
                continue
            try:
                weight = float(edge.weight)
            except (TypeError, ValueError):
                removed_invalid += 1
                continue
            if not isfinite(weight):
                removed_invalid += 1
                continue
            edge.weight = max(0.0, min(1.0, weight))
            edge_key = (edge.source, edge.target, edge.relation)
            prior = rebuilt.get(edge_key)
            if prior:
                merged_duplicates += 1
                prior.weight = max(prior.weight, edge.weight)
                prior.plasticity = max(prior.plasticity, edge.plasticity)
                prior.is_hierarchical = prior.is_hierarchical or edge.is_hierarchical
                prior.fire_count = max(prior.fire_count, edge.fire_count)
                prior.last_fired = max(prior.last_fired, edge.last_fired)
            else:
                rebuilt[edge_key] = edge

        self.out_edges = {node_id: [] for node_id in self.nodes}
        self.in_edges = {node_id: [] for node_id in self.nodes}
        self.tree_parents = {node_id: set() for node_id in self.nodes}
        self.tree_children = {node_id: set() for node_id in self.nodes}
        self.domains = {}
        for node in self.nodes.values():
            self.domains.setdefault(node.domain, set()).add(node.id)
        for edge in rebuilt.values():
            self.out_edges[edge.source].append(edge)
            self.in_edges[edge.target].append(edge)
            if edge.is_hierarchical or edge.relation in ("is_a", "subsumes", "instance_of", "generalizes", "parent_of"):
                if edge.relation in ("subsumes", "parent_of"):
                    self.tree_parents[edge.target].add(edge.source)
                    self.tree_children[edge.source].add(edge.target)
                elif edge.relation in ("is_a", "instance_of"):
                    self.tree_parents[edge.source].add(edge.target)
                    self.tree_children[edge.target].add(edge.source)

        return {
            "removed_self_loops": removed_self_loops,
            "removed_orphan_edges": removed_orphans,
            "merged_duplicate_edges": merged_duplicates,
            "removed_invalid_edges": removed_invalid,
        }

    def get_node(self, node_id: str) -> Optional[ConceptNode]:
        return self.nodes.get(node_id)

    def get_neighbors(self, node_id: str, relations: Optional[Set[str]] = None) -> List[Tuple[ConceptNode, SynapticEdge]]:
        """Retrieve adjacent nodes and edges, optionally filtered by relation type."""
        results = []
        for edge in self.out_edges.get(node_id, []):
            if relations is None or edge.relation in relations:
                target_node = self.nodes.get(edge.target)
                if target_node:
                    results.append((target_node, edge))
        return results

    def get_ancestors(self, node_id: str, max_depth: int = 5) -> List[ConceptNode]:
        """Climb the conceptual tree hierarchy to find generalizations."""
        ancestors = []
        visited = {node_id}
        queue = [(node_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for parent_id in self.tree_parents.get(current, set()):
                if parent_id not in visited:
                    visited.add(parent_id)
                    parent_node = self.nodes.get(parent_id)
                    if parent_node:
                        ancestors.append(parent_node)
                        queue.append((parent_id, depth + 1))
        return ancestors

    def get_descendants(self, node_id: str, max_depth: int = 5) -> List[ConceptNode]:
        """Descend the conceptual tree hierarchy to find concrete instances."""
        descendants = []
        visited = {node_id}
        queue = [(node_id, 0)]

        while queue:
            current, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for child_id in self.tree_children.get(current, set()):
                if child_id not in visited:
                    visited.add(child_id)
                    child_node = self.nodes.get(child_id)
                    if child_node:
                        descendants.append(child_node)
                        queue.append((child_id, depth + 1))
        return descendants

    def find_common_ancestor(self, node_a_id: str, node_b_id: str) -> Optional[ConceptNode]:
        """Find the nearest common abstract generalization between two concepts."""
        ancestors_a = {a.id: a for a in self.get_ancestors(node_a_id)}
        ancestors_a[node_a_id] = self.nodes[node_a_id]

        for anc in self.get_ancestors(node_b_id):
            if anc.id in ancestors_a:
                return anc
        if node_b_id in ancestors_a:
            return ancestors_a[node_b_id]
        return None

    def get_domain_nodes(self, domain: str) -> List[ConceptNode]:
        node_ids = self.domains.get(domain, set())
        return [self.nodes[nid] for nid in node_ids if nid in self.nodes]

    def all_nodes(self) -> List[ConceptNode]:
        return list(self.nodes.values())

    def all_edges(self) -> List[SynapticEdge]:
        edges = []
        for edge_list in self.out_edges.values():
            edges.extend(edge_list)
        return edges
