"""
Associative Memory Network.
Unifies Working Memory, Episodic Memory, and Semantic Lattice with
Hebbian synaptic plasticity and dynamic decay.
"""

from typing import Dict, List, Optional, Set, Tuple
import uuid
import time
from .models import ConceptNode, SynapticEdge, Episode, AbstractionLevel
from .semantic_lattice import SemanticLattice
from .spreading_activation import SpreadingActivationEngine


class AssociativeMemoryNetwork:
    def __init__(self, working_memory_capacity: int = 7):
        self.lattice = SemanticLattice()
        self.activation_engine = SpreadingActivationEngine(self.lattice)
        self.working_memory_capacity = working_memory_capacity
        self.working_memory: List[str] = []  # Concept IDs in conscious focus
        self.episodes: List[Episode] = []

    def store_concept(
        self,
        id: str,
        label: str,
        domain: str = "general",
        level: AbstractionLevel = AbstractionLevel.CATEGORICAL,
        properties: Optional[Dict] = None,
        structural_roles: Optional[Dict[str, str]] = None,
    ) -> ConceptNode:
        """Store a new concept node, or merge updates into an existing one.

        Re-encoding a concept must never erase knowledge it already carries.
        Previously a second ``store_concept`` with no properties replaced the
        node's properties/roles with empty dicts while leaving its edges intact,
        silently corrupting memory. Updates now merge in place and retain the
        original identity fields (activation, timestamps, access history).
        """
        existing = self.lattice.get_node(id)
        if existing is not None:
            if label:
                existing.label = label
            # Treat the defaults as "unspecified" so a caller that only knows the
            # id/label does not reset a more specific domain or abstraction level.
            if domain and domain != "general":
                existing.domain = domain
            if level != AbstractionLevel.CATEGORICAL:
                existing.abstraction_level = level
            for key, value in (properties or {}).items():
                if value is not None:
                    existing.properties[key] = value
            for role, value in (structural_roles or {}).items():
                if value is not None:
                    existing.structural_roles[role] = value
            self.lattice.add_node(existing)
            return existing

        node = ConceptNode(
            id=id,
            label=label,
            domain=domain,
            abstraction_level=level,
            properties=properties or {},
            structural_roles=structural_roles or {},
        )
        self.lattice.add_node(node)
        return node

    def connect(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        weight: float = 0.7,
        is_hierarchical: bool = False,
    ) -> SynapticEdge:
        """Form or strengthen a synaptic edge."""
        return self.lattice.add_edge(
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            weight=weight,
            is_hierarchical=is_hierarchical,
        )

    def retrieve_associative(
        self,
        cues: Dict[str, float],
        top_k: int = 10,
        relation_biases: Optional[Dict[str, float]] = None,
    ) -> List[Tuple[ConceptNode, float]]:
        """
        Brain-like retrieval: fires spreading wave from cues, returning
        top resonating concept nodes.
        """
        scores = self.activation_engine.activate(cues, relation_biases=relation_biases)
        results = []
        for nid, score in list(scores.items())[:top_k]:
            node = self.lattice.get_node(nid)
            if node:
                results.append((node, score))
        return results

    def push_working_memory(self, concept_id: str) -> Optional[str]:
        """
        Add a concept to working memory buffer (FIFO with capacity constraint).
        Returns evicted concept if capacity exceeded.
        """
        if concept_id not in self.lattice.nodes:
            return None

        if concept_id in self.working_memory:
            self.working_memory.remove(concept_id)

        evicted = None
        if len(self.working_memory) >= self.working_memory_capacity:
            evicted = self.working_memory.pop(0)

        self.working_memory.append(concept_id)
        node = self.lattice.get_node(concept_id)
        if node:
            node.energize(0.9)

        # Hebbian plasticity: co-active concepts wire together
        self._hebbian_wire_working_memory()
        return evicted

    def _hebbian_wire_working_memory(self) -> None:
        """Hebbian learning: 'Neurons that fire together, wire together'."""
        if len(self.working_memory) < 2:
            return

        latest_id = self.working_memory[-1]
        if latest_id not in self.lattice.nodes:
            return
        for prev_id in self.working_memory[:-1]:
            if prev_id not in self.lattice.nodes:
                continue
            # Check if edge exists, otherwise create an associative synaptic link
            existing_edges = [
                e for e in self.lattice.out_edges.get(prev_id, [])
                if e.target == latest_id
            ]
            if existing_edges:
                for edge in existing_edges:
                    edge.reinforce(0.04)
            else:
                self.lattice.add_edge(
                    source_id=prev_id,
                    target_id=latest_id,
                    relation="associated_with",
                    weight=0.35,
                    is_hierarchical=False,
                )

    def record_episode(
        self,
        context_cue: str,
        narrative: str,
        focal_concepts: List[str],
        outcomes: Optional[Dict] = None,
        emotional_valence: float = 0.0,
        insights: Optional[List[str]] = None,
    ) -> Episode:
        """Commit an experiential episode to episodic memory."""
        ep_id = f"ep_{len(self.episodes)+1}_{str(uuid.uuid4())[:6]}"
        episode = Episode(
            id=ep_id,
            timestamp=time.time(),
            context_cue=context_cue,
            narrative=narrative,
            focal_concepts=focal_concepts,
            outcomes=outcomes or {},
            emotional_valence=emotional_valence,
            insights_generated=insights or [],
        )
        self.episodes.append(episode)
        return episode

    def recall_episodes_by_concept(self, concept_id: str, limit: int = 5) -> List[Episode]:
        """Find episodic traces where this concept was focal."""
        matches = [ep for ep in self.episodes if concept_id in ep.focal_concepts]
        return matches[-limit:]

    def decay_cycle(self, factor: float = 1.0) -> None:
        """Simulate metabolic synaptic decay across the entire network."""
        for node in self.lattice.all_nodes():
            node.decay(factor)
        for edge in self.lattice.all_edges():
            edge.decay(0.005 * factor)
