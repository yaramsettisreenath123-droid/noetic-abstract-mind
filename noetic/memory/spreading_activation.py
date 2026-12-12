"""
Spreading Activation Engine.
Simulates human neurological associative retrieval.
Diffuses continuous activation across synaptic pathways,
achieving non-linear resonance and lateral associative jumps.
"""

import math
from typing import Dict, List, Optional, Set, Tuple
from .semantic_lattice import SemanticLattice
from .models import ConceptNode


class SpreadingActivationEngine:
    def __init__(
        self,
        lattice: SemanticLattice,
        decay_factor: float = 0.85,
        threshold: float = 0.12,
        max_hops: int = 4,
        resonance_bonus: float = 0.25,
    ):
        self.lattice = lattice
        self.decay_factor = decay_factor
        self.threshold = threshold
        self.max_hops = max_hops
        self.resonance_bonus = resonance_bonus

    def activate(
        self,
        cues: Dict[str, float],
        forbidden_nodes: Optional[Set[str]] = None,
        relation_biases: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """
        Brain-like associative retrieval via spreading wave activation.

        Args:
            cues: {concept_id: initial_charge}
            forbidden_nodes: IDs to exclude from receiving activation
            relation_biases: Optional edge relation multipliers (e.g. {'analogous_to': 1.5})

        Returns:
            Dict of {concept_id: final_activation_score} for all nodes passing threshold.
        """
        forbidden = forbidden_nodes or set()
        biases = relation_biases or {}

        # Reset transient activations or start from cues
        active_pool: Dict[str, float] = {}
        incoming_wave_counts: Dict[str, int] = {}

        for cue_id, charge in cues.items():
            if cue_id in self.lattice.nodes:
                active_pool[cue_id] = min(1.0, charge)
                self.lattice.nodes[cue_id].energize(charge)
                incoming_wave_counts[cue_id] = 1

        frontier: Set[str] = set(cues.keys())

        for hop in range(self.max_hops):
            if not frontier:
                break

            next_frontier: Set[str] = set()
            delta_activations: Dict[str, float] = {}

            for source_id in frontier:
                source_energy = active_pool.get(source_id, 0.0)
                if source_energy < self.threshold:
                    continue

                # Propagate along outgoing and bidirectional edges
                out_edges = self.lattice.out_edges.get(source_id, [])
                in_edges = self.lattice.in_edges.get(source_id, [])

                # Combine forward edges and reverse associative associations
                candidate_links = []
                for e in out_edges:
                    candidate_links.append((e.target, e.relation, e.weight))
                for e in in_edges:
                    # In reverse direction, weight is slightly damped unless symmetric relation
                    rev_weight = e.weight if e.relation in ("analogous_to", "correlates_with", "bridges") else e.weight * 0.7
                    candidate_links.append((e.source, e.relation, rev_weight))

                for target_id, relation, weight in candidate_links:
                    if target_id in forbidden:
                        continue

                    relation_mult = biases.get(relation, 1.0)
                    # Non-linear propagation formula
                    transmitted = source_energy * weight * relation_mult * (self.decay_factor ** (hop + 1))

                    if transmitted >= self.threshold:
                        delta_activations[target_id] = delta_activations.get(target_id, 0.0) + transmitted
                        incoming_wave_counts[target_id] = incoming_wave_counts.get(target_id, 0) + 1
                        next_frontier.add(target_id)

            # Apply non-linear resonance consolidation for multi-path convergence
            for target_id, energy in delta_activations.items():
                waves = incoming_wave_counts.get(target_id, 1)
                # Resonance bonus if multiple associative paths converged on this concept!
                convergent_boost = 1.0 + (self.resonance_bonus * math.log(max(1, waves)))
                combined = (active_pool.get(target_id, 0.0) + energy) * convergent_boost

                # Non-linear sigmoid-like saturation curve
                saturated = 1.0 / (1.0 + math.exp(-3.5 * (combined - 0.5)))
                active_pool[target_id] = min(1.0, max(active_pool.get(target_id, 0.0), saturated))

                node = self.lattice.get_node(target_id)
                if node:
                    node.energize(active_pool[target_id] * 0.5)

            frontier = next_frontier

        # Filter by threshold and return sorted
        activated = {
            nid: act for nid, act in active_pool.items()
            if act >= self.threshold
        }
        return dict(sorted(activated.items(), key=lambda x: x[1], reverse=True))
