"""
Tribrid Reasoning Core.
Integrates three cognitive modes of reasoning:
1. Abductive Engine: Creative hypothesis generation (Inference to Best Explanation)
2. Inductive Engine: Pattern synthesis & generalized rule extraction from tree/graph
3. Deductive Engine: Logical constraint checking & causal path validation
"""

import json
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from .hypothesis import Hypothesis, HypothesisStatus
from ..memory.associative_network import AssociativeMemoryNetwork
from ..metacognition.state_events import CognitiveEventType
from ..metacognition.introspection import MetacognitiveMonitor


class TribridReasoningCore:
    def __init__(
        self,
        memory: AssociativeMemoryNetwork,
        metacognition: Optional[MetacognitiveMonitor] = None,
        hypothesis_generation_enabled: Optional[Callable[[], bool]] = None,
        mind: Any = None,
    ):
        self.memory = memory
        self.metacognition = metacognition
        self.hypothesis_generation_enabled = hypothesis_generation_enabled
        self._mind = mind
        self.hypotheses: Dict[str, Hypothesis] = {}

    # =========================================================================
    # 1. ABDUCTIVE REASONING (Creative Hypothesis Generation)
    # =========================================================================
    def abduce(
        self,
        observation_id: str,
        max_hypotheses: int = 4,
        allow_cross_domain: bool = True,
    ) -> List[Hypothesis]:
        """
        Brain-like Abductive Leap:
        Given an observation or surprising anomaly, explores backward along causal,
        associative, and metaphorical graph paths to invent candidate explanations.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "TribridReasoningCore", "abduce"):
            return []
        if self.hypothesis_generation_enabled and not self.hypothesis_generation_enabled():
            return []

        obs_node = self.memory.lattice.get_node(observation_id)
        if not obs_node:
            return []

        generated: List[Hypothesis] = []
        lattice = self.memory.lattice

        # Search for backward causal relations: X causes Observation
        # Also explore functional, correlated, or analogous links
        candidate_causes = []

        # 1. Direct incoming causal/associative edges
        for edge in lattice.in_edges.get(observation_id, []):
            src_node = lattice.get_node(edge.source)
            if src_node:
                rel_weight = edge.weight
                if edge.relation in ("causes", "produces", "triggers"):
                    candidate_causes.append((src_node, edge.relation, rel_weight * 1.2, [src_node.label, f"--{edge.relation}-->", obs_node.label]))
                elif edge.relation in ("associated_with", "correlates_with"):
                    candidate_causes.append((src_node, edge.relation, rel_weight * 0.9, [src_node.label, f"--{edge.relation}-->", obs_node.label]))

        # 2. Multi-hop lateral / spreading activation search for non-obvious root causes
        activation_scores = self.memory.activation_engine.activate(
            cues={observation_id: 1.0},
            relation_biases={"causes": 1.4, "analogous_to": 1.6, "inhibits": 1.2},
        )

        for candidate_id, score in activation_scores.items():
            if candidate_id == observation_id:
                continue
            cand_node = lattice.get_node(candidate_id)
            if not cand_node:
                continue

            # Prioritize abstract or cross-domain lateral concepts
            is_cross_domain = cand_node.domain != obs_node.domain
            if is_cross_domain and not allow_cross_domain:
                continue

            # Find potential path
            path = [cand_node.label, f"~[associative resonance {round(score, 2)}]~", obs_node.label]
            candidate_causes.append((cand_node, "resonant_association", score, path))

        # Deduplicate and sort by resonance score
        seen = set()
        unique_candidates = []
        for node, rel, score, path in sorted(candidate_causes, key=lambda x: x[2], reverse=True):
            if node.id not in seen:
                seen.add(node.id)
                unique_candidates.append((node, rel, score, path))

        # Formulate hypotheses
        for cand_node, rel, score, path in unique_candidates[:max_hypotheses]:
            hyp_id = f"hyp_{str(uuid.uuid4())[:8]}"
            is_analogical = cand_node.domain != obs_node.domain
            abstraction_lvl = cand_node.abstraction_level.value

            if rel in ("causes", "produces", "triggers"):
                explanation = f"Observation '{obs_node.label}' is directly caused by '{cand_node.label}' via known causal pathway."
            elif is_analogical:
                explanation = f"Observation '{obs_node.label}' can be understood through cross-domain analogy with '{cand_node.label}' ({cand_node.domain} -> {obs_node.domain})."
            else:
                explanation = f"Observation '{obs_node.label}' is co-determined by latent resonance with '{cand_node.label}'."

            hyp = Hypothesis(
                id=hyp_id,
                premise=f"If {cand_node.label} is operating, then {obs_node.label} manifests.",
                explanation=explanation,
                target_observation=obs_node.label,
                candidate_cause=cand_node.label,
                confidence=min(0.85, max(0.2, score * 0.8)),
                status=HypothesisStatus.PROPOSED,
                pathway=path,
                abstraction_level=abstraction_lvl,
                metadata={"source_domain": cand_node.domain, "target_domain": obs_node.domain},
            )
            self.hypotheses[hyp_id] = hyp
            generated.append(hyp)

            # Telemetry to Metacognition
            if self.metacognition:
                self.metacognition.record_event(
                    event_type=CognitiveEventType.HYPOTHESIS_FORMED,
                    description=f"Abduced hypothesis '{hyp_id}': {hyp.candidate_cause} -> {hyp.target_observation}",
                    details={"hypothesis_id": hyp_id, "confidence": hyp.confidence, "is_cross_domain": is_analogical},
                    entropy_impact=-0.1,  # Hypothesis provides structure, decreasing entropy
                    salience=0.7,
                )

        return generated

    # =========================================================================
    # 2. INDUCTIVE REASONING (Pattern Generalization & Schema Extraction)
    # =========================================================================
    def induce(self, instance_ids: List[str]) -> Optional[Dict[str, Any]]:
        """
        Traverses upward in the concept hierarchy tree and across shared graph
        features to induce a generalized schema / higher-level concept.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "TribridReasoningCore", "induce"):
            return None
        if len(instance_ids) < 2:
            return {"status": "insufficient_instances"}

        nodes = [self.memory.lattice.get_node(nid) for nid in instance_ids if self.memory.lattice.get_node(nid)]
        if len(nodes) < 2:
            return {"status": "nodes_not_found"}

        # 1. Find common taxonomic ancestor in Tree
        common_ancestor = None
        for i in range(len(nodes) - 1):
            ca = self.memory.lattice.find_common_ancestor(nodes[i].id, nodes[i+1].id)
            if ca:
                common_ancestor = ca
                break

        # 2. Identify shared properties
        all_props = [set(n.properties.keys()) for n in nodes]
        common_property_keys = set.intersection(*all_props) if all_props else set()
        shared_attributes = {}
        for k in common_property_keys:
            vals = [n.properties[k] for n in nodes]
            normalized = [json.dumps(v, sort_keys=True) if isinstance(v, (list, dict, set)) else v for v in vals]
            if len(set(normalized)) == 1:
                shared_attributes[k] = vals[0]
            else:
                shared_attributes[k] = f"variable_range({vals})"

        # 3. Formulate Induced Rule
        induced_rule = {
            "type": "induced_schema",
            "sample_instances": [n.label for n in nodes],
            "common_ancestor": common_ancestor.label if common_ancestor else "AbstractEntity",
            "invariants": shared_attributes,
            "generalized_statement": (
                f"All observed instances ({', '.join(n.label for n in nodes)}) generalize into "
                f"'{common_ancestor.label if common_ancestor else 'Shared Schema'}' "
                f"with invariant features: {list(shared_attributes.keys())}."
            ),
            "confidence": min(0.95, 0.5 + (0.1 * len(nodes))),
        }

        # Telemetry
        if self.metacognition:
            self.metacognition.record_event(
                event_type=CognitiveEventType.ABSTRACTION_ASCENT,
                description=f"Inductively generalized {len(nodes)} concepts into schema: '{induced_rule['common_ancestor']}'",
                details=induced_rule,
                entropy_impact=-0.2,
                salience=0.8,
            )

        return induced_rule

    # =========================================================================
    # 3. DEDUCTIVE REASONING (Constraint Verification & Path Checking)
    # =========================================================================
    def deduce(self, hypothesis_id: str) -> Optional[Dict[str, Any]]:
        """
        Tests a candidate hypothesis against structural graph constraints:
        - Checks for contradictory / inhibiting relations.
        - Verifies taxonomy inheritance.
        - Calculates consistency and refutation score.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "TribridReasoningCore", "deduce"):
            return None
        hyp = self.hypotheses.get(hypothesis_id)
        if not hyp:
            return {"error": "hypothesis_not_found"}

        lattice = self.memory.lattice
        cause_nodes = [n for n in lattice.all_nodes() if n.label.lower() == hyp.candidate_cause.lower()]
        target_nodes = [n for n in lattice.all_nodes() if n.label.lower() == hyp.target_observation.lower()]

        consistency_checks = []
        is_consistent = True

        if cause_nodes and target_nodes:
            c_node = cause_nodes[0]
            t_node = target_nodes[0]

            # Check if there is an inhibition or contradiction edge
            for edge in lattice.out_edges.get(c_node.id, []):
                if edge.target == t_node.id and edge.relation in ("inhibits", "prevents", "contradicts"):
                    is_consistent = False
                    consistency_checks.append(f"Direct violation: '{c_node.label}' {edge.relation} '{t_node.label}'")
                    hyp.challenge(f"Inhibitory relation {edge.relation} detected with weight {edge.weight}")

            # Check ancestor compatibility
            c_ancestors = {a.id for a in lattice.get_ancestors(c_node.id)}
            t_ancestors = {a.id for a in lattice.get_ancestors(t_node.id)}

            if not c_ancestors.isdisjoint(t_ancestors):
                consistency_checks.append(f"Taxonomic alignment: Share ontological lineage in category tree.")
                hyp.reinforce("Shared ontological parentage in concept tree", weight=0.1)

        if is_consistent:
            hyp.reinforce("Passed graph consistency checks without structural contradiction", weight=0.15)
            status = "consistent"
        else:
            status = "inconsistent"

        result = {
            "hypothesis_id": hyp.id,
            "status": status,
            "final_confidence": round(hyp.confidence, 3),
            "consistency_checks": consistency_checks,
            "hypothesis_verdict": hyp.status.value,
        }

        # Telemetry
        if self.metacognition:
            self.metacognition.record_event(
                event_type=CognitiveEventType.HYPOTHESIS_TESTED,
                description=f"Deductive verification of '{hyp.id}' concluded: {status} (confidence: {round(hyp.confidence, 3)})",
                details=result,
                entropy_impact=-0.05 if is_consistent else 0.1,
                salience=0.6,
            )

        return result

    # =========================================================================
    # TRIBRID INTEGRATION CYCLE
    # =========================================================================
    def execute_tribrid_cycle(self, observation_id: str, context_instances: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        """
        Executes a synchronized Tribrid cycle:
        1. Abduce hypotheses from observation.
        2. Induce schema if contextual instances provided.
        3. Deduce and verify each candidate hypothesis.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "TribridReasoningCore", "execute_tribrid_cycle"):
            return None
        # Phase 1: Abduction
        hypotheses = self.abduce(observation_id)

        # Phase 2: Induction (if instances provided)
        induced_schema = None
        if context_instances and len(context_instances) >= 2:
            induced_schema = self.induce(context_instances)

        # Phase 3: Deduction
        verifications = []
        for hyp in hypotheses:
            v = self.deduce(hyp.id)
            verifications.append(v)

        return {
            "observation_id": observation_id,
            "abduced_hypotheses": [h.to_dict() for h in hypotheses],
            "induced_schema": induced_schema,
            "deductive_verifications": verifications,
            "best_hypothesis": max(hypotheses, key=lambda h: h.confidence).to_dict() if hypotheses else None,
        }
