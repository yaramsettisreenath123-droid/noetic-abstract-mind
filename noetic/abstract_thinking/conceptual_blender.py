"""
Conceptual Blending & Counterfactual Explorer (Divergent Non-Linear Thinking).
Implements Fauconnier & Turner's Conceptual Blending Theory:
Merges two distant mental spaces via a generic abstraction space to synthesize
novel emergent concepts and counterfactual ideas.
"""

from dataclasses import dataclass, field
import uuid
from typing import Any, Dict, List, Optional
from ..memory.associative_network import AssociativeMemoryNetwork
from ..memory.models import AbstractionLevel, ConceptNode
from ..metacognition.introspection import MetacognitiveMonitor
from ..metacognition.state_events import CognitiveEventType


@dataclass
class BlendedConcept:
    id: str
    name: str
    space_a: str
    space_b: str
    generic_space: str
    emergent_properties: Dict[str, Any]
    synthesized_roles: Dict[str, str]
    counterfactual_insight: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "parent_spaces": [self.space_a, self.space_b],
            "generic_space": self.generic_space,
            "emergent_properties": self.emergent_properties,
            "synthesized_roles": self.synthesized_roles,
            "counterfactual_insight": self.counterfactual_insight,
        }


class ConceptualBlender:
    def __init__(
        self,
        memory: AssociativeMemoryNetwork,
        metacognition: Optional[MetacognitiveMonitor] = None,
    ):
        self.memory = memory
        self.metacognition = metacognition

    def blend_concepts(
        self,
        concept_a_id: str,
        concept_b_id: str,
        store_in_memory: bool = True,
    ) -> Optional[BlendedConcept]:
        """
        Synthesizes an emergent abstract blend from two distant concepts.
        Produces non-linear creative synthesis rather than linear interpolation.
        """
        lattice = self.memory.lattice
        node_a = lattice.get_node(concept_a_id)
        node_b = lattice.get_node(concept_b_id)
        if not node_a or not node_b:
            return None

        # 1. Establish Generic Space (Common Abstract Ancestor or shared functional schema)
        common_anc = lattice.find_common_ancestor(concept_a_id, concept_b_id)
        generic_space = common_anc.label if common_anc else "Dynamic Adaptive System"

        # 2. Selective Projection & Emergent Structure
        emergent_props = {}
        for k, v in node_a.properties.items():
            emergent_props[f"{node_a.domain}:{k}"] = v
        for k, v in node_b.properties.items():
            emergent_props[f"{node_b.domain}:{k}"] = v

        # Cross-pollinate structural roles
        synthesized_roles = {}
        for role, actor in node_a.structural_roles.items():
            if role in node_b.structural_roles:
                synthesized_roles[role] = f"Hybrid({actor} + {node_b.structural_roles[role]})"
            else:
                synthesized_roles[role] = f"{actor} [projected from {node_a.label}]"
        for role, actor in node_b.structural_roles.items():
            if role not in synthesized_roles:
                synthesized_roles[role] = f"{actor} [projected from {node_b.label}]"

        blend_name = f"Blend[{node_a.label} x {node_b.label}]"
        blend_id = f"blend_{str(uuid.uuid4())[:6]}"

        insight = (
            f"What if '{node_a.label}' ({node_a.domain}) operated with the mechanisms of "
            f"'{node_b.label}' ({node_b.domain})? Under the generic schema '{generic_space}', "
            f"emergent behavior arises from combining {list(synthesized_roles.keys())}."
        )

        blended = BlendedConcept(
            id=blend_id,
            name=blend_name,
            space_a=node_a.label,
            space_b=node_b.label,
            generic_space=generic_space,
            emergent_properties=emergent_props,
            synthesized_roles=synthesized_roles,
            counterfactual_insight=insight,
        )

        if store_in_memory:
            self.memory.store_concept(
                id=blend_id,
                label=blend_name,
                domain="emergent_synthesis",
                level=AbstractionLevel.SCHEMA,
                properties=emergent_props,
                structural_roles=synthesized_roles,
            )
            self.memory.connect(blend_id, concept_a_id, "synthesized_from", weight=0.8)
            self.memory.connect(blend_id, concept_b_id, "synthesized_from", weight=0.8)

            if self.metacognition:
                self.metacognition.record_event(
                    event_type=CognitiveEventType.CONCEPT_STORED,
                    description=f"Synthesized novel conceptual blend: '{blend_name}'",
                    details=blended.to_dict(),
                    entropy_impact=0.15,
                    salience=0.9,
                )

        return blended
