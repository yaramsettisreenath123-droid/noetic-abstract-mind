"""
Data models for brain-like conceptual representation, synaptic links,
and episodic memory records.
"""

from dataclasses import dataclass, field
from enum import IntEnum
import time
from typing import Any, Dict, List, Optional, Set


class AbstractionLevel(IntEnum):
    """
    Cognitive abstraction ladder:
    0: Sensory / Grounded Instance (e.g. 'Apple falling from tree in garden')
    1: Concrete Category (e.g. 'Fruit', 'Falling Body')
    2: Relational Schema (e.g. 'Gravitational Attraction', 'Force Equilibrium')
    3: Universal Metaphor / Archetype (e.g. 'Universal Invariant Law', 'Attractor Basin')
    """
    SENSORY = 0
    CATEGORICAL = 1
    SCHEMA = 2
    ARCHETYPE = 3


@dataclass
class ConceptNode:
    id: str
    label: str
    domain: str = "general"
    abstraction_level: AbstractionLevel = AbstractionLevel.CATEGORICAL
    properties: Dict[str, Any] = field(default_factory=dict)
    structural_roles: Dict[str, str] = field(default_factory=dict)  # role -> argument (for analogies)
    activation: float = 0.0          # Current dynamic neural-like firing level [0.0, 1.0]
    base_salience: float = 0.5       # Baseline resting salience
    decay_rate: float = 0.08         # How quickly activation fades
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    is_transient: bool = False       # True for ephemeral working concepts

    def energize(self, amount: float) -> None:
        """Boost activation level capped at 1.0."""
        self.activation = min(1.0, self.activation + amount)
        self.last_accessed = time.time()
        self.access_count += 1

    def decay(self, step_factor: float = 1.0) -> None:
        """Simulate metabolic / synaptic decay towards baseline resting state."""
        decay_amount = self.decay_rate * step_factor
        self.activation = max(0.0, self.activation - decay_amount)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "domain": self.domain,
            "level": self.abstraction_level.name,
            "activation": round(self.activation, 3),
            "properties": self.properties,
            "structural_roles": self.structural_roles,
        }


@dataclass
class SynapticEdge:
    source: str
    target: str
    relation: str                    # 'is_a', 'part_of', 'causes', 'analogous_to', 'inhibits', 'correlates'
    weight: float = 0.7              # Synaptic conductance [0.0, 1.0]
    plasticity: float = 0.1          # Adaptability to Hebbian reinforcement
    is_hierarchical: bool = False    # True if tree relation (parent -> child), False if graph link
    last_fired: float = field(default_factory=time.time)
    fire_count: int = 0

    def reinforce(self, boost: float = 0.05) -> None:
        """Hebbian reinforcement: strengthen active pathways."""
        self.weight = min(1.0, self.weight + (boost * self.plasticity))
        self.fire_count += 1
        self.last_fired = time.time()

    def decay(self, rate: float = 0.01) -> None:
        """Passive synaptic weakening."""
        self.weight = max(0.05, self.weight - rate)


@dataclass
class Episode:
    id: str
    timestamp: float = field(default_factory=time.time)
    context_cue: str = ""
    narrative: str = ""
    focal_concepts: List[str] = field(default_factory=list)
    outcomes: Dict[str, Any] = field(default_factory=dict)
    emotional_valence: float = 0.0   # -1.0 (aversive/anomaly) to +1.0 (novelty/discovery)
    insights_generated: List[str] = field(default_factory=list)
