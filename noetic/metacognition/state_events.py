"""
Cognitive Events & Telemetry.
Represents discrete internal mental shifts, rewiring events,
and introspective observations.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Dict, Optional


class CognitiveEventType(str, Enum):
    CONCEPT_STORED = "concept_stored"
    SYNAPSE_FORMED = "synapse_formed"
    HEBBIAN_REINFORCED = "hebbian_reinforced"
    WORKING_MEMORY_SHIFT = "working_memory_shift"
    ACTIVATION_WAVE = "activation_wave"
    HYPOTHESIS_FORMED = "hypothesis_formed"
    HYPOTHESIS_TESTED = "hypothesis_tested"
    BELIEF_REVISED = "belief_revised"
    DISSONANCE_DETECTED = "dissonance_detected"
    ANALOGY_DISCOVERED = "analogy_discovered"
    ABSTRACTION_ASCENT = "abstraction_ascent"
    DECAY_OCCURRED = "decay_occurred"


@dataclass
class CognitiveEvent:
    event_id: str
    event_type: CognitiveEventType
    timestamp: float = field(default_factory=time.time)
    description: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    entropy_impact: float = 0.0      # + creates divergence/uncertainty, - resolves uncertainty
    salience: float = 0.5            # Subjective importance of this mental event

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.event_id,
            "type": self.event_type.value,
            "time": self.timestamp,
            "description": self.description,
            "entropy_impact": self.entropy_impact,
            "details": self.details,
        }
