"""
Hypothesis Model and Lifecycle Management.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Dict, List, Optional


class HypothesisStatus(str, Enum):
    PROPOSED = "proposed"
    EVALUATING = "evaluating"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    REFINED = "refined"


@dataclass
class Hypothesis:
    id: str
    premise: str
    explanation: str
    target_observation: str
    candidate_cause: str
    confidence: float = 0.5          # Probability / belief confidence [0.0, 1.0]
    status: HypothesisStatus = HypothesisStatus.PROPOSED
    supporting_evidence: List[str] = field(default_factory=list)
    counter_evidence: List[str] = field(default_factory=list)
    pathway: List[str] = field(default_factory=list)  # Graph reasoning steps
    abstraction_level: int = 1       # 0=concrete, 1=categorical, 2=schema, 3=archetype
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def reinforce(self, evidence: str, weight: float = 0.15) -> None:
        self.supporting_evidence.append(evidence)
        self.confidence = min(0.99, self.confidence + weight * (1.0 - self.confidence))
        if self.confidence > 0.7:
            self.status = HypothesisStatus.SUPPORTED

    def challenge(self, evidence: str, weight: float = 0.25) -> None:
        self.counter_evidence.append(evidence)
        self.confidence = max(0.01, self.confidence - weight * self.confidence)
        if self.confidence < 0.25:
            self.status = HypothesisStatus.REFUTED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "premise": self.premise,
            "explanation": self.explanation,
            "target_observation": self.target_observation,
            "candidate_cause": self.candidate_cause,
            "confidence": round(self.confidence, 3),
            "status": self.status.value,
            "supporting_evidence": self.supporting_evidence,
            "counter_evidence": self.counter_evidence,
            "pathway": self.pathway,
        }
