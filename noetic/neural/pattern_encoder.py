"""
Offline Neural Pattern Encoder & Neuro -> Symbolic <- Neuro Bridge.

Pure-Python, zero-dependency continuous vector encoder (character n-gram +
word-stem hashing into a normalized dense embedding space) paired with an
online Hebbian / Perceptron feedback loop:
- Neuro -> Symbolic: encodes noisy/unseen text into continuous vectors to
  propose candidate ConceptNodes in the Semantic Lattice.
- Symbolic -> Neuro: symbolic validation, deduction, and contradiction checks
  reinforce or dampen the neural association weights.
"""

import json
import math
import os
import re
import zlib
from typing import TYPE_CHECKING, Dict, List, Tuple

if TYPE_CHECKING:
    from ..core import NoeticMind


class NeuralPatternEncoder:
    """Lightweight offline dense embedding encoder (character 3-grams + stems)."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.concept_vectors: Dict[str, List[float]] = {}
        self.neural_bias: Dict[str, float] = {}
        self.feedback_updates: int = 0

    def encode_text(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        clean = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
        if not clean:
            return vec

        # Word tokens + character 3-grams for subword/typo resilience
        tokens = clean.split()
        features: List[Tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.5))
            padded = f"<{tok}>"
            for i in range(max(0, len(padded) - 2)):
                features.append((f"g:{padded[i:i+3]}", 0.6))

        for feat, weight in features:
            h = zlib.crc32(feat.encode("utf-8"))
            idx = h % self.dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    @staticmethod
    def cosine(a: List[float], b: List[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def index_concept(self, concept_id: str, text_signature: str) -> None:
        self.concept_vectors[concept_id] = self.encode_text(text_signature)
        self.neural_bias.setdefault(concept_id, 0.0)

    def predict_candidates(self, query_text: str, top_k: int = 4, min_sim: float = 0.25) -> List[Tuple[str, float]]:
        q_vec = self.encode_text(query_text)
        scored: List[Tuple[str, float]] = []
        for cid, c_vec in self.concept_vectors.items():
            sim = self.cosine(q_vec, c_vec) + self.neural_bias.get(cid, 0.0)
            if sim >= min_sim:
                scored.append((cid, round(sim, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def apply_symbolic_feedback(self, concept_id: str, query_text: str, reward: float) -> None:
        """
        Symbolic -> Neuro feedback loop:
        Pulls concept vector slightly toward query vector on symbolic validation (+reward),
        or nudges bias down on symbolic contradiction (-reward).
        """
        if concept_id not in self.concept_vectors:
            return
        q_vec = self.encode_text(query_text)
        c_vec = self.concept_vectors[concept_id]
        lr = 0.08 * reward
        updated = [c + lr * q for c, q in zip(c_vec, q_vec)]
        norm = math.sqrt(sum(x * x for x in updated))
        if norm > 0:
            self.concept_vectors[concept_id] = [x / norm for x in updated]
        self.neural_bias[concept_id] = max(-0.2, min(0.2, self.neural_bias.get(concept_id, 0.0) + 0.02 * reward))
        self.feedback_updates += 1

    def save_weights(self, filepath: str) -> None:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({
                "dim": self.dim,
                "neural_bias": self.neural_bias,
                "feedback_updates": self.feedback_updates,
            }, f)

    def load_weights(self, filepath: str) -> bool:
        if not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("dim") == self.dim:
                self.neural_bias.update(data.get("neural_bias", {}))
                self.feedback_updates = int(data.get("feedback_updates", 0))
                return True
        except Exception:
            pass
        return False


class NeuroSymbolicBridge:
    """Orchestrates the Neuro -> Symbolic <- Neuro cycle inside NoeticMind."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.encoder = NeuralPatternEncoder(dim=256)
        self.sync_from_lattice()

    def sync_from_lattice(self) -> int:
        """Encode all concepts in the Symbolic Lattice into the Neural Pattern Encoder."""
        for node in self.mind.memory.lattice.all_nodes():
            aliases = " ".join(str(a) for a in node.properties.get("aliases", []))
            sig = f"{node.label} {node.domain.replace('_', ' ')} {aliases}"
            self.encoder.index_concept(node.id, sig)
        return len(self.encoder.concept_vectors)

    def neuro_to_symbolic_ground(self, text: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Propose symbolic ConceptNode IDs from noisy/unseen natural text."""
        if len(self.encoder.concept_vectors) < len(self.mind.memory.lattice.nodes):
            self.sync_from_lattice()
        return self.encoder.predict_candidates(text, top_k=top_k, min_sim=0.28)

    def symbolic_to_neuro_feedback(self, concept_id: str, query_text: str, validated: bool = True) -> None:
        """Update neural weights based on symbolic validation or contradiction, and persist if enabled."""
        self.encoder.apply_symbolic_feedback(concept_id, query_text, reward=1.0 if validated else -1.0)
        if getattr(self.mind, "auto_persist", False) and getattr(self.mind, "neural_weights_path", None):
            self.encoder.save_weights(self.mind.neural_weights_path)
