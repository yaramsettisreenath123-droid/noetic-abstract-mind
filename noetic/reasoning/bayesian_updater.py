"""
Bayesian Belief Updating Engine (P(H | E)).

Mathematically updates prior belief probabilities of hypotheses and concepts
when supporting or contradicting evidence arrives, using Bayes' Theorem —
100% offline.
"""

from typing import Dict, Tuple


class BayesianBeliefUpdater:
    """Maintains and updates prior/posterior probabilities P(H|E)."""

    def __init__(self):
        self.priors: Dict[str, float] = {}
        self.update_history: int = 0
        self.seen_evidence: Dict[str, set[str]] = {}

    def get_belief(self, concept_id: str, default: float = 0.5) -> float:
        return self.priors.get(concept_id, default)

    def update(
        self,
        concept_id: str,
        supports: bool = True,
        likelihood_if_true: float = 0.85,
        likelihood_if_false: float = 0.25,
        evidence_id: str | None = None,
    ) -> Tuple[float, float]:
        """
        Apply Bayes' Theorem:
        P(H|E) = P(E|H)*P(H) / (P(E|H)*P(H) + P(E|~H)*(1-P(H)))
        Returns (prior, posterior).
        """
        prior = self.priors.get(concept_id, 0.5)
        if evidence_id:
            seen = self.seen_evidence.setdefault(concept_id, set())
            if evidence_id in seen:
                return round(prior, 4), round(prior, 4)
            seen.add(evidence_id)
        if supports:
            p_e_h = likelihood_if_true
            p_e_not_h = likelihood_if_false
        else:
            p_e_h = 1.0 - likelihood_if_true
            p_e_not_h = 1.0 - likelihood_if_false

        num = p_e_h * prior
        den = num + p_e_not_h * (1.0 - prior)
        posterior = num / den if den > 0 else prior
        posterior = max(0.01, min(0.99, round(posterior, 4)))

        self.priors[concept_id] = posterior
        self.update_history += 1
        return round(prior, 4), posterior
