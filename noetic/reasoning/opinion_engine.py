"""
Mathematical Opinion-Making & Stance Engine.

Evaluates supporting vs. opposing evidence in the Semantic Lattice
mathematically (net weighted balance + conviction) to form a reasoned,
transparent AI opinion — 100% offline, zero LLMs, zero APIs.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ..core import NoeticMind


_POSITIVE_RELS = {"causes", "reinforces", "enables", "produces", "triggers", "helps", "is_a"}
_NEGATIVE_RELS = {"inhibits", "prevents", "blocks", "contradicts", "suppresses", "damages"}


@dataclass
class OpinionResult:
    topic: str
    stance: str           # 'Strongly Supportive', 'Leaning Positive', 'Balanced Trade-off', 'Cautious / Critical'
    net_score: float      # [-1.0, +1.0]
    conviction: float     # [0.0, 1.0]
    pros: List[str]
    cons: List[str]
    analogy_note: Optional[str] = None
    notice: Optional[str] = None

    def format_human(self) -> str:
        if self.notice:
            return f"I can't form a reasoned opinion on **{self.topic}**: {self.notice}"
        lines = [
            f"My reasoned view on **{self.topic}** is **{self.stance}** "
            f"(net evidence score: `{self.net_score:+.2f}`, conviction: `{int(self.conviction * 100)}%`)."
        ]
        if self.pros:
            lines.append(f"\n• **Supporting / Positive Drivers:** {', '.join(self.pros[:4])}")
        if self.cons:
            lines.append(f"• **Risks / Inhibiting Factors:** {', '.join(self.cons[:4])}")
        if self.analogy_note:
            lines.append(f"\n• **Cross-Domain Perspective:** {self.analogy_note}")
        return "\n".join(lines)


class OpinionEngine:
    """Computes evidence-weighted opinions from SemanticLattice."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    def form_opinion(self, concept_id: str) -> OpinionResult:
        nodes = self.mind.memory.lattice.nodes
        node = nodes.get(concept_id)
        if not node:
            return OpinionResult(concept_id, "Uncertain", 0.0, 0.0, [], [])
        if not self.mind.permissions.allow_opinion_formation:
            return OpinionResult(
                node.label,
                "Uncertain",
                0.0,
                0.0,
                [],
                [],
                notice="opinion formation is disabled by the current permissions.",
            )

        pos_weight = 0.0
        neg_weight = 0.0
        pros: List[str] = []
        cons: List[str] = []

        for edge in self.mind.memory.lattice.out_edges.get(concept_id, []):
            tgt = nodes.get(edge.target)
            if not tgt:
                continue
            if edge.relation in _POSITIVE_RELS:
                # If target itself is a negative/failure concept, count as risk
                if any(w in tgt.label.lower() for w in ("fatigue", "collapse", "failure", "impaired", "edema", "stroke", "infarction", "bias")):
                    neg_weight += edge.weight
                    cons.append(f"{edge.relation} {tgt.label}")
                else:
                    pos_weight += edge.weight
                    pros.append(f"{edge.relation.replace('_', ' ')} {tgt.label}")
            elif edge.relation in _NEGATIVE_RELS:
                # Inhibiting a negative thing is positive; inhibiting a positive thing is negative
                if any(w in tgt.label.lower() for w in ("fatigue", "failure", "collapse", "damage", "bias")):
                    pos_weight += edge.weight
                    pros.append(f"prevents/inhibits {tgt.label}")
                else:
                    neg_weight += edge.weight
                    cons.append(f"{edge.relation} {tgt.label}")

        for edge in self.mind.memory.lattice.in_edges.get(concept_id, []):
            src = nodes.get(edge.source)
            if not src:
                continue
            if edge.relation in _NEGATIVE_RELS:
                neg_weight += edge.weight * 0.6
                cons.append(f"inhibited by {src.label}")
            elif edge.relation in _POSITIVE_RELS:
                pos_weight += edge.weight * 0.5
                pros.append(f"supported by {src.label}")

        total = pos_weight + neg_weight
        net = (pos_weight - neg_weight) / (total + 1e-6) if total > 0 else 0.0
        conviction = min(1.0, total / 4.0)

        if net >= 0.45:
            stance = "Strongly Supportive"
        elif net >= 0.15:
            stance = "Leaning Positive"
        elif net <= -0.35:
            stance = "Cautious / Critical"
        else:
            stance = "Balanced Trade-off"

        analogies = self.mind.analogy.find_cross_domain_analogies(concept_id, min_structural_score=0.35, top_k=1)
        analogy_note = (
            f"It mirrors **{analogies[0].target_concept}** ({int(analogies[0].structural_score * 100)}% fit)."
            if analogies else None
        )

        # Record formed opinion in episodic memory
        self.mind.experience_episode(
            context_cue=f"Formed opinion on {node.label}: {stance}",
            narrative=f"Net score {net:+.2f} (pros={len(pros)}, cons={len(cons)}).",
            focal_concepts=[concept_id],
            emotional_valence=max(-0.8, min(0.8, net)),
        )
        return OpinionResult(
            topic=node.label,
            stance=stance,
            net_score=round(net, 3),
            conviction=round(conviction, 3),
            pros=list(dict.fromkeys(pros)),
            cons=list(dict.fromkeys(cons)),
            analogy_note=analogy_note,
        )
