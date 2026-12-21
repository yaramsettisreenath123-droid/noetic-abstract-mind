"""
Mathematical Opinion-Making & Stance Engine with Counter-Check & Negative Memory.

Enforces a lean, disciplined 1+1 pipeline:
- Exactly ONE opinion pass + ONE independent counter-check (hard cap, zero runaway loops).
- Strictly separated memory pools:
    * `opinion_memory`  (tag: `generated_opinion`)
    * `negative_memory` (tag: `counter_case_rejected`, deduplicated by concept key)
  Neither pool is ever mixed into verified facts or episodic fact memory.
- Zero-hallucination abstention: if the counter-check breaks the opinion (insufficient
  evidence or unresolved conflict), withhold the stance, abstain honestly, and log the
  rejected counter-case strictly inside `negative_memory`.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ..core import NoeticMind


MAX_OPINION_PASSES = 1
MAX_COUNTER_CHECKS = 1

_POSITIVE_RELS = {"causes", "reinforces", "enables", "produces", "triggers", "helps", "is_a"}
_NEGATIVE_RELS = {"inhibits", "prevents", "blocks", "contradicts", "suppresses", "damages"}
_RISK_TERMS = ("fatigue", "collapse", "failure", "impaired", "edema", "stroke", "infarction", "bias", "damage", "risk")


@dataclass
class OpinionResult:
    topic: str
    stance: str           # 'Strongly Supportive', 'Leaning Positive', 'Balanced Trade-off', 'Cautious / Critical', 'Abstained'
    net_score: float      # [-1.0, +1.0]
    conviction: float     # [0.0, 1.0]
    pros: List[str]
    cons: List[str]
    analogy_note: Optional[str] = None
    notice: Optional[str] = None
    abstained: bool = False
    counter_reason: str = ""
    passes_used: int = 1
    counter_checks_used: int = 1
    memory_pool: str = "generated_opinion"
    prior_negative_hit: bool = False

    def format_human(self) -> str:
        if self.notice:
            return f"I can't form a reasoned opinion on **{self.topic}**: {self.notice}"
        if self.abstained:
            return (
                f"I'm abstaining from stating an opinion on **{self.topic}** "
                f"({self.counter_reason or 'counter-check found insufficient or conflicting evidence'}). "
                "I logged this rejected case in my separate negative memory instead of guessing."
            )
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
    """Computes evidence-weighted opinions from SemanticLattice with strict pool isolation."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        # Strictly separated memory pools — NEVER merged into verified facts.
        self.opinion_memory: Dict[str, Dict[str, Any]] = {}
        self.negative_memory: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _norm_key(concept_id: str) -> str:
        return (concept_id or "").strip().lower()

    @staticmethod
    def _dedup_edges(edges: List[Any]) -> List[Any]:
        """Strip duplicate/redundant (source, relation, target) edges before scoring."""
        seen = set()
        clean = []
        for edge in edges or []:
            sig = (getattr(edge, "source", ""), getattr(edge, "relation", ""), getattr(edge, "target", ""))
            if sig in seen:
                continue
            seen.add(sig)
            clean.append(edge)
        return clean

    def _run_counter_check(
        self,
        pos_weight: float,
        neg_weight: float,
        pros: List[str],
        cons: List[str],
    ) -> str:
        """Single deterministic counter-check. Returns empty string if opinion holds, else rejection reason."""
        total = pos_weight + neg_weight
        if total <= 0.0:
            return "no verified supporting or opposing evidence exists"
        conviction = min(1.0, total / 4.0)
        if conviction < 0.15:
            return f"conviction too low ({int(conviction * 100)}%) to form a reliable opinion"
        hi = max(pos_weight, neg_weight)
        lo = min(pos_weight, neg_weight)
        if hi > 0.0 and (lo / hi) >= 0.75 and pros and cons:
            return "supporting and opposing evidence are nearly tied (unresolved conflict)"
        return ""

    def pool_snapshot(self) -> Dict[str, Any]:
        """Expose strictly separated counts and tags for inspection/verification."""
        return {
            "opinion_memory_count": len(self.opinion_memory),
            "opinion_memory_tag": "generated_opinion",
            "negative_memory_count": len(self.negative_memory),
            "negative_memory_tag": "counter_case_rejected",
            "max_opinion_passes": MAX_OPINION_PASSES,
            "max_counter_checks": MAX_COUNTER_CHECKS,
        }

    def clear_non_fact_pools(self) -> None:
        """Clear generated opinions and negative memory without touching verified facts."""
        self.opinion_memory.clear()
        self.negative_memory.clear()

    def form_opinion(self, concept_id: str) -> OpinionResult:
        key = self._norm_key(concept_id)
        prior_neg = key in self.negative_memory

        nodes = self.mind.memory.lattice.nodes
        node = nodes.get(concept_id)
        if not node:
            reason = "no matching concept found in local graph"
            self.negative_memory[key] = {
                "topic": concept_id,
                "memory_pool": "counter_case_rejected",
                "reason": reason,
                "net_score": 0.0,
                "conviction": 0.0,
            }
            return OpinionResult(
                concept_id,
                "Abstained",
                0.0,
                0.0,
                [],
                [],
                abstained=True,
                counter_reason=reason,
                passes_used=MAX_OPINION_PASSES,
                counter_checks_used=MAX_COUNTER_CHECKS,
                memory_pool="counter_case_rejected",
                prior_negative_hit=prior_neg,
            )

        if not self.mind.permissions.allow_opinion_formation:
            return OpinionResult(
                node.label,
                "Abstained",
                0.0,
                0.0,
                [],
                [],
                abstained=True,
                notice="opinion formation is disabled by the current permissions.",
                passes_used=0,
                counter_checks_used=0,
                memory_pool="counter_case_rejected",
                prior_negative_hit=prior_neg,
            )

        # ---- Pass 1 (hard cap: MAX_OPINION_PASSES = 1): score clean, deduplicated edges ----
        pos_weight = 0.0
        neg_weight = 0.0
        pros: List[str] = []
        cons: List[str] = []

        out_edges = self._dedup_edges(self.mind.memory.lattice.out_edges.get(concept_id, []))
        in_edges = self._dedup_edges(self.mind.memory.lattice.in_edges.get(concept_id, []))

        for edge in out_edges:
            tgt = nodes.get(edge.target)
            if not tgt:
                continue
            tgt_is_risk = any(w in tgt.label.lower().split() for w in _RISK_TERMS)
            if edge.relation in _POSITIVE_RELS:
                if tgt_is_risk:
                    neg_weight += edge.weight
                    cons.append(f"{edge.relation} {tgt.label}")
                else:
                    pos_weight += edge.weight
                    pros.append(f"{edge.relation.replace('_', ' ')} {tgt.label}")
            elif edge.relation in _NEGATIVE_RELS:
                if tgt_is_risk:
                    pos_weight += edge.weight
                    pros.append(f"prevents/inhibits {tgt.label}")
                else:
                    neg_weight += edge.weight
                    cons.append(f"{edge.relation} {tgt.label}")

        for edge in in_edges:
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
        unique_pros = list(dict.fromkeys(pros))
        unique_cons = list(dict.fromkeys(cons))

        # ---- Pass 2 (hard cap: MAX_COUNTER_CHECKS = 1): independent counter-check ----
        counter_reason = self._run_counter_check(pos_weight, neg_weight, unique_pros, unique_cons)
        if counter_reason:
            # Save strictly inside negative_memory (deduplicated by key); NEVER mix into verified facts!
            self.negative_memory[key] = {
                "topic": node.label,
                "memory_pool": "counter_case_rejected",
                "reason": counter_reason,
                "net_score": round(net, 3),
                "conviction": round(conviction, 3),
                "pros": unique_pros[:4],
                "cons": unique_cons[:4],
            }
            return OpinionResult(
                topic=node.label,
                stance="Abstained",
                net_score=round(net, 3),
                conviction=round(conviction, 3),
                pros=unique_pros,
                cons=unique_cons,
                abstained=True,
                counter_reason=counter_reason,
                passes_used=MAX_OPINION_PASSES,
                counter_checks_used=MAX_COUNTER_CHECKS,
                memory_pool="counter_case_rejected",
                prior_negative_hit=prior_neg,
            )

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

        # Store strictly in opinion_memory pool (NEVER pollute verified facts or episodic fact memory).
        self.opinion_memory[key] = {
            "topic": node.label,
            "stance": stance,
            "memory_pool": "generated_opinion",
            "net_score": round(net, 3),
            "conviction": round(conviction, 3),
        }
        # Clear any stale prior negative entry now that verified evidence supports a stance.
        self.negative_memory.pop(key, None)

        return OpinionResult(
            topic=node.label,
            stance=stance,
            net_score=round(net, 3),
            conviction=round(conviction, 3),
            pros=unique_pros,
            cons=unique_cons,
            analogy_note=analogy_note,
            abstained=False,
            passes_used=MAX_OPINION_PASSES,
            counter_checks_used=MAX_COUNTER_CHECKS,
            memory_pool="generated_opinion",
            prior_negative_hit=prior_neg,
        )
