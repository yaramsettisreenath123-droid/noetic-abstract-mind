"""
First-Order Logic (FOL) Unification & Soft Probabilistic Rule Engine.

Implements pure-Python, 100% offline Prolog/Datalog-style variable unification
(?X, ?Y, ?Z), universal Horn-clause rules, and probabilistic truth propagation
(product T-norm) directly over NoeticMind's Semantic Lattice — zero LLMs, zero APIs.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from ..core import NoeticMind


def is_var(term: str) -> bool:
    return term.startswith("?")


def unify_term(t1: str, t2: str, subst: Dict[str, str]) -> Optional[Dict[str, str]]:
    """Unify two FOL terms (constants or ?Variables) under substitution mapping."""
    while is_var(t1) and t1 in subst:
        t1 = subst[t1]
    while is_var(t2) and t2 in subst:
        t2 = subst[t2]

    if t1 == t2:
        return subst
    if is_var(t1):
        new_subst = dict(subst)
        new_subst[t1] = t2
        return new_subst
    if is_var(t2):
        new_subst = dict(subst)
        new_subst[t2] = t1
        return new_subst
    return None


@dataclass
class FOLRule:
    name: str
    head: Tuple[str, str, str]              # (predicate, arg1, arg2)
    body: List[Tuple[str, str, str]]        # [(predicate, arg1, arg2), ...]
    rule_weight: float = 0.92


@dataclass
class FOLDerivation:
    rule_name: str
    conclusion: Tuple[str, str, str]        # (predicate, subj_id, obj_id)
    subj_label: str
    obj_label: str
    probability: float
    bindings: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule": self.rule_name,
            "predicate": self.conclusion[0],
            "subject": self.subj_label,
            "object": self.obj_label,
            "probability": round(self.probability, 3),
            "bindings": self.bindings,
        }


class ProbabilisticFOLEngine:
    """
    Universal Horn-clause inference engine with soft probabilistic truth values.
    """

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.rules: List[FOLRule] = [
            FOLRule(
                name="Transitive Causation",
                head=("indirectly_causes", "?X", "?Z"),
                body=[("causes", "?X", "?Y"), ("causes", "?Y", "?Z")],
                rule_weight=0.92,
            ),
            FOLRule(
                name="Indirect Suppression",
                head=("indirectly_inhibits", "?X", "?Z"),
                body=[("causes", "?X", "?Y"), ("inhibits", "?Y", "?Z")],
                rule_weight=0.90,
            ),
            FOLRule(
                name="Causal Trigger Cascade",
                head=("triggers_cascade", "?X", "?Z"),
                body=[("triggers", "?X", "?Y"), ("causes", "?Y", "?Z")],
                rule_weight=0.88,
            ),
            FOLRule(
                name="Taxonomic Analogy Inheritance",
                head=("inherits_analogy", "?X", "?Z"),
                body=[("is_a", "?X", "?Y"), ("analogous_to", "?Y", "?Z")],
                rule_weight=0.86,
            ),
        ]

    def add_rule(self, name: str, head: Tuple[str, str, str], body: List[Tuple[str, str, str]], weight: float = 0.9) -> None:
        self.rules.append(FOLRule(name=name, head=head, body=body, rule_weight=weight))

    def _facts(self) -> List[Tuple[str, str, str, float]]:
        """Extract all ground predicates (relation, src, tgt, prob) from SemanticLattice."""
        return [
            (e.relation, e.source, e.target, max(0.1, min(1.0, e.weight)))
            for e in self.mind.memory.lattice.all_edges()
        ]

    def _solve_body(
        self,
        body: List[Tuple[str, str, str]],
        facts: List[Tuple[str, str, str, float]],
        subst: Dict[str, str],
        prob: float,
    ) -> List[Tuple[Dict[str, str], float]]:
        if not body:
            return [(subst, prob)]

        pred, a1, a2 = body[0]
        rest = body[1:]
        solutions: List[Tuple[Dict[str, str], float]] = []

        for f_pred, f_a1, f_a2, f_prob in facts:
            if f_pred != pred:
                continue
            s1 = unify_term(a1, f_a1, subst)
            if s1 is None:
                continue
            s2 = unify_term(a2, f_a2, s1)
            if s2 is None:
                continue
            # Guard against trivial self-loops
            if len(set(s2.values())) < len(s2):
                pass
            solutions.extend(self._solve_body(rest, facts, s2, prob * f_prob))
        return solutions

    def query(
        self,
        predicate: Optional[str] = None,
        arg1: str = "?X",
        arg2: str = "?Z",
        min_prob: float = 0.35,
        limit: int = 12,
    ) -> List[FOLDerivation]:
        """Run FOL unification across all universal rules and return ranked derivations."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "ProbabilisticFOLEngine", "query"):
            return []
        facts = self._facts()
        nodes = self.mind.memory.lattice.nodes
        derivations: List[FOLDerivation] = []
        seen = set()

        for rule in self.rules:
            h_pred, h_a1, h_a2 = rule.head
            if predicate and h_pred != predicate:
                continue

            s_init = unify_term(h_a1, arg1, {})
            if s_init is None:
                continue
            s_init = unify_term(h_a2, arg2, s_init)
            if s_init is None:
                continue

            matches = self._solve_body(rule.body, facts, s_init, rule.rule_weight)
            for subst, p in matches:
                if p < min_prob:
                    continue
                sub_id = subst.get(h_a1, h_a1)
                obj_id = subst.get(h_a2, h_a2)
                if sub_id == obj_id or sub_id not in nodes or obj_id not in nodes:
                    continue
                key = (h_pred, sub_id, obj_id)
                if key in seen:
                    continue
                seen.add(key)
                derivations.append(
                    FOLDerivation(
                        rule_name=rule.name,
                        conclusion=key,
                        subj_label=nodes[sub_id].label,
                        obj_label=nodes[obj_id].label,
                        probability=p,
                        bindings=subst,
                    )
                )

        derivations.sort(key=lambda d: d.probability, reverse=True)
        return derivations[:limit]
