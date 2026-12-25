"""Bounded, CPU-only equation discovery across simple flow domains."""

from dataclasses import dataclass
import math
import re
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..memory.models import AbstractionLevel


@dataclass
class DiscoveredRule:
    domain: str
    inputs: Tuple[str, str]
    expression: str
    mean_squared_error: float
    experiments: int
    verified_cases: int
    verified: bool
    held_out_cases: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "domain": self.domain,
            "inputs": list(self.inputs),
            "expression": self.expression,
            "mean_squared_error": round(self.mean_squared_error, 8),
            "experiments": self.experiments,
            "verified_cases": self.verified_cases,
            "verified": self.verified,
            "held_out_cases": self.held_out_cases,
        }


@dataclass
class DiscoveryReport:
    status: str
    experiments_run: int
    rules: List[DiscoveredRule]
    shared_invariant: Optional[str]
    verification_scope: str
    message: str
    held_out_cases: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "experiments_run": self.experiments_run,
            "rules": [rule.to_dict() for rule in self.rules],
            "shared_invariant": self.shared_invariant,
            "verification_scope": self.verification_scope,
            "message": self.message,
            "held_out_cases": self.held_out_cases,
        }

    def format_english(self) -> str:
        if self.status != "verified":
            return (
                f"**Autonomous Discovery:** {self.message}\n"
                f"Experiments run: {self.experiments_run}. No unverified rule was saved."
            )
        lines = [
            "**Autonomous Discovery Result**",
            f"I tested {self.experiments_run} simulated cases across networking and economic resource flow.",
        ]
        for rule in self.rules:
            inputs = ", ".join(rule.inputs)
            displayed_expression = re.sub(
                r"\by\b", rule.inputs[1],
                re.sub(r"\bx\b", rule.inputs[0], rule.expression),
            )
            lines.append(
                f"- **{rule.domain}:** delivered flow = `{displayed_expression}` "
                f"(fit error {rule.mean_squared_error:.6g}; verified on {rule.verified_cases} cases; inputs: {inputs})."
            )
        lines.append(
            f"**Shared pattern:** {self.shared_invariant}. "
            f"Verification scope: {self.verification_scope}. This is bounded simulation evidence and finite-grid verification, not a proof for every real value."
        )
        if self.held_out_cases:
            lines.append(f"Held-out continuous samples passed: **{self.held_out_cases}** across both domains.")
        lines.append("I saved the verified rules and their cross-domain link in local memory.")
        return "\n".join(lines)


_Model = Tuple[str, Callable[[float, float], float], float]


class AutonomousDiscoveryEngine:
    """Find a simple shared flow equation using bounded active experiments."""

    _domains = (
        ("networking", ("packet_demand", "link_capacity")),
        ("economics", ("resource_demand", "available_supply")),
    )

    def __init__(self, mind):
        self.mind = mind
        self.last_report: Optional[DiscoveryReport] = None
        self.last_seed: int = 0

    def run(
        self,
        max_experiments: int = 48,
        max_input: int = 10,
        seed: int = 0,
    ) -> Optional[DiscoveryReport]:
        """Run two bounded simulations, fit candidate equations, and verify on a grid."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AutonomousDiscoveryEngine", "run"):
            return None
        if not 4 <= max_experiments <= 200:
            raise ValueError("max_experiments must be between 4 and 200")
        if not 2 <= max_input <= 100:
            raise ValueError("max_input must be between 2 and 100")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.last_seed = seed

        per_domain_budget = max(2, max_experiments // len(self._domains))
        rules: List[DiscoveredRule] = []
        total_experiments = 0
        grid = [(x, y) for x in range(max_input + 1) for y in range(max_input + 1)]
        held_out_passed = 0
        held_out_total = 0

        for domain, input_names in self._domains:
            samples = self._run_curiosity_loop(domain, grid, per_domain_budget, seed)
            total_experiments += len(samples)
            models = self._fit_models(samples)
            if not models:
                continue
            expression, predict, error = models[0]
            verified_cases = 0
            verified = True
            for x, y in grid:
                actual = self._simulate(domain, x, y)
                try:
                    estimated = predict(float(x), float(y))
                except (ArithmeticError, OverflowError, ValueError):
                    verified = False
                    break
                if not math.isfinite(estimated) or abs(estimated - actual) > 1e-9:
                    verified = False
                    break
                verified_cases += 1
            held_passed, held_total = self._verify_fractional_cases(
                domain, predict, max_input, seed
            )
            held_out_passed += held_passed
            held_out_total += held_total
            if held_passed != held_total:
                verified = False
            rules.append(DiscoveredRule(
                domain=domain,
                inputs=input_names,
                expression=expression,
                mean_squared_error=error,
                experiments=len(samples),
                verified_cases=verified_cases,
                verified=verified,
                held_out_cases=held_passed,
            ))

        shared = (
            rules[0].expression
            if len(rules) == len(self._domains)
            and all(rule.verified for rule in rules)
            and len({rule.expression for rule in rules}) == 1
            else None
        )
        scope = f"all integer input pairs from 0 through {max_input} in each simulation"
        if shared:
            report = DiscoveryReport(
                "verified",
                total_experiments,
                rules,
                shared,
                scope,
                "A common rule fit and passed the finite verification grid in both domains.",
                held_out_passed,
            )
            self._save_verified_rules(report)
        else:
            report = DiscoveryReport(
                "unverified",
                total_experiments,
                rules,
                None,
                scope,
                "The candidate equations did not produce the same verified rule in both domains.",
                held_out_passed,
            )
        self.last_report = report
        self._record_discovery(report)
        return report

    def _record_discovery(self, report: DiscoveryReport) -> None:
        if self.mind.store is not None and self.mind.auto_persist:
            self.mind.store.save_discovery_report(report.to_dict(), seed=self.last_seed)

    def get_history(self, limit: int = 10) -> List[Dict[str, object]]:
        if self.mind.store is None:
            return []
        return self.mind.store.load_discovery_history(limit)

    def _verify_fractional_cases(
        self,
        domain: str,
        predict: Callable[[float, float], float],
        max_input: int,
        seed: int,
    ) -> Tuple[int, int]:
        rng = random.Random(seed)
        passed = 0
        cases = []
        while len(cases) < 30:
            x = rng.uniform(0.0, float(max_input))
            y = rng.uniform(0.0, float(max_input))
            point = (round(x, 4), round(y, 4))
            if point not in cases:
                cases.append(point)
        for x, y in cases:
            actual = self._simulate(domain, x, y)
            try:
                estimated = predict(x, y)
            except (ArithmeticError, OverflowError, ValueError):
                continue
            if math.isfinite(estimated) and abs(estimated - actual) <= 1e-9:
                passed += 1
        return passed, len(cases)

    def _simulate(self, domain: str, demand: float, capacity: float) -> float:
        demand = max(0.0, demand)
        capacity = max(0.0, capacity)
        if domain == "networking":
            return min(demand, capacity)
        if domain == "economics":
            return min(demand, capacity)
        raise ValueError(f"Unknown discovery domain: {domain}")

    def _run_curiosity_loop(
        self,
        domain: str,
        grid: Sequence[Tuple[int, int]],
        budget: int,
        seed: int,
    ) -> List[Tuple[float, float, float]]:
        seeds = [(0, 0), (0, max(x for x, _ in grid)), (max(y for _, y in grid), 0)]
        if budget > len(seeds):
            high = max(x for x, _ in grid)
            seeds.append((high, high))
        samples: List[Tuple[float, float, float]] = []
        sampled = set()

        for x, y in seeds[:budget]:
            samples.append((float(x), float(y), self._simulate(domain, x, y)))
            sampled.add((x, y))

        while len(samples) < budget:
            models = self._fit_models(samples)
            candidates = [point for point in grid if point not in sampled]
            if not candidates:
                break
            contenders = models[:5]
            if len(contenders) < 2:
                chosen = candidates[len(candidates) // 2]
            else:
                chosen = max(
                    candidates,
                    key=lambda point: self._prediction_disagreement(contenders, point),
                )
            x, y = chosen
            samples.append((float(x), float(y), self._simulate(domain, x, y)))
            sampled.add(chosen)
        return samples

    def _prediction_disagreement(self, models: Sequence[_Model], point: Tuple[int, int]) -> float:
        predictions = []
        for _, predict, _ in models:
            try:
                value = predict(float(point[0]), float(point[1]))
            except (ArithmeticError, OverflowError, ValueError):
                continue
            if math.isfinite(value):
                predictions.append(value)
        if len(predictions) < 2:
            return 0.0
        average = sum(predictions) / len(predictions)
        return sum((value - average) ** 2 for value in predictions) / len(predictions)

    def _fit_models(self, samples: Sequence[Tuple[float, float, float]]) -> List[_Model]:
        if not samples:
            return []
        formulas: List[Tuple[str, Callable[[float, float], float]]] = [
            ("0", lambda x, y: 0.0),
            ("x", lambda x, y: x),
            ("y", lambda x, y: y),
            ("x + y", lambda x, y: x + y),
            ("x - y", lambda x, y: x - y),
            ("y - x", lambda x, y: y - x),
            ("x * y", lambda x, y: x * y),
            ("min(x, y)", min),
            ("max(x, y)", max),
            ("abs(x - y)", lambda x, y: abs(x - y)),
            ("x / y", lambda x, y: x / y),
        ]
        models: List[_Model] = []
        for expression, predict in formulas:
            try:
                error = sum((predict(x, y) - actual) ** 2 for x, y, actual in samples) / len(samples)
            except (ArithmeticError, OverflowError, ValueError):
                continue
            if math.isfinite(error):
                models.append((expression, predict, error))

        affine = self._fit_affine(samples)
        if affine:
            a, b, c = affine
            expression = f"{a:.4g}*x + {b:.4g}*y + {c:.4g}"
            predict = lambda x, y, a=a, b=b, c=c: a * x + b * y + c
            error = sum((predict(x, y) - actual) ** 2 for x, y, actual in samples) / len(samples)
            if math.isfinite(error):
                models.append((expression, predict, error))
        models.sort(key=lambda model: (round(model[2], 12), len(model[0])))
        return models

    def _fit_affine(self, samples: Sequence[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        """Fit z = a*x + b*y + c with a small Gaussian-elimination solver."""
        if len(samples) < 3:
            return None
        rows = [(x, y, 1.0, actual) for x, y, actual in samples]
        matrix = [
            [sum(row[i] * row[j] for row in rows) for j in range(3)]
            + [sum(row[i] * row[3] for row in rows)]
            for i in range(3)
        ]
        for column in range(3):
            pivot = max(range(column, 3), key=lambda row: abs(matrix[row][column]))
            if abs(matrix[pivot][column]) < 1e-12:
                return None
            matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
            divisor = matrix[column][column]
            matrix[column] = [value / divisor for value in matrix[column]]
            for row in range(3):
                if row == column:
                    continue
                factor = matrix[row][column]
                matrix[row] = [
                    matrix[row][index] - factor * matrix[column][index]
                    for index in range(4)
                ]
        coefficients = tuple(matrix[index][3] for index in range(3))
        return coefficients  # type: ignore[return-value]

    def _save_verified_rules(self, report: DiscoveryReport) -> None:
        invariant = self.mind.perceive_concept(
            "discovery_capacity_limited_flow",
            "Capacity-Limited Flow Invariant",
            domain="universal_systems",
            level=AbstractionLevel.ARCHETYPE,
            properties={
                "equation": report.shared_invariant,
                "verification_scope": report.verification_scope,
                "verified_domains": [rule.domain for rule in report.rules],
                "aliases": ["flow conservation", "capacity limited throughput"],
            },
            structural_roles={
                "demand": "requested resource",
                "capacity": "available resource",
                "output": "delivered resource",
            },
            focus=False,
        )
        rule_ids = []
        for rule in report.rules:
            concept_id = f"discovery_{rule.domain}_flow_rule"
            rule_ids.append(concept_id)
            self.mind.perceive_concept(
                concept_id,
                f"{rule.domain.title()} Flow Rule",
                domain=rule.domain,
                level=AbstractionLevel.SCHEMA,
                properties={
                    "equation": rule.expression,
                    "verified": rule.verified,
                    "verified_cases": rule.verified_cases,
                    "experiments": rule.experiments,
                    "verification_scope": report.verification_scope,
                },
                structural_roles={
                    "demand": rule.inputs[0],
                    "capacity": rule.inputs[1],
                    "output": "delivered flow",
                },
                focus=False,
            )
            self.mind.link(concept_id, invariant.id, "is_a", weight=0.95, is_hierarchical=True)
        if len(rule_ids) == 2:
            self.mind.link(rule_ids[0], rule_ids[1], "analogous_to", weight=0.95)
        self.mind.rag_index.index_document(
            "autonomous_discovery",
            (
                f"Verified shared flow rule: output = {report.shared_invariant}. "
                f"Networking maps packet demand and link capacity to the rule; economics maps resource demand "
                f"and available supply to the same rule. Verification scope: {report.verification_scope}. "
                "This is bounded simulation evidence, not a universal proof."
            ),
        )

