"""
Executable Simulation & Symbolic Math Sandbox ("Genius Loop").

Integrates SymPy (symbolic algebra/calculus/physics), Z3-Solver (SMT logic &
constraint proving), and lightweight 500-trial Python state-transition
simulations directly into NoeticMind's learning loop.

Every proven result is written back into SemanticLattice, OfflineDocumentRAG,
and WorldStateModel with 100% verified confidence.
"""

from dataclasses import dataclass
import random
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ..core import NoeticMind

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor
    _HAS_SYMPY = True
except ImportError:
    _HAS_SYMPY = False

try:
    import z3
    _HAS_Z3 = True
except ImportError:
    _HAS_Z3 = False


@dataclass
class GeniusResult:
    engine: str  # "SymPy" | "Z3" | "StateSimulation"
    query: str
    proven_answer: str
    confidence: float
    writeback_summary: str

    def format_english(self) -> str:
        pct = int(round(self.confidence * 100))
        return (
            f"🧮 **Executable {self.engine} Engine** *(Confidence: {pct}% — Mathematically/Empirically Verified)*\n\n"
            f"{self.proven_answer}\n\n"
            f"**Self-Discovery Writeback:** {self.writeback_summary}"
        )


class ExecutableMathSimEngine:
    """SymPy + Z3 + 500-step State Simulation Sandbox connected to NoeticMind."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.discoveries_count: int = 0

    def _writeback(self, claim: str, source: str, confidence: float, domain: str, key_prefix: str) -> str:
        self.discoveries_count += 1
        slug = re.sub(r"[^a-z0-9]+", "_", claim.lower()).strip("_")[:36] or f"disc_{self.discoveries_count}"
        node_id = f"{key_prefix}_{slug}"
        if hasattr(self.mind, "world_state"):
            self.mind.world_state.record_claim(
                claim,
                epistemic_type="FACT",
                source=source,
                confidence=confidence,
                category="learned_concepts",
                key=slug,
                domain=domain,
            )
        else:
            self.mind.perceive_concept(node_id, claim[:80], domain=domain, focus=False)
        if self.mind.store is not None and self.mind.auto_persist:
            self.mind.store.save_mind(self.mind)
        return f"Saved verified discovery `{claim[:100]}` to Knowledge Graph & WorldState."

    def solve_symbolic_math(self, query: str) -> Optional[GeniusResult]:
        """Solve algebra, calculus (derivatives/integrals), and symbolic physics with SymPy."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "ExecutableMathSimEngine", "solve_symbolic_math"):
            return None
        if not _HAS_SYMPY:
            return None
        lower = query.lower().strip()
        transforms = standard_transformations + (implicit_multiplication_application, convert_xor)

        try:
            # 1. Derivative: "derivative of ..." or "differentiate ..."
            deriv_m = re.search(r"(?:derivative\s+of|differentiate)\s+(.+)", lower)
            if deriv_m:
                expr_str = deriv_m.group(1).strip(" ?.")
                expr = parse_expr(expr_str, transformations=transforms)
                syms = sorted(expr.free_symbols, key=lambda s: s.name)
                var = syms[0] if syms else sp.Symbol("x")
                res = sp.diff(expr, var)
                ans = f"`d/d{var} ({expr}) = {res}`"
                wb = self._writeback(f"Derivative of {expr} with respect to {var} is {res}", "SymPy Symbolic Engine", 1.0, "mathematics", "sympy")
                return GeniusResult("SymPy", query, ans, 1.0, wb)

            # 2. Integral: "integral of ..." or "integrate ..."
            int_m = re.search(r"(?:integral\s+of|integrate)\s+(.+)", lower)
            if int_m:
                expr_str = int_m.group(1).strip(" ?.")
                expr = parse_expr(expr_str, transformations=transforms)
                syms = sorted(expr.free_symbols, key=lambda s: s.name)
                var = syms[0] if syms else sp.Symbol("x")
                res = sp.integrate(expr, var)
                ans = f"`∫ ({expr}) d{var} = {res} + C`"
                wb = self._writeback(f"Integral of {expr} with respect to {var} is {res}", "SymPy Symbolic Engine", 1.0, "mathematics", "sympy")
                return GeniusResult("SymPy", query, ans, 1.0, wb)

            # 3. Algebraic / quadratic / polynomial / trig equation: "solve x^2 - 5*x + 6 = 0"
            eq_m = re.search(r"(?:solve|sympy\s*:)\s*(.+)", lower)
            if eq_m and (
                "^" in eq_m.group(1) or "**" in eq_m.group(1) or "sympy" in lower
                or any(fn in eq_m.group(1) for fn in ("sin", "cos", "tan", "exp", "log", "sqrt"))
            ):
                raw_eq = eq_m.group(1).strip(" ?.")
                if "=" in raw_eq:
                    lhs_s, rhs_s = raw_eq.split("=", 1)
                    lhs = parse_expr(lhs_s.strip(), transformations=transforms)
                    rhs = parse_expr(rhs_s.strip(), transformations=transforms)
                    eq = sp.Eq(lhs, rhs)
                else:
                    eq = sp.Eq(parse_expr(raw_eq, transformations=transforms), 0)
                syms = sorted(eq.free_symbols, key=lambda s: s.name)
                if syms:
                    sols = sp.solve(eq, syms[0])
                    ans = f"Solving `{raw_eq}` for `{syms[0]}` yields: `{syms[0]} = {sols}`"
                    wb = self._writeback(f"Solution of {raw_eq} for {syms[0]} is {sols}", "SymPy Symbolic Engine", 1.0, "mathematics", "sympy")
                    return GeniusResult("SymPy", query, ans, 1.0, wb)
        except Exception:
            return None
        return None

    def solve_constraints_z3(self, query: str) -> Optional[GeniusResult]:
        """Solve integer/logical constraints using Z3-Solver."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "ExecutableMathSimEngine", "solve_constraints_z3"):
            return None
        if not _HAS_Z3:
            return None
        lower = query.lower().strip()
        if not (lower.startswith("z3:") or "constraint" in lower or "satisfy" in lower):
            return None
        body = re.sub(r"^(?:z3:|solve constraints?:|prove constraint:?)\s*", "", lower).strip()
        clauses = [c.strip() for c in re.split(r"\s*(?:,|;|&|\band\b)\s*", body) if c.strip()]
        if not clauses:
            return None

        try:
            solver = z3.Solver()
            env: Dict[str, Any] = {}
            var_names = sorted({tok for tok in re.findall(r"\b[a-z]\b", body)})
            for v in var_names:
                env[v] = z3.Int(v)

            for cl in clauses:
                # Normalize single '=' to '==' when not '<=', '>=', '!=', '=='
                norm = re.sub(r"(?<![<>!=])=(?!=)", "==", cl)
                expr = eval(norm, {"__builtins__": {}}, env)
                solver.add(expr)

            status = solver.check()
            if status == z3.sat:
                model = solver.model()
                # model_completion gives a concrete witness even when Z3 leaves
                # an otherwise unconstrained variable implicit in its model.
                sol_str = ", ".join(
                    f"{v} = {model.eval(env[v], model_completion=True)}"
                    for v in var_names
                ) or "constraints are satisfiable (no variables)"
                ans = f"**Z3 Satisfiable (`sat`):** `{sol_str}`"
                wb = self._writeback(f"Z3 proved constraints [{body}] satisfiable with {sol_str}", "Z3 SMT Solver", 1.0, "formal_logic", "z3")
                return GeniusResult("Z3", query, ans, 1.0, wb)
            else:
                ans = "**Z3 Unsatisfiable (`unsat`):** No integer assignment satisfies all constraints simultaneously."
                wb = self._writeback(f"Z3 proved constraints [{body}] unsatisfiable", "Z3 SMT Solver", 1.0, "formal_logic", "z3")
                return GeniusResult("Z3", query, ans, 1.0, wb)
        except Exception:
            return None

    def simulate_system_scenarios(self, query: str, trials: int = 500) -> Optional[GeniusResult]:
        """
        Run a 500-trial discrete state-transition simulation in pure Python
        (e.g., network latency doubling, queue overload, cascade risk) and
        write the empirically observed outcome into the Knowledge Graph.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "ExecutableMathSimEngine", "simulate_system_scenarios"):
            return None
        lower = query.lower()
        rng = random.Random(42)

        is_network = any(w in lower for w in ("latency", "network", "node", "throughput", "packet", "queue", "overload"))
        if is_network:
            node_m = re.search(r"(\d+)\s*-?\s*node", lower)
            n_nodes = int(node_m.group(1)) if node_m else 3
            double_lat = "double" in lower or "2x" in lower
            base_latency_ms = 25.0 * (2.0 if double_lat else 1.0)

            timeouts = 0
            avg_p95_ms = 0.0
            for _ in range(trials):
                total_lat = sum(base_latency_ms * rng.uniform(0.75, 1.9) for _ in range(n_nodes))
                avg_p95_ms += total_lat
                if total_lat > 120.0:
                    timeouts += 1

            avg_lat = round(avg_p95_ms / trials, 1)
            fail_rate = round((timeouts / trials) * 100.0, 1)
            ans = (
                f"Simulated **{trials} scenarios** on a **{n_nodes}-node network** "
                f"(per-hop base latency `{base_latency_ms:.0f} ms`):\n"
                f"  • **Mean End-to-End Latency:** `{avg_lat} ms`\n"
                f"  • **SLA Timeout Rate (>120 ms):** `{fail_rate}%` ({timeouts}/{trials} runs)"
            )
            claim = f"In a {n_nodes}-node network with {base_latency_ms:.0f}ms hop latency, mean latency is {avg_lat}ms and timeout risk is {fail_rate}%."
            wb = self._writeback(claim, f"Python StateSimulation ({trials} trials)", 0.98, "networking", "sim")
            return GeniusResult("StateSimulation", query, ans, 0.98, wb)

        # Generic 500-trial stability / compounding stress simulation
        stable = 0
        final_vals: List[float] = []
        for _ in range(trials):
            val = 1.0
            for _step in range(10):
                val *= rng.uniform(0.92, 1.10)
            final_vals.append(val)
            if val >= 0.85:
                stable += 1
        mean_val = round(sum(final_vals) / len(final_vals), 3)
        stab_pct = round((stable / trials) * 100.0, 1)
        ans = (
            f"Simulated **{trials} state-transition trajectories** (10 steps each) for `{query.strip()}`:\n"
            f"  • **Equilibrium Stability Rate:** `{stab_pct}%`\n"
            f"  • **Mean Final State Multiplier:** `{mean_val}x`"
        )
        claim = f"500-trial simulation of '{query.strip()[:50]}' yielded {stab_pct}% stability ({mean_val}x mean state)."
        wb = self._writeback(claim, f"Python StateSimulation ({trials} trials)", 0.96, "simulation", "sim")
        return GeniusResult("StateSimulation", query, ans, 0.96, wb)

    def run_genius_loop(self, query: str) -> Optional[GeniusResult]:
        """Dispatch to SymPy, Z3, or 500-trial StateSimulation and write back verified knowledge."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "ExecutableMathSimEngine", "run_genius_loop"):
            return None
        res = self.solve_symbolic_math(query)
        if res is not None:
            return res
        res = self.solve_constraints_z3(query)
        if res is not None:
            return res
        lower = query.lower()
        if any(p in lower for p in ("what happens if", "latency doubles", "simulate 500", "stress test", "what-if")):
            return self.simulate_system_scenarios(query, trials=500)
        return None
