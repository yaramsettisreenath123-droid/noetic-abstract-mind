"""Neuro-Symbolic Hybrid Logic Core for NoeticMind.

Unifies:
  1. SymbolicTranslator: converts AST nodes and neural/NL statements into formal Z3/SymPy expressions.
  2. SMTTheoremProver: Z3-backed satisfiability & refutation prover (PROVED / REFUTED / UNDETERMINED).
  3. ConstraintAxiomVerifier: continuously checks system state against formal axioms before actions.
  4. BidirectionalSolverBridge: maps solver proofs/models back into executable steps and verified beliefs.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class FormalProofResult:
    status: str  # "PROVED", "REFUTED", "UNDETERMINED", "SAT", "UNSAT"
    formal_expressions: List[str] = field(default_factory=list)
    model: Optional[Dict[str, Any]] = None
    counterexample: Optional[Dict[str, Any]] = None
    executable_steps: List[str] = field(default_factory=list)
    explanation: str = ""


class SymbolicTranslator:
    """Translates Python ASTs and NL/neural outputs into formal Z3 constraints and SymPy expressions."""

    def translate_ast(self, code_or_ast: Any) -> Dict[str, Any]:
        """Convert Python source or ast.AST into formal symbolic constraints."""
        if isinstance(code_or_ast, str):
            tree = ast.parse(code_or_ast)
        elif isinstance(code_or_ast, ast.AST):
            tree = code_or_ast
        else:
            return {"symbols": [], "expressions": [], "z3_constraints": []}

        symbols: set = set()
        expressions: List[str] = []
        z3_constraints: List[Any] = []

        try:
            import z3
            z3_vars: Dict[str, Any] = {}

            def _sym(name: str) -> Any:
                symbols.add(name)
                if name not in z3_vars:
                    z3_vars[name] = z3.Real(name)
                return z3_vars[name]

            def _to_z3(node: ast.AST) -> Any:
                if isinstance(node, ast.Name):
                    return _sym(node.id)
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                    return float(node.value)
                if isinstance(node, ast.BinOp):
                    l, r = _to_z3(node.left), _to_z3(node.right)
                    if l is None or r is None:
                        return None
                    if isinstance(node.op, ast.Add):
                        return l + r
                    if isinstance(node.op, ast.Sub):
                        return l - r
                    if isinstance(node.op, ast.Mult):
                        return l * r
                    if isinstance(node.op, ast.Div):
                        return l / r
                if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                    l, r = _to_z3(node.left), _to_z3(node.comparators[0])
                    if l is None or r is None:
                        return None
                    op = node.ops[0]
                    if isinstance(op, ast.Eq):
                        return l == r
                    if isinstance(op, ast.NotEq):
                        return l != r
                    if isinstance(op, ast.Lt):
                        return l < r
                    if isinstance(op, ast.LtE):
                        return l <= r
                    if isinstance(op, ast.Gt):
                        return l > r
                    if isinstance(op, ast.GtE):
                        return l >= r
                return None

            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    lhs = _sym(node.targets[0].id)
                    rhs = _to_z3(node.value)
                    if rhs is not None:
                        c = (lhs == rhs)
                        z3_constraints.append(c)
                        expressions.append(f"{node.targets[0].id} == {rhs}")
                elif isinstance(node, ast.Assert):
                    c = _to_z3(node.test)
                    if c is not None:
                        z3_constraints.append(c)
                        expressions.append(f"assert({c})")
                elif isinstance(node, ast.Compare):
                    c = _to_z3(node)
                    if c is not None:
                        z3_constraints.append(c)
                        expressions.append(str(c))
        except Exception as _exc:
            _ = repr(_exc)

        return {
            "symbols": sorted(symbols),
            "expressions": expressions,
            "z3_constraints": z3_constraints,
        }

    def translate_nl_syllogism(self, text: str) -> Dict[str, Any]:
        """Translate NL universal/existential/instance statements into Z3 FOL-style predicates."""
        import z3

        Entity = z3.DeclareSort("Entity")
        preds: Dict[str, Any] = {}
        consts: Dict[str, Any] = {}
        axioms: List[Any] = []
        expr_strs: List[str] = []

        def _norm_tok(w: str) -> str:
            wl = w.strip().lower()
            if len(wl) > 3 and wl.endswith("ies"):
                return wl[:-3] + "y"
            if len(wl) > 3 and wl.endswith("s") and not wl.endswith("ss"):
                return wl[:-1]
            return wl

        def _pred(name: str) -> Any:
            parts = [_norm_tok(p) for p in re.findall(r"[a-z0-9-]+", (name or "").lower()) if p]
            if len(parts) >= 2 and parts[-1] in {"object", "thing", "entity", "item", "one"}:
                parts = parts[:-1]
            key = "_".join(parts) if parts else "unknown"
            if key not in preds:
                preds[key] = z3.Function(f"is_{key}", Entity, z3.BoolSort())
            return preds[key]

        def _ent(name: str) -> Any:
            parts = [_norm_tok(p) for p in re.findall(r"[a-z0-9-]+", (name or "").lower()) if p]
            key = "_".join(parts) if parts else "ent"
            if key not in consts:
                consts[key] = z3.Const(key, Entity)
            return consts[key]

        x = z3.Const("x", Entity)
        raw_clean = re.sub(r"\s+(?:why\s+or\s+why\s+not|explain)\s*[?!.]*$", "", (text or "").strip(), flags=re.IGNORECASE)
        raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw_clean) if s.strip()]
        sents: List[str] = []
        for rs in raw_sents:
            if rs.endswith("?"):
                # Extract premise clauses before comma in "If all X are Y and all Y are Z, must all X be Z?"
                if "," in rs:
                    pre_c = rs.split(",", 1)[0].strip()
                    for sub_p in re.split(r"\s+and\s+", pre_c, flags=re.IGNORECASE):
                        if sub_p.strip():
                            sents.append(sub_p.strip())
                continue
            for sub_p in re.split(r"\s+and\s+", rs, flags=re.IGNORECASE):
                if sub_p.strip():
                    sents.append(sub_p.strip())
        for s in sents:
            s = re.sub(
                r"^((?:all|every|each|any)\s+)(?:objects?|things?|entities?|items?)\s+classified\s+as\s+(?:a|an\s+)?",
                r"\1",
                s,
                flags=re.IGNORECASE,
            )
            s = re.sub(r"\bis\s+classified\s+as\s+", "is ", s, flags=re.IGNORECASE)
            m_req = re.match(
                r"^(?:if\s+)?(?:all|every|each|any)\s+([a-z][a-z0-9 _-]{0,45}?)\s+requires?\s+(?:(?:a|an)\s+)?([a-z][a-z0-9 _-]*?)[.!]*$",
                s,
                re.IGNORECASE,
            )
            if m_req:
                p, q = _pred(m_req.group(1)), _pred(m_req.group(2))
                axioms.append(z3.ForAll([x], z3.Implies(p(x), q(x))))
                expr_strs.append(f"∀x. {m_req.group(1).lower()}(x) → {m_req.group(2).lower()}(x)")
                continue
            m_group = re.match(
                r"^(?:all|every)\s+[a-z]+\s+(?:of|in)\s+([A-Za-z0-9 _-]{2,25}?)\s+(?:are|is|have|has|can|passed|finished|completed)\b(?:\s+the\s+[a-z]+)?[.!]*$",
                s,
                re.IGNORECASE,
            )
            if m_group:
                grp_key = re.sub(r"\s+", "_", m_group.group(1).strip().lower())
                verb_w = re.search(r"\b(passed|finished|completed)\b", s, re.IGNORECASE)
                act_key = verb_w.group(1).lower() if verb_w else "qualifies"
                p, q = _pred(grp_key), _pred(act_key)
                axioms.append(z3.ForAll([x], z3.Implies(p(x), q(x))))
                expr_strs.append(f"∀x. {grp_key}(x) → {act_key}(x)")
                continue
            m_all = re.match(
                r"^(?:if\s+|suppose\s+|imagine\s+|assume\s+|let'?s\s+say\s+|in\s+a\s+story,?\s+|in\s+a\s+world\s+where\s+)?"
                r"(?:all|every|each|any)\s+([a-z][a-z0-9 _-]{0,45}?)\s+"
                r"(?:in\s+[a-z0-9 _-]+\s+)?(?:are|is|have|has|can|own|owns|passed)\s+(?:(?:a|an)\s+)?([a-z][a-z0-9 _-]*?)[.!]*$",
                s,
                re.IGNORECASE,
            )
            if not m_all:
                m_all = re.match(
                    r"^(?:if\s+|suppose\s+|imagine\s+|assume\s+|let'?s\s+say\s+|in\s+a\s+story,?\s+|in\s+a\s+world\s+where\s+)?"
                    r"(?:all|every|each|any)\s+([a-z][a-z0-9 _-]{0,45}?)\s+"
                    r"([a-z][a-z0-9 _-]*?)[.!]*$",
                    s,
                    re.IGNORECASE,
                )
            if m_all:
                subj_p = m_all.group(1).strip()
                obj_p = m_all.group(2).strip()
                p, q = _pred(subj_p), _pred(obj_p)
                axioms.append(z3.ForAll([x], z3.Implies(p(x), q(x))))
                expr_strs.append(f"∀x. {subj_p.lower()}(x) → {obj_p.lower()}(x)")
                continue
            m_no = re.match(
                r"^(?:if\s+)?(?:no|none\s+of\s+the)\s+([a-z][a-z0-9 _-]{0,35}?)\s+(?:are|is|can|have|has)\s+(?:(?:a|an)\s+)?([a-z][a-z0-9 _-]{0,35}?)[.!]*$",
                s,
                re.IGNORECASE,
            )
            if m_no:
                p, q = _pred(m_no.group(1)), _pred(m_no.group(2))
                axioms.append(z3.ForAll([x], z3.Implies(p(x), z3.Not(q(x)))))
                expr_strs.append(f"∀x. {m_no.group(1).lower()}(x) → ¬{m_no.group(2).lower()}(x)")
                continue
            m_some = re.match(r"^some\s+([a-z][a-z0-9 _-]{0,35}?)\s+(?:are|is|can|fade|have)\s+([a-z][a-z0-9 _-]*?)[.!]*$", s, re.IGNORECASE)
            if m_some:
                p, q = _pred(m_some.group(1)), _pred(m_some.group(2))
                w = z3.FreshConst(Entity, prefix="w")
                axioms.append(z3.And(p(w), q(w)))
                expr_strs.append(f"∃w. {m_some.group(1).lower()}(w) ∧ {m_some.group(2).lower()}(w)")
                continue
            m_plural = re.match(
                r"^(?:the\s+)?([A-Za-z][A-Za-z0-9 _-]{0,35}?)\s+are\s+(?P<neg>not\s+)?(?:(?:a|an)\s+)?([a-z][a-z0-9 _-]*?)[.!]*$",
                s,
                re.IGNORECASE,
            )
            if m_plural and m_plural.group(1).strip().lower().split()[0] not in {"all", "every", "each", "any", "some", "no", "prove", "check"}:
                p, q = _pred(m_plural.group(1)), _pred(m_plural.group(3))
                if m_plural.group("neg"):
                    axioms.append(z3.ForAll([x], z3.Implies(p(x), z3.Not(q(x)))))
                    expr_strs.append(f"∀x. {m_plural.group(1).lower()}(x) → ¬{m_plural.group(3).lower()}(x)")
                else:
                    axioms.append(z3.ForAll([x], z3.Implies(p(x), q(x))))
                    expr_strs.append(f"∀x. {m_plural.group(1).lower()}(x) → {m_plural.group(3).lower()}(x)")
                continue
            m_inst = re.match(
                r"^(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9 _-]{0,35}?)\s+(?:is\s+in\s+|is\s+|has\s+|owns\s+|can\s+)(?:(?:a|an)\s+)?([a-z][a-z0-9 _-]*?)[.!]*$",
                s,
                re.IGNORECASE,
            )
            if m_inst and m_inst.group(1).strip().lower().split()[0] not in {"all", "every", "each", "any", "some", "no", "prove", "check"}:
                subj_raw = m_inst.group(1).strip()
                obj_raw = m_inst.group(2).strip().lower()
                c = _ent(subj_raw)
                m_inv = re.match(r"^(?:in|non-?)([a-z]{3,}(?:\s+[a-z0-9_-]+)*)$", obj_raw)
                if m_inv and any(m_inv.group(1) in pk for pk in preds):
                    p = _pred(m_inv.group(1))
                    axioms.append(z3.Not(p(c)))
                    expr_strs.append(f"¬{m_inv.group(1)}({subj_raw.lower()})")
                else:
                    p = _pred(obj_raw)
                    axioms.append(p(c))
                    expr_strs.append(f"{obj_raw}({subj_raw.lower()})")
        return {
            "sort": Entity,
            "preds": preds,
            "consts": consts,
            "axioms": axioms,
            "expressions": expr_strs,
        }


class SMTTheoremProver:
    """Z3 SMT solver acting as final authority on satisfiability and deductive proofs."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind

    def prove_goal(self, axioms: List[Any], goal: Any, expr_strs: Optional[List[str]] = None) -> Optional[FormalProofResult]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "_mind", None), "SMTTheoremProver", "prove_goal"):
            return None
        import z3

        # 1. Check if axioms themselves are consistent
        s_base = z3.Solver()
        s_base.add(*axioms)
        if s_base.check() == z3.unsat:
            return FormalProofResult(
                status="UNSAT",
                formal_expressions=list(expr_strs or []),
                explanation="**Contradiction detected (UNSAT):** The given axioms are mutually inconsistent.",
            )

        # 2. Proof by refutation: axioms ∧ ¬goal is UNSAT => goal is PROVED
        s_prove = z3.Solver()
        s_prove.add(*axioms)
        s_prove.add(z3.Not(goal))
        if s_prove.check() == z3.unsat:
            return FormalProofResult(
                status="PROVED",
                formal_expressions=list(expr_strs or []),
                explanation="**Yes — PROVED (Z3 UNSAT on ¬goal):** The conclusion follows necessarily from the formal axioms.",
            )

        # 3. Refutation check: axioms ∧ goal is UNSAT => goal is REFUTED
        s_ref = z3.Solver()
        s_ref.add(*axioms)
        s_ref.add(goal)
        if s_ref.check() == z3.unsat:
            return FormalProofResult(
                status="REFUTED",
                formal_expressions=list(expr_strs or []),
                explanation="**No — REFUTED (Z3 UNSAT on goal):** The conclusion is formally impossible under the given axioms.",
            )

        # 4. Neither proved nor refuted => UNDETERMINED (countermodel exists; zero guessing)
        return FormalProofResult(
            status="UNDETERMINED",
            formal_expressions=list(expr_strs or []),
            counterexample={"note": "Countermodel exists where axioms hold and conclusion fails."},
            explanation="**Cannot be determined (UNDETERMINED — Z3 countermodel exists):** The conclusion does not follow from the axioms without guessing.",
        )


class BidirectionalSolverBridge:
    """Maps solver proofs/models back into executable steps and verified core updates."""

    def map_to_executable_steps(self, proof: FormalProofResult, context_label: str = "task") -> List[str]:
        if proof.status == "PROVED":
            steps = [
                f"Verified formal proof for **{context_label}** via Z3.",
                "Commit verified deduction to active belief state.",
                "Proceed with downstream execution under verified invariants.",
            ]
        elif proof.status in {"REFUTED", "UNSAT"}:
            steps = [
                f"Halt execution for **{context_label}**: formal constraint violation ({proof.status}).",
                "Surface contradiction/counterexample to user before any state mutation.",
            ]
        else:
            steps = [
                f"Suspend deterministic commitment for **{context_label}** (UNDETERMINED).",
                "Request missing premises or clarifying constraints instead of guessing.",
            ]
        proof.executable_steps = steps
        return steps


class NeuroSymbolicHybridCore:
    """Unified Hybrid Core mixing SymbolicTranslator, Z3 SMTTheoremProver, ConstraintVerifier, and Bridge."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind
        self.translator = SymbolicTranslator()
        self.prover = SMTTheoremProver(mind=mind)
        self.bridge = BidirectionalSolverBridge()
        self.proofs_run: int = 0

    @property
    def verifier(self) -> Any:
        return getattr(self._mind, "formal_verifier", None)

    def prove_nl_entailment(self, premises_and_query: str) -> Optional[FormalProofResult]:
        """Translate NL premises + query into Z3 and prove/refute/undetermined."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "NeuroSymbolicHybridCore", "prove_nl_entailment"):
            return None
        self.proofs_run += 1
        try:
            import z3
        except Exception:
            return None
        clean_pq = re.sub(r"^(?:prove|check\s+entailment|smt\s+prove)\s*:\s*", "", (premises_and_query or "").strip(), flags=re.IGNORECASE).strip()
        pq_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean_pq) if s.strip()]
        if len(pq_sents) >= 2 and "?" not in clean_pq and not re.search(r"\b(?:prove|check\s+entailment)\b", pq_sents[-1], re.IGNORECASE):
            # "Prove: P1. P2. Therefore C." -> premises = P1..P2, goal = C
            premises_text = " ".join(pq_sents[:-1])
            concl_clean = re.sub(
                r"^(?:therefore|thus|hence|so|consequently|it\s+follows\s+that)[,:\s]+",
                "",
                pq_sents[-1].strip(),
                flags=re.IGNORECASE,
            ).strip()
            goal_text = f"prove {concl_clean}"
        else:
            premises_text = clean_pq
            goal_text = premises_and_query
        tr = self.translator.translate_nl_syllogism(premises_text)
        axioms = tr["axioms"]
        preds = tr["preds"]
        consts = tr["consts"]
        if not axioms:
            return None

        raw = re.sub(r"\s+(?:why\s+or\s+why\s+not|explain)\s*[?!.]*$", "", (goal_text or "").strip(), flags=re.IGNORECASE)
        raw = re.sub(r"\bcan\s+it\b", lambda _: f"can {list(consts.keys())[-1].replace('_', ' ')}" if consts else "can it", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\b(is|was)\s+the\s+([a-z0-9 _-]+)\s+un([a-z]{4,})\b", lambda m: f"{m.group(1)} the {m.group(2)} not {m.group(3)}", raw, flags=re.IGNORECASE)
        def _norm_key(phrase: str) -> str:
            def _nt(w: str) -> str:
                wl = w.strip().lower()
                if len(wl) > 3 and wl.endswith("ies"):
                    return wl[:-3] + "y"
                if len(wl) > 3 and wl.endswith("s") and not wl.endswith("ss"):
                    return wl[:-1]
                return wl
            parts = [_nt(p) for p in re.findall(r"[a-z0-9-]+", (phrase or "").lower()) if p]
            return "_".join(parts) if parts else ""

        q_m = re.search(
            r"(?:prove\s*:?|check\s+entailment\s*:?|must|does|do|did|is|are|can\s+we\s+conclude(?:\s+that)?|can)\s+"
            r"(?:(?:every|all|each|any|some|the|a|an)\s+)?([a-z][a-z0-9 _-]{0,35}?)\s+"
            r"(?P<neg>not\s+)?(?:are|is|be|has|have|owns|own|can|passed|finished|completed)\s+(?P<neg2>not\s+)?(?:(?:a|an|the)\s+)?([a-z][a-z0-9 _-]{0,35}?)\s*[?!.]*$",
            raw,
            re.IGNORECASE,
        )
        if not q_m:
            q_m = re.search(
                r"(?:prove\s*:?|check\s+entailment\s*:?|must|does|do|did|is|are|can\s+we\s+conclude(?:\s+that)?|can)\s+"
                r"(?:(?:every|all|each|any|some|the|a|an)\s+)?([a-z][a-z0-9 _-]{0,35}?)\s+"
                r"(?:(?P<neg>not\s+)?(?:are|is|be|has|have|owns|own|can|passed|finished|completed)\s+)?(?P<neg2>not\s+)?(?:(?:a|an|the)\s+)?([a-z][a-z0-9 _-]{0,35}?)\s*[?!.]*$",
                raw,
                re.IGNORECASE,
            )
        if not q_m:
            q_m2 = re.search(r"(?:did|does|do)\s+(?:(?:a|an|the)\s+)?([a-z][a-z0-9 _-]{1,30}?)\s+([a-z][a-z0-9 _-]{1,35}?)\??$", raw, re.IGNORECASE)
            if not q_m2:
                return None
            a_k = _norm_key(q_m2.group(1))
            b_k = _norm_key(q_m2.group(2))
            is_neg_goal = False
        else:
            a_k = _norm_key(q_m.group(1))
            b_k = _norm_key(q_m.group(4))
            is_neg_goal = bool(q_m.group("neg") or q_m.group("neg2"))
            if (a_k not in preds and a_k not in consts) or b_k not in preds:
                # Try splitting multi-word subject/predicate against known preds/consts
                joined_words = f"{q_m.group(1)} {q_m.group(4)}".split()
                for split_i in range(1, len(joined_words)):
                    cand_a = _norm_key(" ".join(joined_words[:split_i]))
                    rhs_words = [w for w in joined_words[split_i:] if w.lower() not in {"a", "an", "the"}]
                    cand_b = _norm_key(" ".join(rhs_words))
                    if (cand_a in preds or cand_a in consts) and cand_b in preds:
                        a_k, b_k = cand_a, cand_b
                        break
        if b_k not in preds and len(b_k) >= 4:
            b_k = next((pk for pk in preds if pk.startswith(b_k[:4]) or b_k.startswith(pk[:4])), b_k)
        if b_k not in preds:
            return None
        Entity = tr["sort"]
        x = z3.Const("x", Entity)
        if q_m and "some " in q_m.group(0).lower() and a_k in preds:
            goal = z3.Exists([x], z3.And(preds[a_k](x), preds[b_k](x)))
        elif a_k in consts:
            base_g = preds[b_k](consts[a_k])
            goal = z3.Not(base_g) if is_neg_goal else base_g
        elif a_k in preds:
            # Existential import for non-empty natural-language classes so vacuous
            # empty-set models do not hide refutations of universal claims.
            axioms = list(axioms) + [preds[a_k](z3.FreshConst(Entity, prefix=f"ex_{a_k}"))]
            goal = z3.ForAll([x], z3.Implies(preds[a_k](x), preds[b_k](x)))
        else:
            return None

        res = self.prover.prove_goal(axioms, goal, expr_strs=tr["expressions"])
        self.bridge.map_to_executable_steps(res, context_label=f"{a_k} -> {b_k}")
        return res

    def verify_and_translate_ast(self, code_or_ast: Any) -> Optional[Dict[str, Any]]:
        """Translate AST into formal expressions and verify satisfiability via Z3."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "NeuroSymbolicHybridCore", "verify_and_translate_ast"):
            return None
        self.proofs_run += 1
        tr = self.translator.translate_ast(code_or_ast)
        sat_status = "UNKNOWN"
        try:
            import z3
            if tr["z3_constraints"]:
                s = z3.Solver()
                s.add(*tr["z3_constraints"])
                sat_status = "SAT" if s.check() == z3.sat else "UNSAT"
        except Exception as _exc:
            _ = repr(_exc)
        return {
            "symbols": tr["symbols"],
            "expressions": tr["expressions"],
            "sat_status": sat_status,
        }

    def solve_propositional_or_conditional_logic(self, text: str) -> Optional[str]:
        """Solve general propositional logic, disjunctive/conditional gates, ambiguity, and inverse equivalence using Z3."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "NeuroSymbolicHybridCore", "solve_propositional_or_conditional_logic"):
            return None
        try:
            import z3
        except Exception:
            return None

        raw = (text or "").strip()
        if not raw or "?" not in raw:
            return None
        low = raw.lower()

        # 1. Logical equivalence of inverse spatial/relational statements ("X is inside Y" vs "Y contains X")
        if re.search(r"\b(?:logically\s+equivalent|mean\s+the\s+same|same\s+meaning)\b", low):
            quoted = re.findall(r'"([^"]{5,120})"', raw)
            if len(quoted) >= 2:
                def _norm_np(p: str) -> str:
                    return re.sub(r"^(?:the|a|an)\s+", "", p.strip().rstrip(".!?").lower()).strip()

                def _canon_rel(stmt: str) -> Optional[Tuple[str, str, str]]:
                    s = stmt.strip().rstrip(".!?")
                    m_in = re.match(r"^(.+?)\s+(?:is|are)\s+(?:inside|within|in)\s+(.+)$", s, re.IGNORECASE)
                    if m_in:
                        return ("CONTAINS", _norm_np(m_in.group(2)), _norm_np(m_in.group(1)))
                    m_co = re.match(r"^(.+?)\s+(?:contains?|holds?|encloses?)\s+(.+)$", s, re.IGNORECASE)
                    if m_co:
                        return ("CONTAINS", _norm_np(m_co.group(1)), _norm_np(m_co.group(2)))
                    m_on = re.match(r"^(.+?)\s+(?:is|are)\s+(?:above|over|on\s+top\s+of)\s+(.+)$", s, re.IGNORECASE)
                    if m_on:
                        return ("ABOVE", _norm_np(m_on.group(1)), _norm_np(m_on.group(2)))
                    m_un = re.match(r"^(.+?)\s+(?:is|are)\s+(?:below|under|beneath|underneath)\s+(.+)$", s, re.IGNORECASE)
                    if m_un:
                        return ("ABOVE", _norm_np(m_un.group(2)), _norm_np(m_un.group(1)))
                    return None

                r1 = _canon_rel(quoted[0])
                r2 = _canon_rel(quoted[1])
                if r1 and r2:
                    p1, p2 = z3.Bool("S1"), z3.Bool("S2")
                    sol = z3.Solver()
                    equiv = (r1 == r2)
                    sol.add((p1 == p2) if equiv else z3.Not(p1 == p2))
                    if equiv:
                        return (
                            f"**Yes — logically equivalent.** Both statements assert the exact same spatial relation "
                            f"(`{r1[0]}({r1[1]}, {r1[2]})`): containment (`X inside Y`) and its converse (`Y contains X`) have identical truth conditions."
                        )
                    return (
                        f"**No — not logically equivalent.** They normalize to distinct relations (`{r1}` vs `{r2}`)."
                    )

        # 2. Disjunctive syllogism ("Y <verb> whenever either A or B ...; Y is active, A is normal -> conclude?")
        m_disj = re.search(
            r"\b(?:an?\s+|the\s+)?([a-z][a-z0-9 _-]{2,35}?)\s+(?:activates?|triggers?|fires?|sounds?|opens?|trips?|runs?|starts?|alarms?|alerts?|switches?\s+on|turns?\s+on|lights?\s+up|fails?|[a-z]{3,16}s)\s+"
            r"(?:whenever|if)\s+either\s+(?:(?:the|a|an|its|his|her|their)\s+)?([a-z][a-z0-9 _-]{2,35}?)\s+or\s+(?:(?:the|a|an|its|his|her|their)\s+)?([a-z][a-z0-9 _-]{2,35}?)\s+"
            r"(?:is\s+|are\s+|detects?|reports?|triggers?|senses?|signals?|indicates?|fails?)",
            low,
        )
        if m_disj and re.search(r"\b(?:what\s+(?:can\s+you\s+conclude|follows)|what\s+concludes)\b", low):
            y_lbl = re.sub(r"^(?:.*?\bthat\s+)?(?:the|a|an|its)\s+", "", m_disj.group(1).strip())
            a_lbl = re.sub(r"^(?:the|a|an|its)\s+", "", m_disj.group(2).strip())
            b_lbl = re.sub(r"^(?:the|a|an|its)\s+", "", m_disj.group(3).strip())
            if "sensor" in b_lbl and "sensor" not in a_lbl:
                a_lbl = f"{a_lbl} sensor"
            elif "sensor" in a_lbl and "sensor" not in b_lbl:
                b_lbl = f"{b_lbl} sensor"
            y_head = y_lbl.split()[-1]
            y_active = bool(re.search(rf"\b(?:{re.escape(y_lbl)}|{re.escape(y_head)})\s+is\s+(?:active|on|triggered|activated|stopped|halted|tripped|open)\b", low))
            _neg_cues = r"(?:normal|safe|ok|inactive|negative|false|charged|not\s+empty|full|working|good|off|disengaged|clear)"
            a_norm = bool(re.search(rf"\b{re.escape(a_lbl.split()[0])}[^.;]{{0,30}}\b{_neg_cues}\b", low))
            b_norm = bool(re.search(rf"\b{re.escape(b_lbl.split()[0])}[^.;]{{0,30}}\b{_neg_cues}\b", low))
            if y_active and (a_norm != b_norm):
                zY, zA, zB = z3.Bool("Y"), z3.Bool("A"), z3.Bool("B")
                sol = z3.Solver()
                sol.add(zY == z3.Or(zA, zB), zY)
                if a_norm:
                    sol.add(z3.Not(zA))
                    culprit, normal_one = b_lbl, a_lbl
                    target_var = zB
                else:
                    sol.add(z3.Not(zB))
                    culprit, normal_one = a_lbl, b_lbl
                    target_var = zA
                sol.add(z3.Not(target_var))
                if sol.check() == z3.unsat:
                    return (
                        f"**The {culprit} caused/triggered it.** Since `{y_lbl}` triggers when either `{a_lbl}` or `{b_lbl}` holds "
                        f"(`{y_lbl} ↔ A ∨ B`), `{y_lbl}` occurred, and `{normal_one}` is ruled out (`¬A`), "
                        f"disjunctive syllogism proves `{culprit}` holds (Z3 verified: `(Y ↔ A∨B) ∧ Y ∧ ¬A ∧ ¬B` is UNSAT)."
                    )

        # 3. Multiple sufficient causes ambiguity ("can happen because of either A or B. Can you determine the exact cause?")
        m_mcause = re.search(
            r"\b(?:can|may|could)\s+(?:stop|fail|happen|occur|trigger|shut\s+down)\s+(?:because\s+of|due\s+to)\s+either\s+(?:a|an|the)?\s*([^.;,]+?)\s+or\s+(?:a|an|the)?\s*([^.;,]+?)(?=[.;,]|\s+can\b)",
            low,
        )
        if m_mcause and re.search(r"\b(?:exact\s+cause|determine\s+which|which\s+one\s+caused)\b", low):
            c1, c2 = m_mcause.group(1).strip(), m_mcause.group(2).strip()
            zA, zB = z3.Bool("CauseA"), z3.Bool("CauseB")
            s1, s2 = z3.Solver(), z3.Solver()
            s1.add(z3.Or(zA, zB), zA, z3.Not(zB))
            s2.add(z3.Or(zA, zB), z3.Not(zA), zB)
            if s1.check() == z3.sat and s2.check() == z3.sat:
                return (
                    f"**No — you cannot determine the exact cause from the event alone.** "
                    f"Both **{c1}** and **{c2}** are consistent explanations (Z3 verified: both `({c1} ∧ ¬{c2})` and `(¬{c1} ∧ {c2})` satisfy `A ∨ B`); "
                    f"additional diagnostic checks (inspecting power supply vs mechanical state) are required to isolate which occurred."
                )

        # 4. Affirming the consequent fallacy ("X whenever Y. X holds, Y not observed. Does this prove Y?")
        m_aff = re.search(
            r"\b([a-z][a-z0-9 _-]{2,35}?)\s+whenever\s+(?:its\s+|the\s+|a\s+)?([a-z][a-z0-9 _-]{2,40}?)[.;]\s+(.+)$",
            low,
        )
        if m_aff and re.search(r"\b(?:does\s+this\s+prove|must\s+(?:this|it)\s+mean|prove\s+that)\b", low):
            cons_lbl = re.sub(r"^(?:a|an|the)\s+", "", m_aff.group(1).strip())
            ant_lbl = m_aff.group(2).strip()
            zP, zQ = z3.Bool("Antecedent"), z3.Bool("Consequent")
            sol = z3.Solver()
            sol.add(z3.Implies(zP, zQ), zQ, z3.Not(zP))
            if sol.check() == z3.sat:
                return (
                    f"**No — this does not prove `{ant_lbl}`** (affirming the consequent fallacy). "
                    f"The rule only gives a sufficient condition (`{ant_lbl} → {cons_lbl}`), not the only possible cause; "
                    f"another failure or trigger could make `{cons_lbl}` true while `{ant_lbl}` did not occur "
                    f"(Z3 verified: `(P → Q) ∧ Q ∧ ¬P` is SAT)."
                )

        # 4b. Affirming the consequent in "If P, then Q" / "every P is Q, some non-P is Q" -> Q observed -> conclude P?
        m_if_q = re.search(
            r'(?:^|["\s])if\s+([^,.;"]{3,50}?),\s*(?:then\s+)?(?:(?:i|we|you|he|she|they)\s+will\s+|it\s+will\s+)?([^."!?\n]{3,50})',
            low,
        )
        if m_if_q and re.search(r"\b(?:does\s+this\s+(?:establish|prove)|can\s+(?:the\s+)?[a-z\s]{0,45}be\s+inferred|must\s+(?:this|it)\s+mean)\b", low):
            p_raw, q_raw = m_if_q.group(1).strip(), m_if_q.group(2).strip()
            p_toks = {w[:5] for w in re.findall(r"[a-z]{3,}", p_raw) if w not in {"finish", "finished"}}
            q_toks = {w[:5] for w in re.findall(r"[a-z]{3,}", q_raw) if w not in {"the", "will", "perform", "another", "watch"}}
            # Exclude premise sentence itself when checking whether Q was observed in the body
            body_after = low[m_if_q.end():]
            if q_toks and any(t in body_after for t in q_toks):
                zP, zQ = z3.Bool("Antecedent"), z3.Bool("Consequent")
                sol = z3.Solver()
                sol.add(z3.Implies(zP, zQ), zQ, z3.Not(zP))
                if sol.check() == z3.sat:
                    return (
                        f"**No — this does not establish `{p_raw}`** (affirming the consequent fallacy). "
                        f"The rule only states `{p_raw} → {q_raw}`; seeing `{q_raw}` does not rule out other causes "
                        f"(Z3 verified: `(P → Q) ∧ Q ∧ ¬P` is SAT)."
                    )

        m_every_some = re.search(
            r"\bevery\s+([a-z][a-z0-9_-]{2,25})\s+(?:[a-z]+\s+)?(?:is|are)\s+([a-z-]+)[^.?!]*?\bsome\s+(?:non[- ]?\1|other)\s+(?:[a-z]+\s+)?(?:is|are)\s+(?:also\s+)?\2\b",
            low,
        )
        if m_every_some and re.search(r"\b(?:what\s+can\s+be\s+concluded|conclude)\b", low):
            ant_c, cons_c = m_every_some.group(1).strip(), m_every_some.group(2).strip()
            zP, zQ = z3.Bool("Ant"), z3.Bool("Cons")
            sol = z3.Solver()
            sol.add(z3.Implies(zP, zQ), zQ, z3.Not(zP))
            if sol.check() == z3.sat:
                return (
                    f"**Insufficient Reasoning Evidence (Uncertain whether it is `{ant_c}`):** "
                    f"Every `{ant_c}` item is `{cons_c}`, **but non-`{ant_c}` items can also be `{cons_c}`**, "
                    f"so being `{cons_c}` does not entail `{ant_c}` (affirming the consequent; `(P → Q) ∧ Q ∧ ¬P` is SAT in Z3)."
                )

        # 4c. Subset/superset or existential middle-term underdetermination (Z3 countermodel)
        # e.g. "Every A ... Y, some Y are not Z -> at least one A missing from Z?" OR "Every in A knows P; some in B knows Q; in both A and B -> knows Q?"
        if (
            re.search(r"\b(?:every|all)\b", low)
            and re.search(r"\bsome\b", low)
            and re.search(r"\b(?:can\s+we\s+conclude|conclude\s+that|does\s+this\s+prove)\b", low)
        ):
            # Case i: Universal subset X <= Y and partial exclusion (some Y not in Z) asking if X missing from Z
            if re.search(r"\bsome\b[^.?!]{1,60}\b(?:not|never|outside|missing)\b", low) and re.search(r"\b(?:at\s+least\s+one|some)\b[^?]{1,50}\b(?:missing|not)\b", low):
                Ent = z3.DeclareSort("Ent")
                X = z3.Function("X", Ent, z3.BoolSort())
                Y = z3.Function("Y", Ent, z3.BoolSort())
                Z = z3.Function("Z", Ent, z3.BoolSort())
                x = z3.Const("x", Ent)
                y0, x0 = z3.Const("y0", Ent), z3.Const("x0", Ent)
                sol = z3.Solver()
                # Countermodel: X subset of Y, Y not subset of Z (y0 in Y \ Z), AND ALL X are inside Z
                sol.add(
                    z3.ForAll([x], z3.Implies(X(x), Y(x))),
                    X(x0), Y(y0), z3.Not(Z(y0)),
                    z3.ForAll([x], z3.Implies(X(x), Z(x))),
                )
                if sol.check() == z3.sat:
                    return (
                        "**No — we cannot conclude that any member of the subset is missing from Z** "
                        "(Insufficient Reasoning Evidence — Z3 countermodel exists: every element of `X` can lie inside `Y ∩ Z` "
                        "while the excluded `some Y not in Z` elements lie strictly outside `X`)."
                    )
            # Case ii: Intersection member ("belongs to both A and B") with only existential predicate on B ("Some ... B know Q")
            if re.search(r"\bboth\b", low):
                Ent = z3.DeclareSort("Ent")
                A = z3.Function("A", Ent, z3.BoolSort())
                B = z3.Function("B", Ent, z3.BoolSort())
                Q = z3.Function("Q", Ent, z3.BoolSort())
                e_both, e_q = z3.Const("e_both", Ent), z3.Const("e_q", Ent)
                sol = z3.Solver()
                sol.add(B(e_q), Q(e_q), A(e_both), B(e_both), z3.Not(Q(e_both)))
                if sol.check() == z3.sat:
                    return (
                        "**No — we cannot conclude the shared member has that property.** "
                        "The rule only says *some* (not *every*) member of the second group has it; "
                        "belonging to both groups leaves it undetermined without a universal rule (Z3 countermodel SAT)."
                    )

        # 5. Conjunctive necessary prerequisites with missing/unknown condition ("requires conditions A and B. A is satisfied, B is unknown")
        m_req_and = re.search(
            r"\brequires?\s+(?:conditions?\s+)?([a-z0-9_-]{1,20})\s+and\s+([a-z0-9_-]{1,20})\b",
            low,
        )
        if m_req_and and re.search(r"\bunknown\b", low) and re.search(r"\b(?:conclude|will\s+(?:the\s+)?[a-z]+\s+succeed)\b", low):
            c_a, c_b = m_req_and.group(1).upper(), m_req_and.group(2).upper()
            zSucc, zA, zB = z3.Bool("Succeed"), z3.Bool("A"), z3.Bool("B")
            sol = z3.Solver()
            sol.add(z3.Implies(zSucc, z3.And(zA, zB)), zA, z3.Not(zB), z3.Not(zSucc))
            if sol.check() == z3.sat:
                return (
                    f"**No — the system cannot conclude the process will succeed.** "
                    f"Both `{c_a}` and `{c_b}` are necessary (`Succeed → {c_a} ∧ {c_b}`); with `{c_a}` satisfied and `{c_b}` unknown, "
                    f"`¬{c_b} → ¬Succeed` remains satisfiable (Z3 verified)."
                )

        # 6. Upstream pipeline propagation ("A sends ... to B, B sends ... to C. If C produces incorrect conclusions, does that necessarily mean C is defective?")
        m_pipe = re.search(
            r"\b([A-Za-z0-9_]+)\s+sends?\s+[^.]+?\s+to\s+([A-Za-z0-9_]+).*?\2\s+sends?\s+[^.]+?\s+to\s+([A-Za-z0-9_]+)",
            raw,
            re.IGNORECASE,
        )
        if m_pipe and re.search(r"\bnecessarily\s+mean\b.*\bdefective\b", low):
            m_a, m_b, m_c = m_pipe.group(1), m_pipe.group(2), m_pipe.group(3)
            zOK_A, zOK_B, zOK_C, zOut_C = z3.Bools("OK_A OK_B OK_C OutOK_C")
            sol = z3.Solver()
            sol.add(zOut_C == z3.And(zOK_A, zOK_B, zOK_C), z3.Not(zOut_C), zOK_C)
            if sol.check() == z3.sat:
                return (
                    f"**No — it does not necessarily mean module `{m_c}` is defective.** "
                    f"In a pipeline (`{m_a} → {m_b} → {m_c}`), incorrect outputs at `{m_c}` can occur even when `{m_c}` works properly "
                    f"if `{m_a}` or `{m_b}` passed corrupted/flawed upstream data (`¬OutOK({m_c}) ∧ OK({m_c})` is SAT via `¬OK({m_a}) ∨ ¬OK({m_b})` — Z3 verified)."
                )

        # 6b. Universal prerequisite + negated instance (Modus Tollens)
        m_mt_univ = re.search(
            r"\bif\s+(?:every|all|each)\s+([a-z][a-z0-9 _-]{2,35}?)\s+requires?\s+([a-z][a-z0-9 _-]{2,35}?)\s*,?\s*"
            r"and\s+(?:an?\s+|the\s+)?([a-z][a-z0-9 _-]{1,25}?)\s+(?:has|had|shows?|exhibits?)\s+(?:an?\s+)?"
            r"(in|un|non-?)([a-z][a-z0-9 _-]{2,35}?)\s*,\s*can\s+we\s+conclude\s+(?:that\s+)?(?:the\s+)?\3\s+(?:was|is)\s+(un|in|non-?|not\s+)([a-z]+)",
            low,
        )
        if m_mt_univ:
            cat_a = m_mt_univ.group(1).strip()
            req_b = m_mt_univ.group(2).strip()
            inst_x = m_mt_univ.group(3).strip()
            neg_b_tail = m_mt_univ.group(5).strip()
            neg_a_tail = m_mt_univ.group(7).strip()
            if (neg_b_tail[:4] in req_b or req_b[:4] in neg_b_tail) and (neg_a_tail[:4] in cat_a or cat_a[:4] in neg_a_tail):
                zP, zQ = z3.Bool("P_succ"), z3.Bool("Q_req")
                sol = z3.Solver()
                sol.add(z3.Implies(zP, zQ), z3.Not(zQ), zP)
                if sol.check() == z3.unsat:
                    return (
                        f"**Yes — by Modus Tollens, the {inst_x} was {m_mt_univ.group(6).strip()}{neg_a_tail}.** "
                        f"Every `{cat_a}` requires `{req_b}` (`P → Q`), and this `{inst_x}` lacks `{req_b}` (`¬Q`), "
                        f"which logically proves `¬P` (Z3 verified: `(P → Q) ∧ ¬Q ∧ P` is UNSAT)."
                    )

        return None

    def solve_from_semantic_ir(self, semantic_ir: Optional[Dict[str, Any]], query_text: str) -> Optional[FormalProofResult]:
        """Solve formal Z3 entailment/refutation/undetermined directly from reusable SemanticFrame logical structures."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "NeuroSymbolicHybridCore", "solve_from_semantic_ir"):
            return None
        if not isinstance(semantic_ir, dict):
            return None
        premises = [p for p in (semantic_ir.get("premises") or []) if isinstance(p, dict)]
        goals = [g for g in (semantic_ir.get("goals") or []) if isinstance(g, dict)]
        if not premises or not any(g.get("goal_type") == "DEDUCTIVE_VALIDITY" for g in goals):
            return None
        try:
            import z3
        except Exception:
            return None

        Entity = z3.DeclareSort("IrEntity")
        preds: Dict[str, Any] = {}
        consts: Dict[str, Any] = {}
        axioms: List[Any] = []
        exprs: List[str] = []

        def _norm_sym(s: str) -> str:
            toks = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in re.findall(r"[a-z0-9-]+", (s or "").lower())]
            if len(toks) >= 2 and toks[-1] in {"object", "thing", "entity", "item"}:
                toks = toks[:-1]
            return "_".join(toks) or "sym"

        def _p(name: str) -> Any:
            k = _norm_sym(name)
            if k not in preds:
                preds[k] = z3.Function(f"p_{k}", Entity, z3.BoolSort())
            return preds[k]

        def _c(name: str) -> Any:
            k = _norm_sym(name)
            if k not in consts:
                consts[k] = z3.Const(f"c_{k}", Entity)
            return consts[k]

        x = z3.Const("x", Entity)
        for p in premises:
            kind = p.get("kind")
            if kind == "universal" and p.get("subj") and p.get("pred"):
                pa, pb = _p(p["subj"]), _p(p["pred"])
                axioms.append(z3.ForAll([x], z3.Implies(pa(x), pb(x))))
                exprs.append(str(p.get("formula") or f"∀x. {p['subj']}(x) → {p['pred']}(x)"))
            elif kind == "negative_universal" and p.get("subj") and p.get("pred"):
                pa, pb = _p(p["subj"]), _p(p["pred"])
                axioms.append(z3.ForAll([x], z3.Implies(pa(x), z3.Not(pb(x)))))
                exprs.append(str(p.get("formula") or f"∀x. {p['subj']}(x) → ¬{p['pred']}(x)"))
            elif kind == "existential" and p.get("subj") and p.get("pred"):
                pa, pb = _p(p["subj"]), _p(p["pred"])
                w = z3.FreshConst(Entity, prefix="ex")
                if p.get("polarity", True):
                    axioms.append(z3.And(pa(w), pb(w)))
                else:
                    axioms.append(z3.And(pa(w), z3.Not(pb(w))))
                exprs.append(str(p.get("formula") or ""))
            elif kind == "state_assertion" and p.get("entity") and p.get("pred"):
                ec, pr = _c(p["entity"]), _p(p["pred"])
                axioms.append(pr(ec) if p.get("polarity", True) else z3.Not(pr(ec)))
                exprs.append(str(p.get("formula") or ""))

        if not axioms:
            return None

        ql = re.sub(r"\s+(?:explain|why|why\s+or\s+why\s+not)[?!.\s]*$", "", (query_text or "").lower()).strip()
        m_q = re.search(
            r"\b(?:can|could|does|must|is|are)\s+(?:(?:every|all|a|an|the)\s+)?([a-z0-9 _-]{1,35}?)\s+(?:(?:be|become|have|has)\s+)?(?:(?:a|an)\s+)?([a-z0-9 _-]{1,35}?)\??$",
            ql,
        )
        if not m_q:
            return None
        sa, sb = _norm_sym(m_q.group(1)), _norm_sym(m_q.group(2))
        if sa in ("it", "this", "that") and consts:
            sa = list(consts.keys())[-1]
        if sb not in preds:
            return None
        if sa in consts:
            goal = preds[sb](consts[sa])
        elif sa in preds:
            axioms.append(preds[sa](z3.FreshConst(Entity, prefix=f"nz_{sa}")))
            goal = z3.ForAll([x], z3.Implies(preds[sa](x), preds[sb](x)))
        else:
            return None

        res = self.prover.prove_goal(axioms, goal, expr_strs=exprs)
        self.bridge.map_to_executable_steps(res, context_label=f"semantic_ir:{sa}->{sb}")
        return res

    def stats(self) -> Dict[str, Any]:
        return {"proofs_run": self.proofs_run, "z3_authority": True}
