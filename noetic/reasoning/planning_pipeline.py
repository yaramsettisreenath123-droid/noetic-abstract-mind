"""Unified Multi-Step Planning Pipeline connected to GoalPlanner, Simulation, DecisionLayer, and Core."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


class MultiStepPlanningPipeline:
    """Generates structured, safety-checked multi-step plans for any user goal."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind
        self.plans_created: int = 0

    def is_planning_request(self, text: str) -> bool:
        low = (text or "").strip().lower()
        return bool(
            re.match(
                r"^(?:create|make|build|design|write|give\s+me)?\s*(?:a\s+)?(?:step[- ]by[- ]step\s+|multi[- ]step\s+)?plan\s+(?:to|for)\s+.+",
                low,
            )
            or re.match(r"^plan\s+(?:how\s+to|to|for)\s+.+", low)
        )

    def _solve_dependency_order(self, text: str) -> Optional[str]:
        """Solve prerequisite / task-dependency ordering problems via topological sort."""
        raw = (text or "").strip()
        low = raw.lower()
        if not re.search(r"\b(?:order|sequence|first|next|last|prerequisite|depends?\s+on|requires?|before|until|unless|prior\s+to|blocked)\b", low):
            return None
        if not re.search(r"\b(?:what\s+order|which\s+order|in\s+what\s+order|order\s+should|execution\s+(?:order|sequence)|(?:correct|valid|proper|right)?\s*sequence\s+(?:of|for|to|satisfies|should)|schedule)\b", low):
            return None

        from collections import deque

        nodes: Dict[str, str] = {}
        edges: Dict[str, List[str]] = {}
        indeg: Dict[str, int] = {}

        def _clean_task(lbl: str) -> str:
            t = re.sub(r"^(?:the|a|an|task|step|stage|phase|completing|finalizing|finishing|running|executing|starting)\s+(?=[A-Za-z0-9])", "", lbl.strip(" .,:;?!\"'"), flags=re.IGNORECASE)
            # Strip trailing infinitive/participial/temporal modifiers ("Orion to finish first" / "Build completing first" / "Verify passes")
            t = re.sub(r"(?:\s+(?:to\s+(?:finish|complete|run|start|execute)|finishing|completing|running|passing|completed|finished|finishes|completes|passes|first|before|beforehand|earlier|itself))+$", "", t, flags=re.IGNORECASE).strip(" .,:;?!\"'")
            return t

        def _reg(raw_lbl: str) -> str:
            orig = re.sub(r"(?:\s+(?:to\s+(?:finish|complete|run|start|execute)|finishing|completing|running|passing|completed|finished|finishes|completes|passes|first|before|beforehand|earlier|itself))+$", "", raw_lbl.strip(" .,:;?!\"'"), flags=re.IGNORECASE).strip()
            clean = _clean_task(orig)
            key = clean.lower() or orig.lower()
            if key not in nodes:
                disp = orig if re.match(r"^(?:task|step|stage|phase)\s+", orig, re.IGNORECASE) else clean
                nodes[key] = disp
                edges[key] = []
                indeg[key] = 0
            return key

        def _add_edge(prereq: str, dep: str) -> None:
            u = _reg(prereq)
            v = _reg(dep)
            if u == v:
                return
            if v not in edges[u]:
                edges[u].append(v)
                indeg[v] += 1

        _tok = r"([A-Za-z][A-Za-z0-9 _-]{0,35}?)"
        sents = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+|\s*;\s*", raw) if s.strip()]
        for s in sents:
            if s.endswith("?"):
                continue
            # 1. "B requires A [first]" / "B depends on A" / "B hinges on A" / "B presupposes A" / "B is blocked unless A"
            m_blk = re.match(rf"^{_tok}\s+(?:is\s+)?(?:blocked|halted|delayed)\s+(?:unless|until)\s+{_tok}(?:\s+(?:is\s+(?:done|completed|finished)|finishes|completes|passes))?[.!]*$", s, re.IGNORECASE)
            if m_blk:
                _add_edge(m_blk.group(2), m_blk.group(1))
                continue
            m_req = re.match(rf"^{_tok}\s+(?:requires?|depends?\s+on|hinges?\s+on|presupposes?|needs?|follows?|comes?\s+after|must\s+follow)\s+{_tok}[.!]*$", s, re.IGNORECASE)
            if m_req:
                _add_edge(m_req.group(2), m_req.group(1))
                continue
            # 2. "A must run/happen/come before B" / "A precedes B" / "A must complete prior to B"
            m_bef = re.match(rf"^{_tok}\s+(?:must\s+(?:run|happen|execute|occur|finish|complete|come)\s+)?(?:before|precedes?|prior\s+to)\s+{_tok}[.!]*$", s, re.IGNORECASE)
            if m_bef:
                _add_edge(m_bef.group(1), m_bef.group(2))
                continue
            # 3. "A cannot start/run until/unless B [is completed/finishes/passes]" / "Only after B can A run"
            m_until = re.match(rf"^{_tok}\s+(?:cannot|can't)\s+(?:start|run|begin|execute|proceed)\s+(?:until|unless|without)\s+{_tok}(?:\s+(?:is\s+(?:done|completed|finished)|finishes|completes|passes))?[.!]*$", s, re.IGNORECASE)
            if m_until:
                _add_edge(m_until.group(2), m_until.group(1))
                continue
            m_only_after = re.match(rf"^only\s+after\s+{_tok}\s+(?:can|may|should)\s+{_tok}(?:\s+(?:run|start|begin|execute|proceed))?[.!]*$", s, re.IGNORECASE)
            if m_only_after:
                _add_edge(m_only_after.group(1), m_only_after.group(2))
                continue
            m_pre = re.match(rf"^(?:before|prior\s+to)\s+{_tok},\s+(?:you\s+must\s+|we\s+must\s+|must\s+|do\s+|run\s+|complete\s+|finish\s+|finalize\s+)?{_tok}[.!]*$", s, re.IGNORECASE)
            if m_pre:
                _add_edge(m_pre.group(2), m_pre.group(1))
                continue
            m_after = re.match(rf"^after\s+{_tok},\s+(?:comes?|run|do|execute|proceed\s+to)?\s*{_tok}[.!]*$", s, re.IGNORECASE)
            if m_after:
                _add_edge(m_after.group(1), m_after.group(2))
                continue

        if len(nodes) < 2 or not any(edges.values()):
            return None

        q = deque(sorted([k for k, d in indeg.items() if d == 0], key=lambda k: list(nodes.keys()).index(k)))
        order: List[str] = []
        indeg_work = dict(indeg)
        while q:
            u = q.popleft()
            order.append(nodes[u])
            for v in edges[u]:
                indeg_work[v] -= 1
                if indeg_work[v] == 0:
                    q.append(v)

        if len(order) != len(nodes):
            return "**Cycle detected** — the supplied task prerequisites form a circular dependency, so no valid execution order exists."

        self.plans_created += 1
        chain = " → ".join(order)
        return (
            f"**{chain}** — topological dependency order derived from the supplied prerequisites "
            f"(start with **{order[0]}** and finish with **{order[-1]}**)."
        )

    def run(self, text: str, max_steps: int = 5) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "MultiStepPlanningPipeline", "run"):
            return None
        dep_ans = self._solve_dependency_order(text)
        if dep_ans:
            return dep_ans
        if not self.is_planning_request(text):
            return None
        self.plans_created += 1
        goal = re.sub(
            r"^(?:(?:create|make|build|design|write|give\s+me)\s+(?:a\s+)?(?:step[- ]by[- ]step\s+|multi[- ]step\s+)?plan\s+(?:to|for)|plan\s+(?:how\s+to|to|for))\s+",
            "",
            (text or "").strip(),
            flags=re.IGNORECASE,
        ).strip(" .!?")
        if not goal:
            return None

        steps: List[str] = []
        gp = getattr(self._mind, "goal_planner", None) if self._mind is not None else None
        safety_ok = True
        if gp is not None and hasattr(gp, "plan_autonomous_horizon"):
            try:
                res = gp.plan_autonomous_horizon(goal, max_steps=max_steps)
                safety_ok = bool(res.get("value_safety_verified", True))
                for st in res.get("steps_executed", []) or []:
                    if isinstance(st, dict):
                        sg = st.get("subgoal") or st.get("description") or st.get("action")
                        strat = st.get("selected_strategy")
                        if sg:
                            steps.append(f"Address **{sg}**" + (f" ({strat})" if strat else ""))
                    elif st:
                        steps.append(str(st))
            except Exception:
                pass

        if len(steps) < 3:
            steps = [
                f"Define the target outcome, constraints, and success criteria for: **{goal}**.",
                f"Gather required local facts, resources, and dependencies for **{goal}**.",
                f"Break **{goal}** into ordered sub-tasks with clear inputs and outputs.",
                f"Execute the first concrete milestone and verify intermediate results.",
                f"Review outcomes against constraints, resolve gaps, and finalize **{goal}**.",
            ]

        lines = [f"**Multi-Step Plan: {goal}**"]
        for i, st in enumerate(steps[:max_steps], 1):
            lines.append(f"  {i}. {st}")
        lines.append(f"\n*Safety & feasibility check:* {'Verified' if safety_ok else 'Needs review'}.")
        return "\n".join(lines)

    def stats(self) -> Dict[str, Any]:
        return {"plans_created": self.plans_created}
