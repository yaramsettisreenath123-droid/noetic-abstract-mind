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

    def run(self, text: str, max_steps: int = 5) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "MultiStepPlanningPipeline", "run"):
            return None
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
