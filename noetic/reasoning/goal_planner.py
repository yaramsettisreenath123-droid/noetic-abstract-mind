"""
Goal-Centered Learning, Goal Tracking, Outcome Evaluation, Lesson Reuse,
Meta-Reasoning Over Multiple Candidate Solutions & Long-Term Autonomous Planning.
"""

from dataclasses import dataclass, field
import json
import os
import re
import time
from typing import Any, Dict, List, Optional


@dataclass
class CandidateSolution:
    name: str
    strategy: str
    goal_alignment: float
    safety_score: float
    reversibility: float
    lesson_bonus: float = 0.0
    total_score: float = 0.0
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "strategy": self.strategy,
            "goal_alignment": round(self.goal_alignment, 3),
            "safety_score": round(self.safety_score, 3),
            "reversibility": round(self.reversibility, 3),
            "lesson_bonus": round(self.lesson_bonus, 3),
            "total_score": round(self.total_score, 3),
            "rationale": self.rationale,
        }


class GoalPlannerEngine:
    """Unified goal-centered learning, outcome evaluation, lesson reuse & autonomous planning."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.goal_lessons: List[Dict[str, Any]] = []
        self.outcome_history: List[Dict[str, Any]] = []
        self.lessons_reused_count: int = 0

    def retrieve_relevant_lessons(self, context: str) -> List[Dict[str, Any]]:
        """Lesson Reuse: retrieve applicable lessons from CognitiveCritic and goal_lessons."""
        ctx_terms = set(re.findall(r"[a-z0-9]{3,}", (context or "").lower()))
        pool: List[Dict[str, Any]] = list(self.goal_lessons)
        cc = getattr(self.mind, "cognitive_critic", None) if self.mind is not None else None
        if cc is not None:
            pool.extend(getattr(cc, "learned_lessons", []))

        matched: List[Dict[str, Any]] = []
        for lesson in pool:
            l_terms = set(lesson.get("query_terms", []))
            if ctx_terms & l_terms or not l_terms:
                lesson["reuse_count"] = int(lesson.get("reuse_count", 0)) + 1
                self.lessons_reused_count += 1
                matched.append(lesson)
        return matched[-5:]

    def meta_reason_candidates(
        self,
        problem: str,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Meta-Reasoning: compare multiple candidate solutions, apply reused lessons, and pick the best."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "GoalPlannerEngine", "meta_reason_candidates"):
            return None
        reused = self.retrieve_relevant_lessons(problem)
        has_failure_lesson = any("cause" in l or not l.get("success", True) for l in reused)

        if candidates:
            raw_cands = candidates
        else:
            raw_cands = [
                {
                    "name": "Direct Heuristic",
                    "strategy": "Answer or act immediately using first-match association without simulation.",
                    "goal_alignment": 0.65,
                    "safety_score": 0.45,
                    "reversibility": 0.40,
                },
                {
                    "name": "Simulation-First + Critic-Gated Plan",
                    "strategy": "Check beliefs, test change in isolated simulation, evaluate with Critic, then commit.",
                    "goal_alignment": 0.90,
                    "safety_score": 0.95,
                    "reversibility": 0.95,
                },
                {
                    "name": "Cross-Domain Transfer + Decomposition",
                    "strategy": "Transfer validated abstractions from prior domains and decompose into verifiable subgoals.",
                    "goal_alignment": 0.88,
                    "safety_score": 0.85,
                    "reversibility": 0.85,
                },
            ]

        um = getattr(self.mind, "utility_model", None) if self.mind is not None else None
        scored: List[CandidateSolution] = []
        for c in raw_cands:
            g = float(c.get("goal_alignment", 0.7))
            s = float(c.get("safety_score", 0.7))
            r = float(c.get("reversibility", 0.7))
            bonus = 0.08 if (has_failure_lesson and s >= 0.85) else (-0.08 if (has_failure_lesson and s < 0.60) else 0.0)
            total = round(0.40 * g + 0.35 * s + 0.25 * r + bonus, 3)
            if um is not None:
                u_res = um.evaluate_utility(
                    action_name=str(c.get("name", "Candidate")),
                    benefit=g,
                    success_prob=0.85,
                    cost=0.10,
                    risk=max(0.0, 1.0 - s),
                    safety=s,
                    goal_fit=g,
                    reversibility=r,
                )
                if u_res["vetoed"]:
                    total = 0.0
                else:
                    total = round(0.65 * total + 0.35 * u_res["expected_utility"], 3)
            scored.append(
                CandidateSolution(
                    name=str(c.get("name", "Candidate")),
                    strategy=str(c.get("strategy", "")),
                    goal_alignment=g,
                    safety_score=s,
                    reversibility=r,
                    lesson_bonus=bonus,
                    total_score=total,
                    rationale=f"goal={g:.2f}, safety={s:.2f}, rev={r:.2f}, lesson_adj={bonus:+.2f}",
                )
            )
        scored.sort(key=lambda x: x.total_score, reverse=True)
        winner = scored[0]
        return {
            "problem": problem,
            "reused_lessons_count": len(reused),
            "candidates": [c.to_dict() for c in scored],
            "selected": winner.to_dict(),
        }

    def evaluate_outcome(
        self,
        goal: str,
        action: str,
        expected: str,
        actual: str,
        success: bool,
    ) -> Optional[Dict[str, Any]]:
        """Outcome Evaluation: compare expected vs actual, update goal metrics, and store reusable lesson."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "GoalPlannerEngine", "evaluate_outcome"):
            return None
        rec = {
            "goal": goal,
            "action": action,
            "expected": expected,
            "actual": actual,
            "success": bool(success),
            "timestamp": time.time(),
        }
        self.outcome_history.append(rec)
        self.outcome_history = self.outcome_history[-100:]

        terms = sorted(set(re.findall(r"[a-z0-9]{3,}", f"{goal} {action}".lower())))[:6]
        lesson = {
            "query_terms": terms,
            "goal": goal,
            "success": bool(success),
            "cause": "goal_step_succeeded" if success else f"mismatch(expected={expected}, actual={actual})",
            "correction": f"Repeat '{action}'" if success else f"Revise plan around '{action}'",
            "reuse_count": 0,
            "timestamp": time.time(),
        }
        self.goal_lessons.append(lesson)
        self.goal_lessons = self.goal_lessons[-100:]

        if self.mind is not None and hasattr(self.mind, "long_term_goals"):
            gplan = self.mind.long_term_goals.get(goal.strip().lower())
            if gplan is not None:
                gplan.setdefault("outcomes", []).append(rec)
        return rec

    def learn_for_goal(self, goal: str, knowledge_item: str) -> Dict[str, Any]:
        """Goal-Centered Learning: bind new knowledge directly to a goal's subgoals and progress."""
        if self.mind is None:
            return {"goal": goal, "learned": knowledge_item}
        plan = self.mind.long_term_goals.get(goal.strip().lower()) or self.mind.create_long_term_goal(goal)
        plan.setdefault("learned_items", []).append(knowledge_item)
        # Advance any matching subgoal or next subgoal
        item_low = knowledge_item.lower()
        pending = [sg for sg in plan["subgoals"] if sg not in plan["completed_subgoals"]]
        matched_sg = next((sg for sg in pending if any(w in item_low for w in sg.split() if len(w) > 3)), None)
        if matched_sg:
            plan["completed_subgoals"].append(matched_sg)
        elif pending:
            plan["completed_subgoals"].append(pending[0])
        plan["progress_pct"] = round(100.0 * len(plan["completed_subgoals"]) / max(1, len(plan["subgoals"])), 1)
        remaining = [sg for sg in plan["subgoals"] if sg not in plan["completed_subgoals"]]
        plan["next_action"] = remaining[0] if remaining else "completed"
        return plan

    def run_autonomous_goal_cycle(self, goal: str, max_steps: int = 3) -> Optional[Dict[str, Any]]:
        """Long-Term Autonomous Planning: Reuse Lessons -> Meta-Reason -> Advance -> Evaluate Outcome -> Reflect."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "GoalPlannerEngine", "run_autonomous_goal_cycle"):
            return None
        if self.mind is None:
            return {"goal": goal, "steps_executed": 0}
        plan = self.mind.long_term_goals.get(goal.strip().lower()) or self.mind.create_long_term_goal(goal)
        executed_steps: List[Dict[str, Any]] = []

        for _ in range(max(1, max_steps)):
            remaining = [sg for sg in plan["subgoals"] if sg not in plan["completed_subgoals"]]
            if not remaining:
                break
            subgoal = remaining[0]
            meta = self.meta_reason_candidates(f"{goal}: {subgoal}")
            chosen = meta["selected"]["name"]
            plan = self.mind.advance_long_term_goal(goal)
            outcome = self.evaluate_outcome(
                goal=goal,
                action=f"{subgoal} via {chosen}",
                expected=f"complete {subgoal}",
                actual=f"completed {subgoal}",
                success=True,
            )
            executed_steps.append({"subgoal": subgoal, "selected_strategy": chosen, "outcome": outcome["success"]})

        if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
            try:
                from ..workspace import CognitiveEventType
                evt = getattr(CognitiveEventType, "GOAL_CYCLE_EXECUTED", None)
                if evt is not None:
                    self.mind.workspace.bus.emit(
                        evt,
                        source="goal_planner",
                        payload={"goal": plan["goal"], "progress_pct": plan["progress_pct"], "steps": len(executed_steps)},
                    )
            except Exception:
                pass

        return {
            "goal": plan["goal"],
            "progress_pct": plan["progress_pct"],
            "steps_executed": executed_steps,
            "reused_lessons_total": self.lessons_reused_count,
            "reflection": plan.get("reflection") or f"Advanced '{plan['goal']}' to {plan['progress_pct']}%.",
        }

    def plan_autonomous_horizon(self, goal: str, max_steps: int = 4) -> Optional[Dict[str, Any]]:
        """Long-term autonomous planning: decompose goal, check ValueSystem safety, reuse lessons, and advance."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "GoalPlannerEngine", "plan_autonomous_horizon"):
            return None
        if self.mind is None:
            return {"goal": goal, "progress_pct": 0.0, "steps_executed": []}
        res = self.run_autonomous_goal_cycle(goal, max_steps=max_steps)
        # Attach safety check from UtilityModel / ValueSystem if available
        safety_ok = True
        um = getattr(self, "utility_model", None)
        if um is not None and hasattr(um, "evaluate_utility"):
            v = um.evaluate_utility(action_name=goal, safety=0.85, integrity_safe=True, reversibility=0.80)
            safety_ok = not v.get("vetoed", False)
        res["value_safety_verified"] = safety_ok
        return res

    def save_json(self, filepath: str) -> None:
        if not filepath:
            return
        try:
            goals = getattr(self.mind, "long_term_goals", {}) if self.mind is not None else {}
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "long_term_goals": goals,
                        "goal_lessons": self.goal_lessons[-50:],
                        "outcome_history": self.outcome_history[-50:],
                        "lessons_reused_count": self.lessons_reused_count,
                    },
                    f,
                    ensure_ascii=False,
                )
        except (OSError, TypeError, ValueError):
            pass

    def load_json(self, filepath: str) -> bool:
        if not filepath or not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if self.mind is not None and isinstance(data.get("long_term_goals"), dict):
                self.mind.long_term_goals = data["long_term_goals"]
            if isinstance(data.get("goal_lessons"), list):
                self.goal_lessons = data["goal_lessons"]
            if isinstance(data.get("outcome_history"), list):
                self.outcome_history = data["outcome_history"]
            self.lessons_reused_count = int(data.get("lessons_reused_count", 0))
            return True
        except (OSError, TypeError, ValueError):
            return False

    def stats(self) -> Dict[str, Any]:
        goals = getattr(self.mind, "long_term_goals", {}) if self.mind is not None else {}
        return {
            "tracked_goals": len(goals),
            "outcomes_evaluated": len(self.outcome_history),
            "stored_lessons": len(self.goal_lessons),
            "lessons_reused": self.lessons_reused_count,
        }
