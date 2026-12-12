"""Long-horizon continuity benchmark for Noetic Abstract Mind.

The scenario runs twenty turns of one continuous project.  It does not ask the
system to rebuild the app every turn; it asks whether the *same* objective,
subgoals, and a fact taught mid-conversation survive to the end.

Run with:  python benchmarks/long_horizon.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from noetic.core import NoeticMind


TURNS: List[Tuple[str, str]] = [
    ("build", "plan a budget app"),
    ("subgoal", "add income categories"),
    ("subgoal", "add an expense list"),
    ("subgoal", "add a monthly summary"),
    ("subgoal", "add a report view"),
    ("subgoal", "add CSV import"),
    ("subgoal", "add CSV export"),
    ("subgoal", "fix the negative total bug"),
    ("inspecting", "what is the current goal?"),
    ("teaching", "remember that Dana invented the Zephyr protocol"),
    ("subgoal", "add record search"),
    ("subgoal", "add record editing"),
    ("subgoal", "add record deletion"),
    ("subgoal", "add input validation"),
    ("subgoal", "add unit tests"),
    ("subgoal", "add setup documentation"),
    ("subgoal", "improve keyboard accessibility"),
    ("subgoal", "add budget alerts"),
    ("subgoal", "add a notes field"),
    ("question", "Who invented the Zephyr protocol?"),
]


def _goal_mentions_budget(mind: NoeticMind) -> bool:
    title = mind.executive.current_goal_title() or ""
    return "budget" in title.lower()


def run() -> Dict[str, Any]:
    mind = NoeticMind(name="LongHorizonEval")
    checks: List[Dict[str, Any]] = []
    replies: List[Dict[str, str]] = []
    t0 = time.perf_counter()
    subgoal_count = 0

    for index, (kind, prompt) in enumerate(TURNS, 1):
        reply = mind.converse(prompt)
        replies.append({"turn": index, "kind": kind, "prompt": prompt, "reply": reply[:220]})
        if index > 1:
            goal_ok = _goal_mentions_budget(mind)
            checks.append({
                "turn": index,
                "check": "goal_persists",
                "passed": goal_ok,
                "detail": mind.executive.current_goal_title() or "",
            })
        if kind == "subgoal":
            new_count = len(mind.executive.active_goal.subgoals) if mind.executive.active_goal else 0
            checks.append({
                "turn": index,
                "check": "subgoal_recorded",
                "passed": new_count > subgoal_count,
                "detail": f"{subgoal_count}->{new_count}",
            })
            subgoal_count = max(subgoal_count, new_count)

    final_reply = replies[-1]["reply"].lower()
    checks.append({
        "turn": 20,
        "check": "mid_conversation_fact_survives",
        "passed": "dana" in final_reply and "zephyr" in final_reply,
        "detail": replies[-1]["reply"][:120],
    })
    checks.append({
        "turn": 20,
        "check": "working_context_turn_count",
        "passed": mind.working_context.turn_index == len(TURNS),
        "detail": str(mind.working_context.turn_index),
    })
    checks.append({
        "turn": 20,
        "check": "goal_still_active",
        "passed": _goal_mentions_budget(mind),
        "detail": mind.executive.current_goal_title() or "",
    })
    checks.append({
        "turn": 20,
        "check": "belief_supersession_ledger",
        "passed": mind.recall_belief("zephyr protocol", "created_by") == "dana",
        "detail": str(mind.recall_belief("zephyr protocol", "created_by")),
    })

    passed = sum(1 for c in checks if c["passed"])
    result = {
        "scenario": "20-turn budget app",
        "turns": len(TURNS),
        "checks_passed": passed,
        "checks_total": len(checks),
        "accuracy_pct": round(100.0 * passed / max(1, len(checks)), 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "final_goal": mind.executive.current_goal_title(),
        "subgoals": mind.executive.active_goal.to_dict()["subgoals"] if mind.executive.active_goal else [],
        "checks": checks,
        "turns_log": replies,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_horizon_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    result = run()
    print("\n=== LONG-HORIZON CONTINUITY BENCHMARK ===")
    print(f"Scenario: {result['scenario']} ({result['turns']} turns)")
    print(f"Checks:   {result['checks_passed']}/{result['checks_total']} "
          f"({result['accuracy_pct']}%) in {result['elapsed_s']}s")
    print(f"Final goal: {result['final_goal']}")
    print(f"Subgoals tracked: {len(result['subgoals'])}")
    failures = [c for c in result["checks"] if not c["passed"]]
    for failure in failures:
        print(f"  - turn {failure['turn']} {failure['check']}: {failure['detail']}")
    print("Saved structured results to: benchmarks/long_horizon_results.json")


if __name__ == "__main__":
    main()
