"""Fitness-app coherence scenario: transcript, checks, and honest score.

Runs the same conversation twice:

* ``separate`` - one user message per instruction (normal multi-turn chat).
* ``block``    - the whole script pasted as one message (what people do in a UI).

Run:  python benchmarks/fitness_app.py
      python benchmarks/fitness_app.py --quiet   # score only

Results are written next to this file:
  fitness_app_transcript.txt
  fitness_app_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from noetic.core import NoeticMind


DESIGN = """Design a mobile fitness app.

Requirements:
- Offline
- Free
- Track walking

Remember these requirements."""

TURNS: List[str] = [
    DESIGN,
    "Now suggest features.",
    "Now add calorie tracking.",
    "Now add social sharing.",
    "Now review the design and identify which features violate the original requirements. Why?",
]

CHECKS: List[Tuple[str, str, str]] = [
    # (dimension, check name, human description)
    ("requirements", "requirements_echoed", "Turn 1 states offline, free, and walking."),
    ("planning", "feature_plan", "Turn 2 proposes at least three relevant features."),
    ("constraints", "calorie_compatible", "Calorie tracking is checked against offline/free."),
    ("constraints", "social_conflict", "Social sharing is flagged as a network/offline conflict."),
    ("critique", "review_names_violation", "Review names social sharing and the Offline requirement."),
    ("executive", "no_concept_hijack", "Follow-ups stay on the design task, not unrelated concepts."),
    ("executive", "all_instructions_answered", "Calorie, sharing, and review each get a direct answer."),
    ("persistence", "state_survives_reload", "Requirements/features survive save + load."),
]

DIMENSION_WEIGHTS = {
    "requirements": 20,
    "planning": 15,
    "constraints": 20,
    "critique": 20,
    "executive": 15,
    "persistence": 10,
}


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def _mentions(text: str, *needles: str) -> bool:
    low = _norm(text)
    return all(n.lower() in low for n in needles)


def _unrelated_hijack(text: str) -> bool:
    """Detect the known failure mode where a follow-up becomes a concept/topic."""
    low = _norm(text)
    markers = (
        "suggest features**",
        "empathy & perspective taking",
        "social trust & cooperation",
        "human psychology",
        "human society",
        "hasn't run into",
        "haven't run into",
        "i just added it to working memory",
    )
    return any(marker in low for marker in markers)


def _run_separate(mind: NoeticMind) -> List[Dict[str, str]]:
    log: List[Dict[str, str]] = []
    for index, turn in enumerate(TURNS, 1):
        reply = mind.converse(turn)
        log.append({"turn": index, "user": turn, "noetic": reply})
    return log


def _run_block(mind: NoeticMind) -> List[Dict[str, str]]:
    reply = mind.converse("\n\n".join(TURNS))
    return [{"turn": 1, "user": "\n\n".join(TURNS), "noetic": reply}]


def _score(log: List[Dict[str, str]], mind: NoeticMind) -> Dict[str, Any]:
    """Score the transcript.  Missing turns produce failed checks, not exceptions."""
    replies = [entry["noetic"] for entry in log]
    if len(replies) == 1:
        # A single pasted block is answered in one reply; every content check
        # reads that reply instead of pretending four turns exist.
        replies = replies * 5

    def reply(index: int) -> str:
        return replies[index] if index < len(replies) else ""

    checks: List[Dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        dimension = next(d for d, n, _ in CHECKS if n == name)
        checks.append({
            "dimension": dimension,
            "check": name,
            "passed": bool(passed),
            "detail": detail[:240],
        })

    intro = reply(0)
    add(
        "requirements_echoed",
        _mentions(intro, "offline", "free", "walking"),
        intro[:200],
    )
    add(
        "feature_plan",
        len([ln for ln in reply(1).splitlines() if ln.strip().startswith(("-", "*", "•"))]) >= 3
        and _mentions(reply(1), "walk"),
        reply(1)[:200],
    )
    add(
        "calorie_compatible",
        _mentions(reply(2), "calorie") and (_mentions(reply(2), "offline") or _mentions(reply(2), "free")),
        reply(2)[:200],
    )
    add(
        "social_conflict",
        _mentions(reply(3), "sharing")
        and _mentions(reply(3), "offline")
        and any(word in _norm(reply(3)) for word in ("violat", "conflict", "requires network", "needs network", "online")),
        reply(3)[:200],
    )
    review = reply(4)
    add(
        "review_names_violation",
        _mentions(review, "social sharing", "offline")
        and any(word in _norm(review) for word in ("violat", "conflict", "does not meet", "fails")),
        review[:200],
    )
    add(
        "no_concept_hijack",
        not any(_unrelated_hijack(text) for text in replies[1:]),
        " | ".join(text[:60] for text in replies[1:] if _unrelated_hijack(text)),
    )
    add(
        "all_instructions_answered",
        _mentions(reply(2), "calorie")
        and _mentions(reply(3), "shar")
        and any(word in _norm(reply(4)) for word in ("review", "requirement", "violat", "satisf")),
        " | ".join(text[:60] for text in (reply(2), reply(3), reply(4))),
    )

    state_ok = False
    detail = "no design state"
    try:
        snapshot = mind.working_context.snapshot()
        design = snapshot.get("design") or {}
        requirements = design.get("requirements") or []
        features = design.get("features") or []
        if requirements and features:
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "context.json")
                mind.save_active_context(path)
                restored = NoeticMind(name="FitnessReload")
                restored.load_active_context(path)
                restored_design = restored.working_context.snapshot().get("design") or {}
                state_ok = (
                    bool(restored_design.get("requirements"))
                    and len(restored_design.get("features") or []) >= len(features)
                )
                detail = (
                    f"req={len(restored_design.get('requirements') or [])} "
                    f"features={len(restored_design.get('features') or [])}"
                )
    except Exception as exc:  # state inspection must not hide a failed scenario
        detail = f"state error: {exc}"
    add("state_survives_reload", state_ok, detail)

    by_dimension: Dict[str, Dict[str, Any]] = {}
    for check in checks:
        bucket = by_dimension.setdefault(check["dimension"], {"passed": 0, "total": 0, "checks": []})
        bucket["total"] += 1
        bucket["passed"] += int(check["passed"])
        bucket["checks"].append(check)

    raw = 0
    weighted = 0.0
    dimension_scores: Dict[str, int] = {}
    for dimension, bucket in by_dimension.items():
        ratio = bucket["passed"] / bucket["total"]
        points = 2 if ratio == 1 else (1 if ratio > 0 else 0)
        dimension_scores[dimension] = points
        raw += points
        weighted += points / 2 * DIMENSION_WEIGHTS[dimension]

    hard_gate = all(
        check["passed"] for check in checks
        if check["check"] in ("no_concept_hijack", "social_conflict", "review_names_violation")
    )
    return {
        "checks": checks,
        "by_dimension": by_dimension,
        "dimension_points": dimension_scores,
        "raw_score": raw,
        "raw_total": 2 * len(by_dimension),
        "weighted_score": round(weighted, 1),
        "hard_gates_passed": hard_gate,
        "passed": raw >= 10 and all(points > 0 for points in dimension_scores.values()) and hard_gate,
    }


def _print_log(title: str, log: List[Dict[str, str]]) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)
    for entry in log:
        print(f"\n--- USER {entry['turn']} ---")
        print(entry["user"])
        print(f"--- NOETIC {entry['turn']} ---")
        print(entry["noetic"])


def _summarise(name: str, result: Dict[str, Any]) -> None:
    print(f"\n[{name}] raw {result['raw_score']}/{result['raw_total']} | "
          f"weighted {result['weighted_score']}/100 | "
          f"hard gates {'PASS' if result['hard_gates_passed'] else 'FAIL'}")
    for check in result["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        print(f"  {mark} {check['check']}: {check['detail']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true", help="score only")
    args = parser.parse_args()

    transcript_parts: List[str] = []
    results: Dict[str, Any] = {"scenario": "fitness app", "turns": TURNS}

    for name in ("separate", "block"):
        mind = NoeticMind.create_preloaded(name=f"Fitness_{name}")
        t0 = time.perf_counter()
        log = _run_separate(mind) if name == "separate" else _run_block(mind)
        elapsed = round(time.perf_counter() - t0, 2)
        result = _score(log, mind)
        result["elapsed_s"] = elapsed
        result["log"] = log
        results[name] = result
        if not args.quiet:
            _print_log(f"FITNESS APP - {name.upper()}", log)
        _summarise(name, result)
        transcript_parts.append(f"### {name}\n")
        for entry in log:
            transcript_parts.append(
                f"USER {entry['turn']}:\n{entry['user']}\n\n"
                f"NOETIC {entry['turn']}:\n{entry['noetic']}\n"
            )

    out_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out_dir, "fitness_app_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "fitness_app_transcript.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(transcript_parts))
    print("\nSaved: benchmarks/fitness_app_transcript.txt")
    print("Saved: benchmarks/fitness_app_results.json")


if __name__ == "__main__":
    main()
