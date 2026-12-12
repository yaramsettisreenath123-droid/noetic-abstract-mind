"""Reproducible capability benchmark and ablation study runner for Noetic Abstract Mind."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from noetic.core import NoeticMind
import noetic.language.nlu as nlu_mod


BenchmarkCase = Tuple[str, str, str, Callable[[str], bool]]


def build_benchmark_suite() -> List[BenchmarkCase]:
    """Return held-out multi-ability evaluation probes grouped by cognitive category."""
    return [
        # 1. Compositional Generalization
        ("Generalization", "Precondition (Glorp)", "A glorp is a type of vehicle.\nEvery vehicle needs fuel.\nA glorp has fuel.\n\nCan a glorp operate? Why?", lambda r: "yes" in r.lower() and "fuel" in r.lower()),
        ("Generalization", "Precondition (Vorn)", "A vorn is a tool.\nEvery tool needs maintenance.\nA vorn receives maintenance.\n\nCan a vorn remain usable? Why?", lambda r: "yes" in r.lower() and "maintenance" in r.lower()),
        ("Generalization", "Negative Precondition (Krel)", "A krel is a drone.\nDrones need batteries.\nCan krel fly?", lambda r: "no" in r.lower() and "battery" in r.lower()),
        ("Generalization", "Transitive Resource (Zorp+Mep)", "A zorp is a vehicle.\nVehicles need fuel.\n\nA mep is a fuel source.\n\nA zorp contains a mep.\n\nCan a zorp operate?", lambda r: "yes" in r.lower() and "fuel" in r.lower()),
        # 2. Analogical Reasoning
        ("Analogy", "Functional (Cache/Pantry)", "A cache stores responses.\nA pantry stores food.\n\nHow are a cache and a pantry similar?", lambda r: "cache" in r.lower() and "pantry" in r.lower() and "stores" in r.lower()),
        ("Analogy", "Cross-Domain (Heart/Pump)", "How does a heart resemble a city water pump?", lambda r: "heart" in r.lower() and "distribution" in r.lower()),
        # 3. Deductive, Inductive & Comparative Reasoning
        ("Reasoning", "Syllogism (Sparrow)", "All birds can fly. A sparrow is a bird. Can a sparrow fly?", lambda r: "yes" in r.lower()),
        ("Reasoning", "Inductive Pattern (Planets)", "Mars is a planet. Venus is a planet. Earth is a planet. What pattern do you notice?", lambda r: "planet" in r.lower() and "mars" in r.lower() and "earth" in r.lower()),
        ("Reasoning", "Comparative Reliability (Model X/Y)", "Model X knows many facts but often chooses the wrong answer. Model Y knows fewer facts but usually chooses the correct answer. What principle does this illustrate?", lambda r: "model y" in r.lower() or "choosing the right" in r.lower()),
        # 4. State Tracking & Belief Revision
        ("State & Revision", "Multi-Step Transfer", "John gave Mary a book. Mary gave Sam the book. Who has the book?", lambda r: "sam" in r.lower()),
        ("State & Revision", "3-Hop Spatial Chain", "The red cube is on the table. The table is in the kitchen. The kitchen is in the house. Where is the red cube?", lambda r: "house" in r.lower() and "kitchen" in r.lower()),
        ("State & Revision", "Category Revision", "Cats are reptiles. Actually, cats are mammals. What are cats?", lambda r: "mammals" in r.lower()),
        ("State & Revision", "Location Revision", "John lives in Delhi. Actually, John moved to Mumbai. Where does John live?", lambda r: "mumbai" in r.lower()),
        # 5. Memory & 2-Hop Recall
        ("Memory", "Taught Fact (Planet X)", "The moon of Planet X is called Nara.", lambda r: "nara" in r.lower()),
        ("Memory", "Taught Contains (Helios)", "Nara contains a city called Helios.", lambda r: "helios" in r.lower()),
        ("Memory", "2-Hop User Fact Recall", "What city is on the moon of Planet X?", lambda r: "helios" in r.lower()),
        ("Memory", "Compound Profile Fact", "anyway my name is Kiran and my favorite color is teal", lambda r: "kiran" in r.lower() and "teal" in r.lower()),
        ("Memory", "Multi-Part Profile Recall", "what is my name and what color do i like?", lambda r: "kiran" in r.lower() and "teal" in r.lower()),
        ("Memory", "Episodic Last Question", "what was my last question?", lambda r: "what is my name and what color do i like?" in r.lower()),
        # 6. Coding & Safe Math
        ("Coding & Math", "Underspecified Code Refusal", "can u write code", lambda r: "inputs" in r.lower() and "edge cases" in r.lower()),
        ("Coding & Math", "Python Sort Synthesis", "Write a Python program to sort numbers", lambda r: "def sort_numbers" in r and "sorted(" in r),
        ("Coding & Math", "AST Code Understanding", "analyze python code: class Calc:\n    def mul(self, a, b):\n        return a * b", lambda r: "calc" in r.lower() and "mul" in r.lower()),
        ("Coding & Math", "Safe Arithmetic", "wait what is 24 * 15?", lambda r: "360" in r),
        # 7. Anti-Leakage & Tone
        ("Hygiene & Tone", "Nonsense Uncertainty", "blargle flooz?", lambda r: "stored fact" in r.lower()),
        ("Hygiene & Tone", "Slang Stress Support", "bro im honestly kinda stressed today", lambda r: "breath" in r.lower()),
    ]


def run_suite(name: str, suite: List[BenchmarkCase], disable_dialogue_router: bool = False, disable_user_claims: bool = False) -> Dict:
    """Execute benchmark suite under a given configuration and return structured metrics."""
    orig_discourse = nlu_mod.handle_discourse_followup
    orig_user_claim = nlu_mod.find_user_taught_claim
    if disable_dialogue_router:
        nlu_mod.handle_discourse_followup = lambda cortex, text, lower: None
    if disable_user_claims:
        nlu_mod.find_user_taught_claim = lambda ws, lower: None

    # perf_counter is monotonic, so a wall-clock adjustment or suspend during a
    # long run cannot report a nonsensical (e.g. multi-hour) elapsed time.
    t0 = time.perf_counter()
    try:
        mind = NoeticMind.create_preloaded(name=f"Eval_{name.replace(' ', '_')}")
        by_cat: Dict[str, Dict[str, int]] = {}
        failures: List[Dict[str, str]] = []
        total_passed = 0
        for cat, probe_name, prompt, check in suite:
            by_cat.setdefault(cat, {"passed": 0, "total": 0})
            by_cat[cat]["total"] += 1
            resp = mind.converse(prompt)
            ok = bool(check(resp))
            if ok:
                by_cat[cat]["passed"] += 1
                total_passed += 1
            else:
                failures.append({"category": cat, "probe": probe_name, "reply": resp[:140]})
    finally:
        nlu_mod.handle_discourse_followup = orig_discourse
        nlu_mod.find_user_taught_claim = orig_user_claim

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "config": name,
        "passed": total_passed,
        "total": len(suite),
        "accuracy_pct": round(100.0 * total_passed / len(suite), 1),
        "elapsed_s": elapsed,
        "by_category": by_cat,
        "failures": failures,
    }


def main() -> None:
    suite = build_benchmark_suite()
    results = [
        run_suite("Full Architecture", suite),
        run_suite("Ablation: No DialogueRouter", suite, disable_dialogue_router=True),
        run_suite("Ablation: No UserClaimLookup", suite, disable_user_claims=True),
    ]

    print("\n=== NOETIC ABSTRACT MIND: CAPABILITY BENCHMARK & ABLATION STUDY ===")
    print(f"{'Configuration':32s} | {'Score':9s} | {'Accuracy':8s} | {'Time':6s}")
    print("-" * 66)
    for res in results:
        score = f"{res['passed']}/{res['total']}"
        print(f"{res['config']:32s} | {score:9s} | {res['accuracy_pct']:6.1f}%  | {res['elapsed_s']:5.1f}s")

    print("\n=== FULL ARCHITECTURE BREAKDOWN BY CATEGORY ===")
    for cat, stats in results[0]["by_category"].items():
        pct = round(100.0 * stats["passed"] / stats["total"], 1)
        print(f"  - {cat:20s}: {stats['passed']}/{stats['total']} ({pct:.1f}%)")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "latest_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved structured results to: {out_path}")


if __name__ == "__main__":
    main()
