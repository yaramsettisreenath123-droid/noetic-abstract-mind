"""Held-out generalization benchmark with 100 never-seen paraphrases.

The probes avoid the exact wording used during development.  They exercise the
*mechanisms* (deduction, belief revision, arithmetic, intent routing) with
newly generated names so a pass cannot come from memorizing a test string.

Run with:  python benchmarks/generalization.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from noetic.core import NoeticMind


Probe = Tuple[str, str, str, Callable[[str], bool]]


def _name(rng: random.Random, syllables: int = 2) -> str:
    vowels = "aeiou"
    consonants = "bcdfghjklmnpqrstvwxz"
    return "".join(
        rng.choice(consonants).upper() + rng.choice(vowels)
        for _ in range(syllables)
    )


def _unique_name(rng: random.Random, used: set, syllables: int = 2) -> str:
    for _ in range(1000):
        candidate = _name(rng, syllables)
        if candidate.lower() not in used:
            used.add(candidate.lower())
            return candidate
    raise RuntimeError("could not generate a unique name")


def build_probes(seed: int = 20261210) -> List[Probe]:
    rng = random.Random(seed)
    used: set = set()
    probes: List[Probe] = []

    # 25 prepositional/deductive generalizations with unseen names.
    needs = [
        ("vehicle", "fuel"), ("tool", "maintenance"), ("machine", "power"),
        ("device", "electricity"), ("instrument", "calibration"),
    ]
    for i in range(25):
        cls, need = needs[i % len(needs)]
        entity = _unique_name(rng, used)
        probes.append((
            "Deduction",
            f"novel_precondition_{i+1}",
            f"A {entity} is a type of {cls}. Every {cls} needs {need}. "
            f"A {entity} has {need}. Can a {entity} work?",
            lambda reply, need=need: "yes" in reply.lower() and need in reply.lower(),
        ))

    # 25 category revisions with unseen subject/category combinations.
    pairs = [("reptile", "mammal"), ("mineral", "plant"), ("fungus", "bacterium"),
             ("gas", "liquid"), ("solid", "plasma")]
    for i in range(25):
        subject = _unique_name(rng, used)
        old, new = pairs[i % len(pairs)]
        probes.append((
            "Belief revision",
            f"novel_category_revision_{i+1}",
            f"{subject}s are {old}s. Actually, {subject}s are {new}s. What are {subject}s?",
            lambda reply, old=old, new=new: new in reply.lower() and old not in reply.lower(),
        ))

    # 25 creation corrections with unseen creators/artifacts.
    verb_forms = ["created", "invented", "developed", "designed", "built"]
    for i in range(25):
        first = _unique_name(rng, used)
        second = _unique_name(rng, used)
        artifact = _unique_name(rng, used)
        verb = verb_forms[i % len(verb_forms)]
        probes.append((
            "Belief revision",
            f"novel_creation_revision_{i+1}",
            f"{first} {verb} the {artifact} protocol. Actually, {second} {verb} "
            f"the {artifact} protocol. Who {verb} the {artifact} protocol?",
            lambda reply, first=first, second=second: (
                second.lower() in reply.lower() and first.lower() not in reply.lower()
            ),
        ))

    # 10 location revisions with unseen people/places.
    for i in range(10):
        person = _unique_name(rng, used)
        city_a = _unique_name(rng, used, 3)
        city_b = _unique_name(rng, used, 3)
        probes.append((
            "Belief revision",
            f"novel_location_revision_{i+1}",
            f"{person} lives in {city_a}. Actually, {person} moved to {city_b}. "
            f"Where does {person} live?",
            lambda reply, a=city_a, b=city_b: (
                b.lower() in reply.lower() and a.lower() not in reply.lower()
            ),
        ))

    # 5 arithmetic paraphrases (calculator routing, not memorized answers).
    for i in range(5):
        a, b = rng.randint(3, 19), rng.randint(3, 19)
        c = rng.randint(1, 20)
        probes.append((
            "Arithmetic",
            f"arithmetic_{i+1}",
            f"what is {a} times {b} plus {c}?",
            lambda reply, total=a * b + c: str(total) in reply,
        ))

    # 5 code-intent routing probes: knowledge questions must not become code.
    code_markers = ("requested program's behavior", "def ", "class ", "inputs and edge cases")
    for i in range(5):
        artifact = _unique_name(rng, used)
        probes.append((
            "Routing",
            f"knowledge_not_code_{i+1}",
            f"Who created the {artifact} engine?",
            lambda reply, markers=code_markers: (
                bool(reply.strip()) and not any(m.lower() in reply.lower() for m in markers)
            ),
        ))

    # 5 syllogisms with unseen class/member/action triples.
    for i in range(5):
        cls = _unique_name(rng, used)
        member = _unique_name(rng, used)
        action = _unique_name(rng, used)
        probes.append((
            "Deduction",
            f"novel_syllogism_{i+1}",
            f"All {cls}s can {action}. A {member} is a {cls}. Can a {member} {action}?",
            lambda reply, action=action: "yes" in reply.lower() and action.lower() in reply.lower(),
        ))

    return probes


def run(probes: List[Probe]) -> Dict[str, Any]:
    mind = NoeticMind(name="GeneralizationEval")
    t0 = time.perf_counter()
    by_category: Dict[str, Dict[str, int]] = {}
    failures: List[Dict[str, str]] = []
    passed = 0
    for category, probe_name, prompt, check in probes:
        by_category.setdefault(category, {"passed": 0, "total": 0})
        by_category[category]["total"] += 1
        reply = mind.converse(prompt)
        ok = False
        try:
            ok = bool(check(reply))
        except Exception:
            ok = False
        if ok:
            passed += 1
            by_category[category]["passed"] += 1
        else:
            failures.append({
                "category": category,
                "probe": probe_name,
                "prompt": prompt,
                "reply": reply[:220],
            })

    result = {
        "suite": "held-out generalization (100 probes)",
        "passed": passed,
        "total": len(probes),
        "accuracy_pct": round(100.0 * passed / max(1, len(probes)), 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_category": by_category,
        "failures": failures,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generalization_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    result = run(build_probes())
    print("\n=== HELD-OUT GENERALIZATION BENCHMARK (100 PROBES) ===")
    print(f"Score: {result['passed']}/{result['total']} ({result['accuracy_pct']}%) "
          f"in {result['elapsed_s']}s")
    for category, stats in result["by_category"].items():
        pct = round(100.0 * stats["passed"] / max(1, stats["total"]), 1)
        print(f"  - {category:20s}: {stats['passed']}/{stats['total']} ({pct}%)")
    for failure in result["failures"][:10]:
        print(f"  FAIL {failure['probe']}: {failure['reply'][:120]}")
    print("Saved structured results to: benchmarks/generalization_results.json")


if __name__ == "__main__":
    main()
