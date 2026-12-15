"""Procedural (non-hardcoded) Benchmark Automation Suite for NoeticMind Core.

Generates randomized unseen scenarios from synthetic entity/category/location
pools and evaluates NoeticMind.converse() end-to-end with Core as sole authority.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List


class ProceduralBenchmarkSuite:
    """Seeded generator for unseen logic, negative-universal, ToM, direction, math, and isolation tests."""

    _NAMES = ["Aarav", "Bhavna", "Chirag", "Deepa", "Eshan", "Farah", "Gaurav", "Hina", "Ishaan", "Jaya"]
    _CATS = ["zorp", "flarn", "kelt", "brim", "vorn", "trel", "marn", "drel"]
    _PROPS = ["luminous", "elastic", "magnetic", "hollow", "buoyant"]
    _OBJS = ["token", "compass", "scroll", "locket", "lantern", "keychain"]
    _LOCS = ["drawer", "cabinet", "pouch", "locker", "basket", "tray"]

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def generate_cases(self) -> List[Dict[str, Any]]:
        r = self.rng
        cases: List[Dict[str, Any]] = []

        # 1. Universal rule inference
        c1, c2, c3 = r.sample(self._CATS, 3)
        n1 = r.choice(self._NAMES)
        cases.append({
            "category": "universal_rule",
            "prompt": f"All {c1}s are {c2}s. All {c2}s are {c3}s. {n1} is a {c1}. Is {n1} a {c3}?",
            "expect_any": ["yes", "proved"],
        })

        # 2. Negative universal reasoning
        c4, c5 = r.sample(self._CATS, 2)
        prop = r.choice(self._PROPS)
        cases.append({
            "category": "negative_universal",
            "prompt": f"No {c4}s are {prop}. {c5.title()}s are {c4}s. Are {c5}s {prop}?",
            "expect_any": ["refuted", "no"],
        })

        # 3. Direction reasoning (north/south)
        p1, p2, p3 = r.sample(self._NAMES, 3)
        cases.append({
            "category": "direction_reasoning",
            "prompt": f"{p1} is south of {p2}. {p2} is south of {p3}. Who is farthest north?",
            "expect_any": [p3.lower()],
        })

        # 4. False-belief generalization
        ag1, ag2 = r.sample(self._NAMES, 2)
        obj = r.choice(self._OBJS)
        l1, l2 = r.sample(self._LOCS, 2)
        cases.append({
            "category": "false_belief",
            "prompt": f"{ag1} puts the {obj} in the {l1} and leaves. {ag2} moves the {obj} to the {l2}. Where will {ag1} look for the {obj}?",
            "expect_any": [l1],
        })

        # 5. Procedural math (sequence)
        start = r.randint(2, 6)
        step = r.randint(3, 9)
        seq = [start + i * step for i in range(4)]
        ans_seq = start + 4 * step
        cases.append({
            "category": "math_sequence",
            "prompt": f"What is the next number: {', '.join(str(x) for x in seq)}, ?",
            "expect_any": [str(ans_seq)],
        })

        # 6. State isolation check (unknown entity after all prior cases must say I don't know)
        cases.append({
            "category": "state_isolation",
            "prompt": f"Where does UnknownEntity{r.randint(1000, 9999)} live?",
            "expect_any": ["i don't know", "not enough"],
        })

        return cases

    def run(self, mind: Any) -> Dict[str, Any]:
        cases = self.generate_cases()
        passed = 0
        failures: List[Dict[str, Any]] = []
        for c in cases:
            out = str(mind.converse(c["prompt"]) or "")
            low = out.lower()
            ok = any(tok in low for tok in c["expect_any"])
            if ok:
                passed += 1
            else:
                failures.append({"category": c["category"], "prompt": c["prompt"], "output": out[:200]})
        total = len(cases)
        return {
            "total": total,
            "passed": passed,
            "accuracy_pct": round(100.0 * passed / total, 1) if total else 0.0,
            "failures": failures,
        }
