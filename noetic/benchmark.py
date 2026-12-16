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
    _MW_ADJS = ["blue", "crimson", "cobalt", "golden", "hollow", "spotted"]
    _MW_NOUNS = ["falcon", "beetle", "crystal", "orchid", "goblet", "prism"]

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

        # 6. Superlative ordering (least/most, tallest/shortest, farthest)
        s1, s2, s3 = r.sample(self._NAMES, 3)
        sup_kind = r.choice(["more_least", "taller_shortest", "farther_nearest"])
        if sup_kind == "more_least":
            cases.append({
                "category": "superlative_ordering",
                "prompt": f"{s1} scored more than {s2}. {s2} scored more than {s3}. Who scored the least?",
                "expect_any": [s3.lower()],
            })
        elif sup_kind == "taller_shortest":
            cases.append({
                "category": "superlative_ordering",
                "prompt": f"{s1} is taller than {s2}. {s2} is taller than {s3}. Who is the shortest?",
                "expect_any": [s3.lower()],
            })
        else:
            cases.append({
                "category": "superlative_ordering",
                "prompt": f"{s1} is farther than {s2}. {s2} is farther than {s3}. Who is the farthest?",
                "expect_any": [s1.lower()],
            })

        # 7. Multi-word names/classes kept whole
        adj1, adj2 = r.sample(self._MW_ADJS, 2)
        noun1, noun2 = r.sample(self._MW_NOUNS, 2)
        mw1 = f"{adj1} {noun1}"
        mw2 = f"{adj2} {noun2}"
        mw_prop = r.choice(self._PROPS)
        cases.append({
            "category": "multi_word_names",
            "prompt": f"All {mw1}s are {mw2}s. All {mw2}s are {mw_prop}. Are {mw1}s {mw_prop}?",
            "expect_any": ["yes", "proved"],
        })

        # 8. Prove / Check entailment with "The <noun> is <class>"
        p_inst = r.choice(self._OBJS)
        pc1, pc2 = r.sample(self._CATS, 2)
        prefix = r.choice(["Prove:", "Check entailment:"])
        cases.append({
            "category": "prove_check",
            "prompt": f"{prefix} The {p_inst} is a {pc1}. All {pc1}s are {pc2}s. Therefore, the {p_inst} is a {pc2}.",
            "expect_any": ["proved", "yes", "entailed"],
        })

        # 9. State isolation check (unknown entity after all prior cases must say I don't know)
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
        per_category: Dict[str, Dict[str, Any]] = {}
        for c in cases:
            cat = c["category"]
            per_category.setdefault(cat, {"passed": 0, "total": 0})
            per_category[cat]["total"] += 1
            out = str(mind.converse(c["prompt"]) or "")
            low = out.lower()
            ok = any(tok in low for tok in c["expect_any"])
            if ok:
                passed += 1
                per_category[cat]["passed"] += 1
            else:
                failures.append({"category": cat, "prompt": c["prompt"], "output": out[:200]})
        for cat, stats in per_category.items():
            t = stats["total"]
            stats["accuracy_pct"] = round(100.0 * stats["passed"] / t, 1) if t else 0.0
        total = len(cases)
        return {
            "total": total,
            "passed": passed,
            "accuracy_pct": round(100.0 * passed / total, 1) if total else 0.0,
            "per_category": per_category,
            "failures": failures,
        }

    def run_long_horizon_evaluation(self, mind: Any, seed: int = 42) -> Dict[str, Any]:
        """Run 200-question Long-Horizon Evaluation (50 State Updates, 50 Belief Updates, 50 Future Sim, 50 Mixed)."""
        r = random.Random(seed)
        agents = ["Aarav", "Bhavna", "The robot", "The system", "The truck", "The squirrel"]
        items = ["apples", "books", "points", "coins", "tokens", "packets", "boxes", "nuts"]
        locs = ["Room A", "Room B", "Room C", "Drawer", "Locker", "Shelf", "Pouch", "Garage"]

        cases: List[Dict[str, Any]] = []
        # 50 State Updates
        for _ in range(50):
            ag = r.choice(agents)
            it = r.choice(items)
            v0 = r.randint(15, 60)
            v1 = r.randint(2, 12)
            v2 = r.randint(3, 15)
            ans = v0 - v1 + v2
            cases.append({
                "category": "state_updates",
                "prompt": f"{ag} has {v0} {it}. Gives {v1}. Buys {v2}. How many {it}?",
                "expect_any": [str(ans)],
            })
        # 50 Belief Updates
        for _ in range(50):
            ag = r.choice(["Aarav", "Bhavna", "The robot", "The drone"])
            obj = r.choice(["wallet", "charger", "badge", "parcel", "key"])
            l1, l2 = r.sample(locs, 2)
            cases.append({
                "category": "belief_updates",
                "prompt": f"{ag} believes the {obj} is in {l1}. Checks {l1} and it is not there. Finds it in {l2}. What should happen to the belief?",
                "expect_any": [l2.lower(), "revise", "update"],
            })
        # 50 Planning / Future Simulation
        for _ in range(50):
            ag = r.choice(agents)
            v0 = r.randint(30, 90)
            v1 = r.randint(5, 25)
            ans = v0 - v1
            cases.append({
                "category": "future_simulation",
                "prompt": f"{ag} has {v0} dollars. Plan spend {v1}. How many dollars?",
                "expect_any": [str(ans)],
            })
        # 50 Mixed Multi-Step Reasoning (Transfer + Acquire + Goal)
        for i in range(50):
            if i % 2 == 0:
                a1, a2 = r.sample(self._NAMES, 2)
                it = r.choice(items)
                v0 = r.randint(10, 30)
                v1 = r.randint(2, 8)
                v2 = r.randint(2, 9)
                ans = v0 - v1 + v2
                cases.append({
                    "category": "mixed_multi_step",
                    "prompt": f"{a1} has {v0} {it}. Gives {v1} {it} to {a2}. Buys {v2} more {it}. How many {it} does {a1} have?",
                    "expect_any": [str(ans)],
                })
            else:
                q_goal, exp = r.choice([
                    ("Why do animals seek shelter?", "protection"),
                    ("Why do students study?", "preparation"),
                    ("Why do people save money?", "resource management"),
                    ("Why do maps help travelers?", "navigation"),
                ])
                cases.append({"category": "mixed_multi_step", "prompt": q_goal, "expect_any": [exp]})

        passed = 0
        per_cat: Dict[str, Dict[str, Any]] = {}
        failures: List[Dict[str, Any]] = []
        for c in cases:
            cat = c["category"]
            per_cat.setdefault(cat, {"passed": 0, "total": 0})
            per_cat[cat]["total"] += 1
            out = str(mind.converse(c["prompt"]) or "")
            low = out.lower()
            if any(tok in low for tok in c["expect_any"]):
                passed += 1
                per_cat[cat]["passed"] += 1
            else:
                failures.append({"category": cat, "prompt": c["prompt"], "output": out[:180]})
        for cat, st in per_cat.items():
            st["accuracy_pct"] = round(100.0 * st["passed"] / st["total"], 1)
        return {
            "total": len(cases),
            "passed": passed,
            "accuracy_pct": round(100.0 * passed / len(cases), 1),
            "per_category": per_cat,
            "failures": failures[:10],
        }
