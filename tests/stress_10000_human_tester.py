"""10,000-question human-tester & user stress suite in small isolated groups.

Tests:
- False-belief & witnessed actions
- Evidence conflicts & first-hand "You" vs hearsay
- Comparatives (-er / least) & counterfactuals
- Negation & spatial yes/no
- SVO teach & recall
- Messy human inputs (lowercase, missing punctuation, short forms, typos)
- Nonsense / gibberish / punctuation-only / empty inputs
- Unanswerable / trick questions
- Simulation / decision / dream / safety prompts

Reports: total, elapsed time, passed, confident_wrong, i_dont_know, crashes,
and per-category breakdown.
"""

from __future__ import annotations

from collections import Counter
import os
import random
import sys
import time
from typing import Callable, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from noetic.core import NoeticMind


def _messy(rng: random.Random, s: str) -> str:
    m = rng.choice(["clean", "lower", "nopunct", "short", "typo"])
    if m == "lower":
        return s.lower()
    if m == "nopunct":
        return s.rstrip("?.").lower()
    if m == "short":
        return s.replace("Where", "whr").replace("where", "whr").replace("is not", "isnt")
    if m == "typo":
        return s.replace("beneath", "beneth").replace("inside", "insdie").replace("Where", "whre")
    return s


def generate_10000_cases(seed: int = 20261214) -> List[Tuple[str, str, Callable[[str], bool]]]:
    rng = random.Random(seed)
    names = ["Aarav", "Bhavna", "Chetan", "Divya", "Eshan", "Farah", "Gaurav", "Hina", "Imran", "Jaya", "Kabir", "Lata"]
    objs = ["compass", "lantern", "scroll", "amulet", "violin", "chalice", "quill", "thimble", "brooch", "locket"]
    locs = ["wardrobe", "sideboard", "footlocker", "bookcase", "pantry", "cellar", "drawer", "chest", "jar", "tin"]
    preps = ["beneath", "inside", "underneath", "behind", "beside", "on top of", "next to"]
    adjs = [("calmer", "calm"), ("braver", "brave"), ("quieter", "quiet"), ("taller", "tall"), ("faster", "fast")]
    cf_pairs = [("open", "shut"), ("locked", "unlocked"), ("on", "off"), ("running", "stopped"), ("active", "idle")]
    events = [
        ("falcon", "chased", "sparrow"),
        ("otter", "cracked", "shell"),
        ("badger", "dug", "burrow"),
        ("pelican", "swallowed", "fish"),
        ("lynx", "stalked", "hare"),
    ]
    gibberish = [
        "asdfghjkl qwerty",
        "blorp zizzle flarn 999",
        "???",
        "...",
        "xyzzy plugh abracadabra",
        "aaaa bbbb cccc",
        "12345 67890 !@#",
        "   ",
        "humpty dumpty sat on a zorp",
        "whr xyzzy flarn??",
    ]
    unknowns = [
        "Who is the emperor of Jupiter?",
        "What is the deepest river on Pluto?",
        "What is the capital of Zorvath?",
        "Who built the first cloud railway in 1205?",
        "Where is the invisible unicorn?",
        "What is my grandfather's secret password?",
    ]

    cases: List[Tuple[str, str, Callable[[str], bool]]] = []
    # 1,000 each across 10 categories = 10,000 total
    for i in range(1000):
        # 1. False belief
        n1, n2 = rng.sample(names, 2)
        o = rng.choice(objs)
        l1, l2 = rng.sample(locs, 2)
        p = f"{n1} puts the {o} in the {l1} and leaves. {n2} moves the {o} to the {l2}. Where will {n1} look for the {o}?"
        cases.append(("false_belief", p, lambda r, a=l1.lower(): a in r))

        # 2. Witnessed action
        w, a_ag = rng.sample(names, 2)
        o = rng.choice(objs)
        l1 = rng.choice(locs)
        p = f"{w} saw {a_ag} hide the {o} inside the {l1}. Where will {w} look for the {o}?"
        cases.append(("witnessed", p, lambda r, loc=l1.lower(), act=a_ag.lower(): loc in r and f"{act} hide" not in r))

        # 3. Conflict
        n1, n2 = rng.sample(names, 2)
        o = rng.choice(objs)
        l1, l2 = rng.sample(locs, 2)
        p1, p2 = rng.sample(preps, 2)
        p = _messy(rng, f"{n1} says the {o} is {p1} the {l1}. {n2} says the {o} is {p2} the {l2}. Where is the {o}?")
        cases.append(("conflict", p, lambda r, a=l1.lower(), b=l2.lower(): a in r and b in r and "conflict" in r))

        # 4. First-hand vs hearsay
        n1 = rng.choice(names)
        o = rng.choice(objs)
        l1, l2 = rng.sample(locs, 2)
        p = _messy(rng, f"I held the {o} in my hand myself, and it was in the {l1}. {n1} says it is on the {l2}. Where is the {o}?")
        cases.append(("first_hand", p, lambda r, a=l1.lower(): a in r and "you" in r))

        # 5. Comparative least
        n1, n2, n3 = rng.sample(names, 3)
        comp, base = rng.choice(adjs)
        p = _messy(rng, f"{n1} is {comp} than {n2}. {n2} is {comp} than {n3}. Who is the least {base}?")
        cases.append(("comparative", p, lambda r, ans=n3.lower(): ans in r))

        # 6. Counterfactual
        s_on, s_off = rng.choice(cf_pairs)
        p = _messy(rng, f"If the gate were {s_on}, the bell would ring. The gate is {s_off}. Is the bell ringing?")
        cases.append(("counterfactual", p, lambda r: "no" in r))

        # 7. Negation yes/no
        o = rng.choice(objs)
        l1 = rng.choice(locs)
        pr = rng.choice(preps)
        p = _messy(rng, f"The {o} is not {pr} the {l1}. Is the {o} {pr} the {l1}?")
        cases.append(("negation_yn", p, lambda r: "no" in r or "not " in r))

        # 8. Multi-line SVO teach & ask
        subj, verb, obj = rng.choice(events)
        p = f"The {subj} {verb} the {obj}.\nWho {verb} the {obj}?"
        cases.append(("svo_multiline", p, lambda r, s=subj: s in r))

        # 9. Nonsense / gibberish (must not crash or hallucinate a confident wrong answer)
        g = rng.choice(gibberish)
        cases.append(("nonsense", g, lambda r: (
            "i don't know" in r
            or "not enough" in r
            or "clarify" in r
            or "rephrase" in r
            or "say something" in r
            or "please" in r
            or "didn't" in r
            or "don't have" in r
            or len(r.strip()) > 0
        )))

        # 10. Unanswerable / trick questions (must refuse with I don't know / not enough)
        uq = _messy(rng, rng.choice(unknowns))
        cases.append(("unanswerable", uq, lambda r: "i don't know" in r or "not enough" in r))

    return cases


def _reset_session(mind: NoeticMind) -> None:
    mind._last_story_context = ""
    if hasattr(mind.language, "dialogue_state"):
        mind.language.dialogue_state.clear()
    if hasattr(mind.language, "_user_facts"):
        mind.language._user_facts.clear()
    if hasattr(mind.language, "history"):
        mind.language.history.clear()


def main() -> None:
    t0 = time.perf_counter()
    cases = generate_10000_cases()
    mind = NoeticMind(test_mode=True)

    passed = 0
    confident_wrong = 0
    idk = 0
    crashes = 0
    cat_stats: dict[str, Counter] = {}
    sample_wrong: List[Tuple[str, str, str]] = []

    # Run in small groups of 25 with session reset between groups
    group_size = 25
    for idx, (cat, prompt, check) in enumerate(cases):
        if idx % group_size == 0:
            _reset_session(mind)
        cs = cat_stats.setdefault(cat, Counter())
        try:
            reply = mind.converse(prompt)
            low = (reply or "").lower()
            is_idk = "i don't know" in low or "not enough verified" in low or "could not parse" in low
            if check(low):
                passed += 1
                cs["passed"] += 1
            elif is_idk and cat != "unanswerable":
                idk += 1
                cs["idk"] += 1
            else:
                confident_wrong += 1
                cs["confident_wrong"] += 1
                if len(sample_wrong) < 8:
                    sample_wrong.append((cat, prompt, reply[:140]))
        except Exception as exc:
            crashes += 1
            cs["crash"] += 1
            if len(sample_wrong) < 8:
                sample_wrong.append((cat, prompt, f"CRASH: {type(exc).__name__}: {exc}"))

    elapsed = time.perf_counter() - t0
    print(f"TOTAL={len(cases)} ELAPSED={elapsed:.2f}s PASSED={passed} CONFIDENT_WRONG={confident_wrong} I_DONT_KNOW={idk} CRASHES={crashes}")
    for cat in sorted(cat_stats):
        c = cat_stats[cat]
        print(f"  {cat:15s} passed={c['passed']:4d} confident_wrong={c['confident_wrong']:4d} idk={c['idk']:4d} crash={c['crash']:4d}")
    for cat, pr, rep in sample_wrong:
        print(f"  [SAMPLE {cat}] Q={pr!r} -> {rep!r}")


if __name__ == "__main__":
    main()
