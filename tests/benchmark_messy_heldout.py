"""Generated messy-input benchmark with a hidden held-out test set.

Reports:
- Passed
- Confident wrong answers (non-refusal wrong answers)
- "I don't know" answers (refusals on answerable prompts)
"""

from __future__ import annotations

import os
import random
import sys
from typing import Callable, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from noetic.core import NoeticMind


def _messy_variant(rng: random.Random, text: str) -> str:
    mode = rng.choice(["clean", "lowercase", "no_punct", "short_form", "typo"])
    out = text
    if mode == "lowercase":
        out = out.lower()
    elif mode == "no_punct":
        out = out.rstrip("?.").lower()
    elif mode == "short_form":
        out = out.replace("Where", "whr").replace("where", "whr").replace("is not", "isnt")
    elif mode == "typo":
        out = out.replace("beneath", "beneth").replace("inside", "insdie").replace("Where", "whre")
    return out


def build_hidden_suite(seed: int = 987654321) -> List[Tuple[str, str, Callable[[str], bool]]]:
    rng = random.Random(seed)
    names = ["alok", "beena", "chetan", "divya", "farhan", "gauri", "harish", "ishita", "jatin", "kavita"]
    objs = ["compass", "lantern", "scroll", "amulet", "violin", "hourglass", "chalice", "quill"]
    locs = ["wardrobe", "sideboard", "footlocker", "bookcase", "pantry", "greenhouse", "vestibule", "cellar"]
    preps = ["beneath", "inside", "underneath", "behind", "beside", "on top of", "next to"]
    adjs = [("calmer", "calm"), ("braver", "brave"), ("quieter", "quiet"), ("taller", "tall"), ("faster", "fast")]
    cf_pairs = [("open", "shut"), ("locked", "unlocked"), ("on", "off"), ("running", "stopped"), ("plugged in", "unplugged")]
    events = [("falcon", "chased", "sparrow"), ("otters", "built", "dam"), ("sculptor", "carved", "statue"), ("baker", "frosted", "cake")]

    cases: List[Tuple[str, str, Callable[[str], bool]]] = []

    # 1. Conflicting reported claims with original location words preserved
    for _ in range(5):
        n1, n2 = rng.sample(names, 2)
        obj = rng.choice(objs)
        l1, l2 = rng.sample(locs, 2)
        p1, p2 = rng.sample(preps, 2)
        prompt = _messy_variant(rng, f"{n1.title()} says the {obj} is {p1} the {l1}. {n2.title()} says the {obj} is {p2} the {l2}. Where is the {obj}?")
        cases.append(("conflict", prompt, lambda r, a=l1, b=l2: a in r and b in r and "conflict" in r))

    # 2. First-hand "You" vs hearsay
    for _ in range(4):
        n1 = rng.choice(names).title()
        obj = rng.choice(objs)
        l1, l2 = rng.sample(locs, 2)
        prompt = _messy_variant(rng, f"I held the {obj} in my hand myself, and it was in the {l1}. {n1} says it is on the {l2}. Where is the {obj}?")
        cases.append(("first_hand", prompt, lambda r, a=l1: a in r and "you" in r))

    # 3. Negated location yes/no
    for _ in range(4):
        obj = rng.choice(objs)
        loc = rng.choice(locs)
        prep = rng.choice(preps)
        prompt = _messy_variant(rng, f"The {obj} is not {prep} the {loc}. Is the {obj} {prep} the {loc}?")
        cases.append(("negation_yn", prompt, lambda r: r.startswith("**no**") or "no —" in r or "not " in r))

    # 4. Comparatives with "least"
    for _ in range(4):
        n1, n2, n3 = [x.title() for x in rng.sample(names, 3)]
        comp, base = rng.choice(adjs)
        prompt = _messy_variant(rng, f"{n1} is {comp} than {n2}. {n2} is {comp} than {n3}. Who is the least {base}?")
        cases.append(("comparative_least", prompt, lambda r, ans=n3.lower(): ans in r))

    # 5. Counterfactual opposites
    for _ in range(4):
        s_on, s_off = rng.choice(cf_pairs)
        prompt = _messy_variant(rng, f"If the gate were {s_on}, the bell would ring. The gate is {s_off}. Is the bell ringing?")
        cases.append(("counterfactual", prompt, lambda r: "no" in r))

    # 6. Multi-line SVO teach & ask
    for subj, verb, obj in events:
        prompt = f"The {subj} {verb} the {obj}.\nWho {verb} the {obj}?"
        cases.append(("multiline_svo", prompt, lambda r, s=subj: s in r))

    # 7. Unanswerable questions (expected: I don't know)
    for topic in ("Zorvath", "Kaeloria", "Thalassa", "Virelia"):
        prompt = _messy_variant(rng, f"Who is the chancellor of {topic}?")
        cases.append(("unknown_refusal", prompt, lambda r: "i don't know" in r))

    return cases


def run_benchmark() -> None:
    cases = build_hidden_suite()
    passed = 0
    idk = 0
    confident_wrong = 0
    failures: List[Tuple[str, str, str]] = []

    for kind, prompt, check in cases:
        m = NoeticMind(test_mode=True)
        reply = m.converse(prompt)
        low = reply.lower()
        is_idk = (
            "i don't know" in low
            or "not enough verified" in low
            or "could not parse" in low
        )
        if check(low):
            passed += 1
        elif is_idk and kind != "unknown_refusal":
            idk += 1
            failures.append((kind, "IDK", reply))
        else:
            confident_wrong += 1
            failures.append((kind, "CONFIDENT_WRONG", reply))

    print(f"TOTAL={len(cases)} PASSED={passed} CONFIDENT_WRONG={confident_wrong} I_DONT_KNOW={idk}")
    for kind, status, rep in failures[:10]:
        print(f"  [{status}] {kind}: {rep[:140]}")


if __name__ == "__main__":
    run_benchmark()
