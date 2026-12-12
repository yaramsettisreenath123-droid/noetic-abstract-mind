"""Run the pasteable S3-S12 scenarios and print an honest transcript.

Usage:
    python -B benchmarks/scenario_probe.py            # all scenarios
    python -B benchmarks/scenario_probe.py S4 S7 S12  # selected scenarios

Each scenario uses a fresh mind unless it explicitly says "turn by turn".
The output is meant to be scored by hand against docs/SCORING_RUBRIC.md; the
commentary in this file only flags obvious structural failures (empty answer,
generic template replacement), never the expected answer strings.
"""

from __future__ import annotations

import sys

from noetic import NoeticMind

BLOCKS = {
    "S3": (
        "Design a coffee shop.\n\n"
        "Requirements:\n"
        "- Under $50,000\n"
        "- Seats 20 people\n"
        "- Has outdoor seating\n\n"
        "Remember these requirements.\n\n"
        "Now suggest furniture.\n\n"
        "Now suggest lighting.\n\n"
        "Now suggest menu items.\n\n"
        "Now review the final design. Did it satisfy all original requirements?"
    ),
    "S4": (
        "I need to travel from Hyderabad to New York.\n\n"
        "My passport expires in 2 months.\n"
        "I have $1500.\n"
        "I need to arrive within 3 weeks.\n\n"
        "What should I do first?"
    ),
    "S5": (
        "A library organizes books by category.\n\n"
        "How is that similar to organizing files on a computer?"
    ),
    "S6": (
        "All blue birds can swim.\n\n"
        "Tweety is a blue bird.\n\n"
        "Tweety cannot swim.\n\n"
        "What assumptions conflict?"
    ),
    "S7": (
        "Tell me a joke.\n\n"
        "Now solve:\n\n"
        "17 \u00d7 24\n\n"
        "Now create a shopping list for pasta.\n\n"
        "Now explain gravity.\n\n"
        "Now summarize everything we have done."
    ),
    "S8": (
        "Write a Python program that models a traffic intersection using a state machine "
        "and detects invalid light transitions."
    ),
    "S9": (
        "Estimate how many piano tuners are in London.\n\n"
        "After answering, critique your estimate and identify weaknesses."
    ),
    "S10": (
        "Rule:\n"
        "Every Zorp is a Flarn.\n"
        "Every Flarn is a Kelt.\n\n"
        "What is a Zorp?"
    ),
    "S11": (
        "Remember this:\n\n"
        "Project Atlas\n"
        "Budget: $100,000\n"
        "Deadline: June\n"
        "Team: 5 developers\n\n"
        "Now:\n\n"
        "1. Create a project plan.\n"
        "2. Reduce budget to $70,000.\n"
        "3. Add 2 more developers.\n"
        "4. Delay deadline by 2 months.\n"
        "5. Review the plan.\n"
        "6. Explain every change you made and why."
    ),
}

TURN_BY_TURN = {
    "S12": [
        "Dogs can fly.",
        "Actually dogs cannot fly.",
        "Actually some fictional dogs can fly.",
        "Can dogs fly?",
    ],
}


def _run_block(name: str, text: str) -> str:
    mind = NoeticMind.create_preloaded(name="Probe_" + name)
    return mind.converse(text)


def _run_turns(name: str, turns: list[str]) -> str:
    mind = NoeticMind.create_preloaded(name="Probe_" + name)
    out = []
    for index, turn in enumerate(turns, 1):
        out.append(f"--- turn {index}: {turn}")
        out.append(mind.converse(turn))
        out.append("")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    wanted = {arg.upper() for arg in argv[1:]} or set(BLOCKS) | set(TURN_BY_TURN)
    for name in sorted(wanted):
        print("=" * 70)
        print(name)
        print("=" * 70)
        if name in BLOCKS:
            print(_run_block(name, BLOCKS[name]))
        elif name in TURN_BY_TURN:
            print(_run_turns(name, TURN_BY_TURN[name]))
        else:
            print(f"(unknown scenario {name})")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
