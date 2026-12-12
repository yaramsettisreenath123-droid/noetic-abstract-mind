"""
Comprehensive 3-Layer + End-to-End Evaluation Suite for Noetic Mind:
  1. Intent Routing Benchmark (isolated from retrieval)
  2. Retrieval Ranking Benchmark (Top-1, Top-5, MRR, NDCG@5, P@5)
  3. Pure Reasoning with Correct Facts Supplied (isolated from retrieval)
  4. End-to-End Multi-Turn Conversation Evaluation

Run:
    python -B evaluate_suite.py
"""

from typing import List, Tuple
from noetic.core import NoeticMind
from benchmark_retrieval import run_benchmark


def eval_intent_routing() -> Tuple[int, int, List[str]]:
    cases = [
        ("SOCIAL_CHAT", "how are you", ["doing well", "thinking clearly", "listening"], ["dna", "rule "]),
        ("SOCIAL_CHAT", "How are youu", ["doing well", "thinking clearly"], ["noted —", "dna"]),
        ("SOCIAL_CHAT", "what have you been working on", ["conversational routing", "concepts"], ["noun", "grammar"]),
        ("SOCIAL_CHAT", "do think u moving further", ["graph traversal", "improved"], ["dna", "wikipedia"]),
        ("SEARCH_CMD", "then use internet find answer", ["offline", "internet"], ["then has"]),
        ("CLARIFY", "what should i do?", ["missing context", "specific situation"], ["recommended next steps", "project keeps breaking"]),
        ("CLARIFY", "it's not working", ["more detail", "failing"], ["tattoo", "fish"]),
        ("CLARIFY", "how do i fix it?", ["more detail", "failing"], ["supply, demand", "black hole"]),
        ("TEACH", "remember that chronic stress causes cognitive dissonance", ["--[causes]-->", "chronic stress"], []),
        ("SITUATION", "Sarah has an interview soon, needs directions, and her phone battery is at 3%. What should Sarah do?", ["directions", "battery"], ["electrochemical"]),
    ]

    passed = 0
    details: List[str] = []
    for label, prompt, must_have, must_not in cases:
        # Use a fresh mind for each isolated intent check so prior turns never bleed
        m = NoeticMind.create_preloaded(name="IntentBench")
        ans = m.converse(prompt)
        low = ans.lower()
        ok = any(k in low for k in must_have) and not any(b in low for b in must_not)
        if ok:
            passed += 1
        details.append(f"  [{'PASS' if ok else 'FAIL'}] [{label}] {prompt!r} -> {ans.splitlines()[0][:85]!r}")
    return passed, len(cases), details


def eval_fact_supplied_reasoning() -> Tuple[int, int, List[str]]:
    details: List[str] = []
    passed = 0
    total = 0

    # 1. Deductive syllogism
    total += 1
    m1 = NoeticMind.create_preloaded(name="ReasonBench1")
    m1.converse("All birds can fly.")
    m1.converse("Tweety is a bird.")
    r1 = m1.converse("Can Tweety fly?")
    ok1 = "yes" in r1.lower() and "tweety" in r1.lower()
    passed += int(ok1)
    details.append(f"  [{'PASS' if ok1 else 'FAIL'}] Deductive syllogism -> {r1.splitlines()[0][:85]!r}")

    # 2. Entity transfer tracking
    total += 1
    m2 = NoeticMind.create_preloaded(name="ReasonBench2")
    m2.converse("John gave Mary a book.")
    m2.converse("Mary gave Sam the book.")
    r2 = m2.converse("Who has the book?")
    ok2 = "sam" in r2.lower()
    passed += int(ok2)
    details.append(f"  [{'PASS' if ok2 else 'FAIL'}] Entity transfer -> {r2.splitlines()[0][:85]!r}")

    # 3. Multi-hop precondition / unlock chain
    total += 1
    m3 = NoeticMind.create_preloaded(name="ReasonBench3")
    m3.converse("The blue key opens the locker. The notebook is inside the locker. The password is written in the notebook.")
    r3 = m3.converse("What do I need to get the password?")
    ok3 = all(k in r3.lower() for k in ("blue key", "locker", "notebook", "password"))
    passed += int(ok3)
    details.append(f"  [{'PASS' if ok3 else 'FAIL'}] Multi-hop unlock chain -> {r3.splitlines()[0][:85]!r}")

    # 4. Multi-hop organizational hierarchy
    total += 1
    m4 = NoeticMind.create_preloaded(name="ReasonBench4")
    m4.converse("John reports to Manager A. Manager A reports to Director X.")
    r4 = m4.converse("Who does John ultimately report to?")
    ok4 = "director x" in r4.lower()
    passed += int(ok4)
    details.append(f"  [{'PASS' if ok4 else 'FAIL'}] Org hierarchy traversal -> {r4.splitlines()[0][:85]!r}")

    # 5. Symbolic causal chain proof
    total += 1
    m5 = NoeticMind.create_preloaded(name="ReasonBench5")
    r5 = m5.converse("prove how chronic stress leads to mental fatigue")
    ok5 = "causal" in r5.lower()
    passed += int(ok5)
    details.append(f"  [{'PASS' if ok5 else 'FAIL'}] Symbolic causal proof -> {r5.splitlines()[0][:85]!r}")

    # 6. Schedule belief revision
    total += 1
    m6 = NoeticMind.create_preloaded(name="ReasonBench6")
    m6.converse("dentist moved from tuesday to thursday")
    r6 = m6.converse("when is my dentist?")
    ok6 = "thursday" in r6.lower()
    passed += int(ok6)
    details.append(f"  [{'PASS' if ok6 else 'FAIL'}] Schedule belief revision -> {r6.splitlines()[0][:85]!r}")

    return passed, total, details


def eval_end_to_end() -> Tuple[int, int, List[str]]:
    details: List[str] = []
    passed = 0
    total = 0

    # 1. Urgent 5-line stream prioritization (no QA leak)
    total += 1
    m1 = NoeticMind.create_preloaded(name="E2E1")
    if hasattr(m1, "qa_index"):
        m1.qa_index.learn_qa("what should i do?", "my project keeps breaking sometimes i think i should quit", source="test_leak")
    r1 = m1.converse("my train got cancelled\nphone battery is 2%\nhaven't eaten all day\nmeeting starts in 30 minutes\nwhat should i do?")
    ok1 = "most urgent" in r1.lower() and "meeting" in r1.lower() and "project keeps breaking" not in r1.lower()
    passed += int(ok1)
    details.append(f"  [{'PASS' if ok1 else 'FAIL'}] 5-line urgent triage -> {r1.splitlines()[0][:85]!r}")

    # 2. Sequential 4-situation isolation in one mind
    m2 = NoeticMind.create_preloaded(name="E2E2")
    m2.converse("The village doctor is sick, a storm blocked the road, and medicine is needed.")
    r_doc = m2.converse("What are some options?")
    m2.converse("John reports to Manager A. Manager A reports to Director X.")
    m2.converse("John needs approval for a budget request.")
    r_john = m2.converse("What should John do?")
    m2.converse("lost my keys")
    m2.converse("checked room")
    m2.converse("checked car")
    r_keys = m2.converse("what should i do?")
    r_exam = m2.converse("exam tomorrow, haven't studied, stressed, what should i do?")

    total += 4
    checks = [
        ("E2E Village Doctor", "neighboring villages" in r_doc.lower(), r_doc),
        ("E2E John Approval", "manager a" in r_john.lower() and "village" not in r_john.lower(), r_john),
        ("E2E Lost Keys", "retrace" in r_keys.lower() and "village" not in r_keys.lower(), r_keys),
        ("E2E Exam Triage", "high-yield" in r_exam.lower() and "retrace" not in r_exam.lower(), r_exam),
    ]
    for name, ok, resp in checks:
        passed += int(ok)
        details.append(f"  [{'PASS' if ok else 'FAIL'}] {name} -> {resp.splitlines()[0][:85]!r}")

    # 3. Keyword-collision / out-of-knowledge honesty
    total += 2
    m3 = NoeticMind.create_preloaded(name="E2E3")
    r_code = m3.converse("what is code red in army")
    r_vit = m3.converse("is vitiligo life long condition")
    ok_code = "dna genetic code" not in r_code.lower()
    ok_vit = "don't have a stored fact" in r_vit.lower()
    passed += int(ok_code) + int(ok_vit)
    details.append(f"  [{'PASS' if ok_code else 'FAIL'}] Code red collision guard -> {r_code.splitlines()[0][:85]!r}")
    details.append(f"  [{'PASS' if ok_vit else 'FAIL'}] Vitiligo collision guard -> {r_vit.splitlines()[0][:85]!r}")

    return passed, total, details


def main() -> None:
    print("==========================================")
    print("1. INTENT ROUTING BENCHMARK (ISOLATED)")
    print("==========================================")
    ip, it, idet = eval_intent_routing()
    print(f"Intent Routing Accuracy: {round(100.0 * ip / it, 1)}% ({ip}/{it})")
    for line in idet:
        print(line)

    print("\n==========================================")
    print("2. PURE REASONING (CORRECT FACTS SUPPLIED)")
    print("==========================================")
    rp, rt, rdet = eval_fact_supplied_reasoning()
    print(f"Fact-Supplied Reasoning Accuracy: {round(100.0 * rp / rt, 1)}% ({rp}/{rt})")
    for line in rdet:
        print(line)

    print("\n==========================================")
    print("3. END-TO-END CONVERSATION EVALUATION")
    print("==========================================")
    ep, et, edet = eval_end_to_end()
    print(f"End-to-End Pass Rate: {round(100.0 * ep / et, 1)}% ({ep}/{et})")
    for line in edet:
        print(line)

    print("\n==========================================")
    print("4. RETRIEVAL RANKING BENCHMARK")
    print("==========================================")
    ret = run_benchmark()

    overall = round((100.0 * ip / it + 100.0 * rp / rt + 100.0 * ep / et) / 3.0, 1)
    print("\n==========================================")
    print(f"SUMMARY: Intent={round(100.0*ip/it,1)}% | Reasoning={round(100.0*rp/rt,1)}% | E2E={round(100.0*ep/et,1)}% | Retrieval MRR={ret['mrr']:.3f} | NDCG@5={ret['ndcg_at_5']:.3f}")
    print(f"Composite (Intent+Reasoning+E2E): {overall}%")
    print("==========================================")


if __name__ == "__main__":
    main()
