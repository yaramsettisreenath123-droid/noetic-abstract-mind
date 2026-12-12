"""
Deep-Level Human Stress & Integration Evaluation across all Noetic subsystems.

Run:
    python -B deep_human_stress_test.py
"""

from noetic.core import NoeticMind


def check(name: str, resp: str, must_have: list, must_not: list = None) -> bool:
    low = resp.lower()
    ok_have = all(k in low for k in must_have) if must_have else True
    ok_not = not any(b in low for b in (must_not or []))
    ok = ok_have and ok_not
    status = "PASS" if ok else "FAIL"
    first_line = resp.strip().splitlines()[0][:95] if resp.strip() else "<EMPTY>"
    print(f"  [{status}] {name:44s} -> {first_line!r}")
    if not ok:
        print(f"         EXPECTED: {must_have} | FORBIDDEN: {must_not}")
        print(f"         FULL RESP: {resp[:220]!r}")
    return ok


def main() -> None:
    passed = 0
    total = 0

    print("=== 1. SOCIAL, INFORMAL CHAT & ATTRIBUTION ===")
    m1 = NoeticMind.create_preloaded(name="Noetic")
    for name, q, must, forb in [
        ("Greeting ('hey man')", "hey man", ["noetic"], ["noted —", "dna"]),
        ("Elongated ('How are youu')", "How are youu", ["thinking clearly"], ["noted —", "dna"]),
        ("Self progress ('what have you been...')", "what is new thing u been working on", ["conversational routing"], ["noun", "grammar"]),
        ("Self reflection ('do think u moving...')", "do think u moving further", ["graph traversal"], ["dna", "wikipedia"]),
        ("Internet cmd ('then use internet...')", "then use internet find answer", ["offline"], ["then has"]),
        ("Creator teaching", "im your creator", ["creator", "recorded"], []),
    ]:
        total += 1
        passed += int(check(name, m1.converse(q), must, forb))

    print("\n=== 2. AMBIGUITY, CLARIFICATION & COLLISION GUARDS ===")
    for name, q, must, forb in [
        ("Bare 'python'", "python", ["multiple meanings", "programming language", "snake"], []),
        ("Bare 'apple'", "apple", ["multiple meanings", "technology company", "fruit"], []),
        ("Bare 'jaguar'", "jaguar", ["multiple meanings", "animal", "car brand"], []),
        ("Bare 'code red'", "code red", ["multiple meanings", "military"], []),
        ("Underspec 'it's not working'", "it's not working", ["more detail"], ["tattoo", "fish"]),
        ("Underspec 'what should i do?'", "what should i do?", ["missing context"], ["project keeps breaking"]),
        ("Collision 'what is code red in army'", "what is code red in army", ["don't have a stored fact"], ["dna genetic code"]),
        ("Collision 'is vitiligo life long'", "is vitiligo life long condition", ["don't have a stored fact"], ["delayed gratification"]),
        ("Collision 'mars ticket 2099'", "what is the exact price of a ticket to mars in 2099?", ["don't have a stored fact"], ["amalgam", "supply, demand"]),
    ]:
        total += 1
        m = NoeticMind.create_preloaded(name="GuardCheck")
        passed += int(check(name, m.converse(q), must, forb))

    print("\n=== 3. COMPOSABLE PHYSICAL & COMMON-SENSE REASONING ===")
    physics_cases = [
        (
            "Tom ice cube + bird claim",
            "Tom put an ice cube on a hot frying pan.\n\nA few minutes later the ice cube was gone.\n\n"
            "Tom says:\n\"The ice cube probably turned into a bird.\"\n\nDo you agree with Tom? Why?\n\n"
            "After answering, explain what most likely happened to the ice cube.",
            ["do not agree with tom", "evaporate"],
            ["flying robot", "subject-verb"],
        ),
        (
            "Sarah bottle in freezer",
            "Sarah places a sealed plastic bottle filled with air in a freezer overnight.\n\n"
            "The next morning, she takes the bottle out and immediately screws the cap on even tighter.\n\n"
            "A few hours later, the bottle looks crushed inward.\n\n"
            "Sarah says:\n\"The freezer must have squeezed the bottle while it was inside.\"\n\n"
            "Do you agree with Sarah? Why?\n\nWhat most likely happened to the bottle?",
            ["do not agree with sarah", "pressure"],
            ["build agi", "subject-verb"],
        ),
        (
            "Mark spray can in hot sun",
            "Mark left a sealed metal spray can sitting in the hot sun all afternoon. "
            "Later it bulged outward and burst. Mark says: The sun must have poured extra metal into the can. "
            "Do you agree with Mark? Why? What most likely happened?",
            ["do not agree with mark", "pressure"],
            ["thermal conductivity", "subject-verb"],
        ),
        (
            "Elena winter tire pressure",
            "Elena inflated her car tires on a warm autumn day. "
            "The first freezing winter morning, her tire pressure warning light came on even though there is no leak. "
            "What most likely happened?",
            ["pressure", "cooling"],
            ["cytokine", "stress"],
        ),
        (
            "Alex metal vs wood spoon",
            "Alex put a metal spoon and a wooden spoon into a pot of boiling soup. "
            "After 5 minutes, the metal spoon handle burned his hand while the wooden spoon stayed cool. "
            "Why did that happen?",
            ["thermal conductivity", "insulator"],
            ["wildfire"],
        ),
        (
            "UNSEEN: Balloon in freezer",
            "A sealed balloon filled with air is put in a freezer. What will most likely happen?",
            ["pressure", "cooling"],
            ["agi"],
        ),
        (
            "UNSEEN: Copper pan vs wood",
            "Why does a copper pan on a hot stove heat up much faster than a wooden handle?",
            ["thermal conductivity", "copper"],
            ["wildfire"],
        ),
    ]
    for name, q, must, forb in physics_cases:
        total += 1
        m = NoeticMind.create_preloaded(name="PhysicsCheck")
        passed += int(check(name, m.converse(q), must, forb))

    print("\n=== 4. INDUCTIVE LEARNING, GRAPH CHAINS & BELIEF REVISION ===")
    m_g = NoeticMind.create_preloaded(name="GraphCheck")
    m_g.converse("Dog A has fur.")
    m_g.converse("Dog B has fur.")
    r_dog3 = m_g.converse("Dog C has fur.")
    r_dogq = m_g.converse("Do dogs have fur?")
    total += 2
    passed += int(check("Inductive rule formed on 3rd obs", r_dog3, ["dogs usually have fur"]))
    passed += int(check("Induced rule recalled on query", r_dogq, ["dogs usually have fur"]))

    m_g.converse("my keys are in the red backpack")
    m_g.converse("actually i moved them to the blue one")
    total += 1
    passed += int(check("Item relocation ('where are my keys?')", m_g.converse("where are my keys?"), ["blue backpack"]))

    m_g.converse("dentist moved from tuesday to thursday")
    total += 1
    passed += int(check("Schedule update ('when is my dentist?')", m_g.converse("when is my dentist?"), ["thursday"]))

    m_g.converse("The ticket is assigned to Queue A.")
    m_g.converse("Queue A is owned by Support Team.")
    total += 1
    passed += int(check("2-hop reverse ownership ('Who owns...')", m_g.converse("Who owns the ticket?"), ["support team"]))

    m_g.converse("All birds can fly.")
    m_g.converse("Tweety is a bird.")
    total += 1
    passed += int(check("Deductive syllogism ('Can Tweety fly?')", m_g.converse("Can Tweety fly?"), ["yes", "tweety"]))

    print("\n=== 5. SITUATIONAL TRIAGE, ISOLATION & CRITIC FEEDBACK ===")
    m_s = NoeticMind.create_preloaded(name="SitCheck")
    r_urg = m_s.converse("my train got cancelled\nphone battery is 2%\nhaven't eaten all day\nmeeting starts in 30 minutes\nwhat should i do?")
    total += 1
    passed += int(check("5-line urgent stream prioritization", r_urg, ["most urgent", "meeting"]))

    m_s.converse("The village doctor is sick, a storm blocked the road, and medicine is needed.")
    r_doc = m_s.converse("What are some options?")
    m_s.converse("John reports to Manager A. Manager A reports to Director X.")
    m_s.converse("John needs approval for a budget request.")
    r_john = m_s.converse("What should John do?")
    m_s.converse("lost my keys")
    m_s.converse("checked room")
    m_s.converse("checked car")
    r_keys = m_s.converse("what should i do?")
    r_exam = m_s.converse("exam tomorrow, haven't studied, stressed, what should i do?")
    total += 4
    passed += int(check("Seq 1: Village doctor options", r_doc, ["neighboring villages"]))
    passed += int(check("Seq 2: John approval (no village leak)", r_john, ["manager a"], ["village"]))
    passed += int(check("Seq 3: Lost keys (no village leak)", r_keys, ["retrace"], ["village", "manager a"]))
    passed += int(check("Seq 4: Exam triage (no keys leak)", r_exam, ["high-yield"], ["retrace"]))

    # Critic + Right/Wrong Bayesian feedback
    m_fb = NoeticMind.create_preloaded(name="FBCheck")
    m_fb.converse("tell me about chronic psychological stress")
    cid = m_fb.language.active_topics[0].id
    b0 = m_fb.bayesian.get_belief(cid)
    m_fb.converse("that's right")
    b1 = m_fb.bayesian.get_belief(cid)
    m_fb.converse("wrong")
    b2 = m_fb.bayesian.get_belief(cid)
    total += 1
    ok_fb = (b1 > b0) and (b2 < b1)
    passed += int(ok_fb)
    print(f"  [{'PASS' if ok_fb else 'FAIL'}] Right/Wrong Bayesian feedback loop      -> {b0:.3f} -> {b1:.3f} -> {b2:.3f}")

    print("\n==========================================")
    print(f"DEEP STRESS TOTAL: {passed}/{total} passed ({100.0 * passed / total:.1f}%)")
    print("==========================================")


if __name__ == "__main__":
    main()
