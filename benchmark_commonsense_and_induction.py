"""
Benchmark: Common-Sense World Reasoning, Inductive Rule Learning & Critic Mistake Learning.

Run:
    python -B benchmark_commonsense_and_induction.py
"""

from noetic.core import NoeticMind


def run_benchmark() -> None:
    passed = 0
    total = 0

    print("=== 1. Common-Sense Physical & Causal Reasoning ===")
    cs_cases = [
        ("Drop glass on tile", ["John dropped a glass on a tile floor. What probably happened?"], ["broke", "shattered"]),
        ("Candle underwater", ["A candle is under water. Can it stay lit?"], ["no", "oxygen"]),
        ("Forgot umbrella in rain", ["A person forgets an umbrella. It starts raining. What problem might occur?"], ["wet", "soaked"]),
        ("Ice on hot pan", ["An ice cube is left on a hot pan. What happens?"], ["melt", "water"]),
        ("Heavy boulder on thin ice", ["A heavy boulder is placed on thin ice. What might happen?"], ["crack", "collapse"]),
    ]
    for name, turns, expected_kws in cs_cases:
        total += 1
        m = NoeticMind.create_preloaded(name="CSBench")
        ans = ""
        for t in turns:
            ans = m.converse(t)
        ok = any(k in ans.lower() for k in expected_kws)
        passed += int(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:28s} -> {ans.splitlines()[0][:85]!r}")

    print("\n=== 2. Inductive Experience-to-Rule Learning ===")
    total += 1
    m_ind = NoeticMind.create_preloaded(name="IndBench")
    m_ind.converse("Dog A has fur.")
    m_ind.converse("Dog B has fur.")
    r_ind_3 = m_ind.converse("Dog C has fur.")
    r_ind_q = m_ind.converse("Do dogs have fur?")
    ok_ind = ("dogs usually have fur" in r_ind_3.lower()) and ("dogs usually have fur" in r_ind_q.lower())
    passed += int(ok_ind)
    print(f"  [{'PASS' if ok_ind else 'FAIL'}] Dog A/B/C -> Dogs usually have fur -> {r_ind_q[:85]!r}")

    total += 1
    m_ind2 = NoeticMind.create_preloaded(name="IndBench2")
    m_ind2.converse("Sparrow 1 can fly.")
    m_ind2.converse("Sparrow 2 can fly.")
    r_sp = m_ind2.converse("Sparrow 3 can fly.")
    ok_sp = "sparrows usually can fly" in r_sp.lower()
    passed += int(ok_sp)
    print(f"  [{'PASS' if ok_sp else 'FAIL'}] Sparrow 1/2/3 -> Sparrows usually can fly -> {r_sp[:85]!r}")

    print("\n=== 3. Critic Learning from Mistakes ===")
    total += 1
    m_cr = NoeticMind.create_preloaded(name="CriticLearnBench")
    m_cr.language.answer_critic.record_mistake("what is code red in army", "DNA Genetic Code & Transcription")
    rep = m_cr.language.answer_critic.evaluate(
        "what is code red in army",
        "Let's look at DNA Genetic Code & Transcription.",
        intent="FACT_LOOKUP",
        grounding_score=3.5,
    )
    ok_cr = rep.verdict == "REJECT"
    passed += int(ok_cr)
    print(f"  [{'PASS' if ok_cr else 'FAIL'}] Learned mistake blocked -> verdict={rep.verdict}, conf={rep.overall_confidence:.3f}")

    print(f"\nSUMMARY: {passed}/{total} passed ({100.0 * passed / total:.1f}%)")


if __name__ == "__main__":
    run_benchmark()
