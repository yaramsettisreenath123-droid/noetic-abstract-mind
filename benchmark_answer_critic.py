"""
Benchmark for Answer Checking (Verifier & Critic Module).

Evaluates AnswerCritic across:
  - Valid factual, social, clarification, and situational answers (expected: ACCEPT)
  - Off-subject keyword hijacks, raw dataset leaks, social hijacks, and cross-situation leaks (expected: REJECT)

Run:
    python -B benchmark_answer_critic.py
"""

from typing import List, Set, Tuple
from noetic.reasoning.answer_critic import AnswerCritic


def run_critic_benchmark() -> None:
    critic = AnswerCritic()

    # (name, query, candidate, intent, grounding_score, forbidden_terms, expected_accept)
    cases: List[Tuple[str, str, str, str, float | None, Set[str] | None, bool]] = [
        (
            "Valid Factual Answer",
            "how does chronic stress lead to mental fatigue",
            "Chronic Psychological Stress elevates cortisol and leads to Mental Fatigue & Sleep Deprivation.",
            "FACT_LOOKUP",
            4.1,
            None,
            True,
        ),
        (
            "Valid Social Reply",
            "How are youu",
            "I'm doing well and thinking clearly! How are you doing today?",
            "SOCIAL_CHAT",
            None,
            None,
            True,
        ),
        (
            "Valid Clarification",
            "it's not working",
            "I need a bit more detail to help with that — what specifically is failing?",
            "CLARIFY",
            None,
            None,
            True,
        ),
        (
            "Valid Situational Action Plan",
            "John needs budget approval. What should John do?",
            "**Situation Assessment (John):**\n  1. Start with Manager A for budget approval.\n  2. Escalate to Director X.",
            "SITUATION",
            None,
            None,
            True,
        ),
        (
            "Keyword Hijack (Code Red -> DNA)",
            "what is code red in army",
            "Let's look at **DNA Genetic Code & Transcription** in genetics: SyntaxError inhibits Code Execution.",
            "FACT_LOOKUP",
            1.6,
            None,
            False,
        ),
        (
            "Keyword Hijack (Vitiligo -> Planning)",
            "is vitiligo life long condition",
            "Let's look at **Delayed Gratification & Long-Term Planning** in behavior science.",
            "MEDICAL",
            1.4,
            None,
            False,
        ),
        (
            "Raw SciQ Dataset Leak",
            "what is the exact price of a ticket to mars in 2099?",
            "Supply & Demand: [ext sciq 46] The formation of an amalgam allows metal to react.",
            "FACT_LOOKUP",
            1.5,
            None,
            False,
        ),
        (
            "Social Chat Hijacked by Relation Parser",
            "How are youu",
            "Noted — How is youu.",
            "SOCIAL_CHAT",
            None,
            None,
            False,
        ),
        (
            "Cross-Situation Contamination (Village -> Lost Keys)",
            "lost my keys, what should i do?",
            "Situational Options: 1. Coordinate with neighboring villages for medicine.",
            "SITUATION",
            None,
            {"neighboring villages", "medicine", "doctor"},
            False,
        ),
        (
            "Underspecified Query Leaking PersonaChat",
            "it's not working",
            "just an animal? but it has life too. if you want a tattoo, get one.",
            "CLARIFY",
            None,
            None,
            False,
        ),
        (
            "Valid Ambiguous Disambiguation",
            "jaguar",
            "I see multiple meanings for Jaguar: 1. Jaguar (animal) 2. Jaguar (car brand). Which one do you mean?",
            "CLARIFY",
            None,
            None,
            True,
        ),
        (
            "Valid Short Deductive Answer",
            "Who has the book?",
            "Sam has the book.",
            "FACT_LOOKUP",
            3.5,
            None,
            True,
        ),
        (
            "Unverified Ambiguous Single-Sense Guess",
            "jaguar",
            "Let's look at **Jaguar Animal** in biology.",
            "CLARIFY",
            1.8,
            None,
            False,
        ),
        (
            "Valid Honest Knowledge Gap Admission",
            "is vitiligo life long condition",
            "I don't have a stored fact for that exact question yet in my offline memory.",
            "MEDICAL",
            2.5,
            None,
            True,
        ),
    ]

    tp = fp = tn = fn = 0
    accept_confs: List[float] = []
    reject_confs: List[float] = []

    print("=== Answer Critic & Verifier Benchmark ===")
    for name, q, cand, intent, g_sc, forb, exp_accept in cases:
        rep = critic.evaluate(q, cand, intent=intent, grounding_score=g_sc, forbidden_context_terms=forb)
        pred_accept = rep.verdict == "ACCEPT"
        if exp_accept and pred_accept:
            tp += 1
        elif not exp_accept and pred_accept:
            fp += 1
        elif not exp_accept and not pred_accept:
            tn += 1
        else:
            fn += 1

        (accept_confs if exp_accept else reject_confs).append(rep.overall_confidence)
        ok = pred_accept == exp_accept
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:42s} | verdict={rep.verdict:14s} "
            f"| conf={rep.overall_confidence:.3f} | overlap={rep.subject_overlap:.2f} | contam={rep.contamination_penalty:.2f}"
        )

    total = len(cases)
    acc = 100.0 * (tp + tn) / total
    far = 100.0 * fp / max(1, fp + tn)
    frr = 100.0 * fn / max(1, tp + fn)
    avg_acc_conf = sum(accept_confs) / len(accept_confs)
    avg_rej_conf = sum(reject_confs) / len(reject_confs)

    print("\n--- Summary Metrics ---")
    print(f"Critic Accuracy:           {acc:.1f}% ({tp + tn}/{total})")
    print(f"False Accept Rate (FAR):   {far:.1f}% ({fp}/{fp + tn})")
    print(f"False Reject Rate (FRR):   {frr:.1f}% ({fn}/{tp + fn})")
    print(f"Mean Conf (Valid):         {avg_acc_conf:.3f}")
    print(f"Mean Conf (Contaminated):  {avg_rej_conf:.3f}")
    print(f"Confidence Separation:     {avg_acc_conf - avg_rej_conf:+.3f}")


if __name__ == "__main__":
    run_critic_benchmark()
