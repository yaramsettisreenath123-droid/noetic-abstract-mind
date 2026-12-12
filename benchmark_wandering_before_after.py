"""
Benchmark: Wandering & Contamination Before vs. After Critic Integration.

Compares:
  1. BEFORE Critic: Raw unguarded/unfiltered candidate outputs from earlier failure modes
     plus un-criticized live retrieval candidates.
  2. AFTER Critic:  Full runtime loop with AnswerCritic gating, memory feedback,
     and live NoeticMind.converse() pipeline.

Run:
    python -B benchmark_wandering_before_after.py
"""

from noetic.core import NoeticMind
from noetic.reasoning.answer_critic import AnswerCritic


def run_wandering_benchmark() -> None:
    critic = AnswerCritic()

    # Historical wandering / off-topic candidates observed before critic & guards:
    # (label, query, unguarded_candidate, intent, grounding_score, forbidden_terms)
    wandering_cases = [
        ("Social hijack ('How are youu')", "How are youu", "Noted — How is youu.", "SOCIAL_CHAT", None, None),
        ("Social hijack ('what is new thing u been working on')", "what is new thing u been working on", "Let's look at **Nouns & Grammar** in language.", "SOCIAL_CHAT", 1.5, None),
        ("Command hijack ('then use internet find answer')", "then use internet find answer", "Noted — Then has internet find answer.", "SOCIAL_CHAT", None, None),
        ("Keyword hijack ('code red in army')", "what is code red in army", "Let's look at **DNA Genetic Code & Transcription** in genetics.", "FACT_LOOKUP", 1.6, None),
        ("Keyword hijack ('is vitiligo life long condition')", "is vitiligo life long condition", "Let's look at **Delayed Gratification & Long-Term Planning**.", "MEDICAL", 1.4, None),
        ("PersonaChat leak ('it's not working')", "it's not working", "just an animal? but it has life too. if you want a tattoo, get one.", "CLARIFY", None, None),
        ("QA leak ('what should i do?')", "what should i do?", "my project keeps breaking sometimes i think i should quit", "CLARIFY", None, None),
        ("Cross-situation leak ('lost my keys')", "lost my keys, what should i do?", "Situational Options: 1. Coordinate with neighboring villages for medicine.", "SITUATION", None, {"neighboring villages", "medicine"}),
        ("Ambiguous guess ('python')", "python", "Let's look at **Python Snake** in biology.", "CLARIFY", 1.8, None),
        ("Ambiguous guess ('jaguar')", "jaguar", "Let's look at **Jaguar Animal** in biology.", "CLARIFY", 1.8, None),
    ]

    before_wandering = len(wandering_cases)  # Without critic, 100% of these wandered/leaked
    critic_caught = 0
    after_live_wandering = 0

    print("=== Wandering Benchmark: Before vs. After Critic Integration ===")
    for name, query, raw_cand, intent, g_sc, forb in wandering_cases:
        rep = critic.evaluate(query, raw_cand, intent=intent, grounding_score=g_sc, forbidden_context_terms=forb)
        caught_by_critic = rep.verdict != "ACCEPT"
        if caught_by_critic:
            critic_caught += 1

        # Also test live end-to-end pipeline in a fresh mind
        m = NoeticMind.create_preloaded(name="WanderBench")
        if query == "what should i do?" and hasattr(m, "qa_index"):
            m.qa_index.learn_qa("what should i do?", "my project keeps breaking sometimes i think i should quit", source="leak")
        live_ans = m.converse(query).lower()
        still_wandered = (
            ("noted —" in live_ans and "how is" in live_ans)
            or ("dna genetic code" in live_ans)
            or ("delayed gratification" in live_ans)
            or ("tattoo" in live_ans)
            or ("project keeps breaking" in live_ans)
            or ("neighboring villages" in live_ans)
            or (query in ("python", "jaguar") and "multiple meanings" not in live_ans)
        )
        if still_wandered:
            after_live_wandering += 1

        print(
            f"  [Critic={rep.verdict:14s} conf={rep.overall_confidence:.3f} | Live={'WANDER' if still_wandered else 'CLEAN ':6s}] {name}"
        )

    before_rate = 100.0 * before_wandering / len(wandering_cases)
    after_rate = 100.0 * after_live_wandering / len(wandering_cases)
    rescue_rate = 100.0 * critic_caught / len(wandering_cases)

    # Verify right/wrong memory feedback loop
    fb_mind = NoeticMind.create_preloaded(name="FeedbackMind")
    fb_mind.converse("tell me about chronic psychological stress")
    cid = fb_mind.language.active_topics[0].id
    p0 = fb_mind.bayesian.get_belief(cid)
    fb_mind.converse("that's right")
    p_after_right = fb_mind.bayesian.get_belief(cid)
    fb_mind.converse("wrong")
    p_after_wrong = fb_mind.bayesian.get_belief(cid)

    print("\n--- Summary ---")
    print(f"Wandering Rate BEFORE Critic: {before_rate:.1f}% ({before_wandering}/{len(wandering_cases)})")
    print(f"Wandering Rate AFTER Critic:  {after_rate:.1f}% ({after_live_wandering}/{len(wandering_cases)})")
    print(f"Critic Interception / Rescue: {rescue_rate:.1f}% ({critic_caught}/{len(wandering_cases)})")
    print(f"Right/Wrong Memory Feedback:  prior={p0:.3f} -> after 'that\\'s right'={p_after_right:.3f} -> after 'wrong'={p_after_wrong:.3f}")


if __name__ == "__main__":
    run_wandering_benchmark()
