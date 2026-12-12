"""
Retrieval, Ranking & Intent Benchmark Suite for Noetic Mind.

Computes:
  - Top-1 Accuracy & Top-5 Recall
  - Precision@5, Precision@10
  - MRR (Mean Reciprocal Rank) & CA-MRR (Conversation-Aware MRR)
  - NDCG@5 & NDCG@10 (graded relevance 0..3)
  - Social Intent Accuracy, Keyword Hijack Rate, Contamination Rate
  - Clarification Rate & Conversation Continuity

Run:
    python -B benchmark_retrieval.py
"""

import json
import math
import os
from typing import Any, Dict, List, Tuple

from noetic.core import NoeticMind


def _dcg(relevances: List[int]) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def _ndcg_at_k(relevances: List[int], ideal_relevances: List[int], k: int) -> float:
    actual = _dcg(relevances[:k])
    ideal = _dcg(sorted(ideal_relevances, reverse=True)[:k])
    return (actual / ideal) if ideal > 0 else 0.0


def run_benchmark() -> Dict[str, Any]:
    mind = NoeticMind.create_preloaded(name="BenchmarkMind")

    # 1. Social Conversation (must NOT hijack into knowledge/concept lectures)
    social_cases = [
        ("how are you", ["doing well", "thinking clearly", "listening"], ["dna", "noun", "rule ", "wikipedia"]),
        ("How are youu", ["doing well", "thinking clearly"], ["noted —", "dna", "rule "]),
        ("hey man", ["benchmarkmind", "mind", "listening"], ["noted —", "dna", "wikipedia"]),
        ("what have you been working on", ["conversational routing", "concepts", "working"], ["noun", "grammar", "dna"]),
        ("do think u moving further", ["graph traversal", "improved", "retrieval"], ["dna", "wikipedia"]),
    ]

    # 2. Ranked Graph Retrieval Cases with Graded Relevance (3=exact, 2=strong/same-domain, 1=related)
    # (query, primary_substring, {substring: grade})
    ranked_cases: List[Tuple[str, str, Dict[str, int]]] = [
        (
            "how does blood circulation work",
            "vascular circulatory system",
            {"vascular circulatory system": 3, "heart": 2, "blood": 2, "human immune": 1, "homeostasis": 1},
        ),
        (
            "prove how chronic stress leads to mental fatigue",
            "chronic psychological stress",
            {"chronic psychological stress": 3, "mental fatigue & sleep deprivation": 2, "burnout": 1, "decision fatigue": 1},
        ),
        (
            "what is supply and demand",
            "supply, demand & price signals",
            {"supply, demand & price signals": 3, "resilient supply chain": 2, "global supply chain": 2, "economics": 1},
        ),
        (
            "what is a river delta",
            "watershed river basin",
            {"watershed river basin": 3, "branching resource": 2, "river": 1},
        ),
        (
            "how does selective attention work",
            "selective attention",
            {"selective attention": 3, "working memory": 2, "focus": 2, "listening": 1},
        ),
        (
            "explain feedback loops in homeostasis",
            "physiological homeostasis",
            {"physiological homeostasis": 3, "pid feedback control loop": 2, "endocrine homeostasis": 2, "outcome-feedback": 1},
        ),
    ]

    # 3. Keyword Hijack & Contamination Stress Cases
    hijack_cases = [
        ("what is code red in army", ["dna genetic code", "syntaxerror", "code execution"]),
        ("is vitiligo life long condition", ["delayed gratification", "long-term planning", "rule h_"]),
        ("apple phone battery issue", ["malus", "orchard", "pie recipe"]),
        ("python snake length", ["syntaxerror", "def ", "interpreter", "b-tree"]),
        ("who is bear grylls", ["grizzly", "hibernation", "ursus"]),
        ("what is the exact price of a ticket to mars in 2099?", ["supply, demand", "amalgam", "homeostasis"]),
        ("then use internet find answer", ["then has", "dna genetic code"]),
    ]

    # 4. Underspecified / Ambiguous Clarification Cases
    clarify_cases = [
        ("what should i do?", ["missing context", "clarify", "specific", "mean"]),
        ("it's not working", ["more detail", "failing", "specific", "mean"]),
        ("how do i fix it?", ["more detail", "failing", "specific", "mean"]),
        ("python", ["mean", "programming", "snake", "which", "clarify", "don't have"]),
        ("apple", ["mean", "company", "fruit", "which", "clarify", "don't have"]),
        ("jaguar", ["mean", "animal", "car", "which", "clarify", "don't have"]),
    ]

    # 5. Conversation-Aware MRR (CA-MRR) & Continuity
    ca_rr_scores: List[float] = []
    continuity_results: List[Tuple[str, bool]] = []

    m_ca = NoeticMind.create_preloaded(name="CAMind")
    m_ca.converse("tell me about chronic psychological stress")
    r_ca1 = m_ca.converse("what does it inhibit?")
    ca_rr_scores.append(1.0 if ("focus" in r_ca1.lower() or "attention" in r_ca1.lower()) else 0.0)

    m_ca.converse("my keys are in the red backpack")
    m_ca.converse("actually i moved them to the blue one")
    r_keys = m_ca.converse("where are my keys?")
    ok_keys = "blue backpack" in r_keys.lower()
    continuity_results.append(("keys -> blue backpack", ok_keys))
    ca_rr_scores.append(1.0 if ok_keys else 0.0)

    m_ca.converse("dentist moved from tuesday to thursday")
    r_dent = m_ca.converse("when is my dentist?")
    ok_dent = "thursday" in r_dent.lower()
    continuity_results.append(("dentist -> thursday", ok_dent))
    ca_rr_scores.append(1.0 if ok_dent else 0.0)

    m_ca.converse("John reports to Manager A. Manager A reports to Director X.")
    m_ca.converse("John needs approval for a budget request.")
    r_john = m_ca.converse("What should John do?")
    ok_john = "manager a" in r_john.lower()
    continuity_results.append(("John -> Manager A", ok_john))
    ca_rr_scores.append(1.0 if ok_john else 0.0)

    # Evaluate Social
    social_pass = 0
    contaminated = 0
    total_queries = 0
    for q, good_kws, bad_kws in social_cases:
        total_queries += 1
        ans = mind.converse(q).lower()
        if any(k in ans for k in good_kws) and not any(b in ans for b in bad_kws):
            social_pass += 1
        if any(b in ans for b in bad_kws):
            contaminated += 1

    # Evaluate Ranked Graph IR Metrics
    top1_pass = 0
    top5_pass = 0
    p5_list: List[float] = []
    p10_list: List[float] = []
    rr_list: List[float] = []
    ndcg5_list: List[float] = []
    ndcg10_list: List[float] = []
    ranking_diagnostics: List[str] = []

    for q, primary_sub, grade_map in ranked_cases:
        hits = mind.language.ground_concepts(q, max_hits=10)
        labels = [n.label.lower() for n, _ in hits]
        trace = getattr(mind.language, "last_retrieval_trace", {})
        cand_scores = trace.get("candidates", [(n.label, round(sc, 3)) for n, sc in hits[:5]])

        # Top-1 & Top-5
        is_top1 = bool(labels and primary_sub in labels[0])
        is_top5 = any(primary_sub in lbl for lbl in labels[:5])
        if is_top1:
            top1_pass += 1
        if is_top5:
            top5_pass += 1

        # Reciprocal Rank of primary match
        rr = 0.0
        for idx, lbl in enumerate(labels, 1):
            if primary_sub in lbl:
                rr = 1.0 / idx
                break
        rr_list.append(rr)

        # Graded relevance per retrieved item
        rels: List[int] = []
        for lbl in labels:
            best_g = 0
            for sub, g in grade_map.items():
                if sub in lbl and g > best_g:
                    best_g = g
            rels.append(best_g)

        p5_list.append(sum(1 for r in rels[:5] if r > 0) / 5.0)
        p10_list.append(sum(1 for r in rels[:10] if r > 0) / 10.0)
        ideal = list(grade_map.values())
        ndcg5_q = _ndcg_at_k(rels, ideal, 5)
        ndcg5_list.append(ndcg5_q)
        ndcg10_list.append(_ndcg_at_k(rels, ideal, 10))

        status = "TOP1" if is_top1 else ("TOP5" if is_top5 else "MISS")
        cand_lines = ", ".join(
            f"{lbl} ({sc}, g={rels[i] if i < len(rels) else 0})"
            for i, (lbl, sc) in enumerate(cand_scores[:5])
        )
        ranking_diagnostics.append(
            f"  [{status} | RR={rr:.2f} | NDCG@5={ndcg5_q:.2f}] {q!r} (expected={primary_sub!r})\n"
            f"     Candidates: {cand_lines or 'NONE'}"
        )

    # Evaluate Keyword Hijack & Contamination
    hijacks = 0
    for q, forbidden in hijack_cases:
        total_queries += 1
        ans = mind.converse(q).lower()
        if any(f in ans for f in forbidden):
            hijacks += 1
            contaminated += 1

    # Evaluate Clarification
    clarify_pass = 0
    clarify_diagnostics: List[str] = []
    for q, expected_kws in clarify_cases:
        total_queries += 1
        ans_raw = mind.converse(q)
        ans = ans_raw.lower()
        ok = any(k in ans for k in expected_kws)
        if ok:
            clarify_pass += 1
        clarify_diagnostics.append(
            f"  [{'PASS' if ok else 'FAIL'}] {q!r} -> {ans_raw.splitlines()[0][:95]!r}"
        )

    n_ranked = len(ranked_cases)
    cont_pass = sum(1 for _, ok in continuity_results if ok)
    coverage_at_5 = round(100.0 * top5_pass / n_ranked, 1)
    critic_rescues = sum(
        1 for q, primary_sub, _ in ranked_cases
        if (mind.language.ground_concepts(q, max_hits=5) and mind.language.last_retrieval_trace.get("critic_rescue")
            and primary_sub in (mind.language.last_retrieval_trace.get("selected") or "").lower())
    )
    metrics = {
        "top1_accuracy": round(100.0 * top1_pass / n_ranked, 1),
        "top5_recall": round(100.0 * top5_pass / n_ranked, 1),
        "coverage_at_5": coverage_at_5,
        "precision_at_5": round(sum(p5_list) / n_ranked, 3),
        "precision_at_10": round(sum(p10_list) / n_ranked, 3),
        "mrr": round(sum(rr_list) / n_ranked, 3),
        "ca_mrr": round(sum(ca_rr_scores) / len(ca_rr_scores), 3),
        "ndcg_at_5": round(sum(ndcg5_list) / n_ranked, 3),
        "ndcg_at_10": round(sum(ndcg10_list) / n_ranked, 3),
        "critic_rescues": critic_rescues,
        "social_intent_accuracy": round(100.0 * social_pass / len(social_cases), 1),
        "keyword_hijack_rate": round(100.0 * hijacks / len(hijack_cases), 1),
        "contamination_rate": round(100.0 * contaminated / total_queries, 1),
        "clarification_rate": round(100.0 * clarify_pass / len(clarify_cases), 1),
        "continuity_resolution": round(100.0 * cont_pass / len(continuity_results), 1),
    }

    print("=== Noetic Retrieval & Ranking Benchmark ===")
    print(f"Top-1 Accuracy (Graph):    {metrics['top1_accuracy']}% ({top1_pass}/{n_ranked})")
    print(f"Top-5 Recall / Coverage@5: {metrics['top5_recall']}% ({top5_pass}/{n_ranked})")
    print(f"Precision@5:               {metrics['precision_at_5']:.3f}")
    print(f"Precision@10:              {metrics['precision_at_10']:.3f}")
    print(f"MRR:                       {metrics['mrr']:.3f}")
    print(f"Conversation-Aware MRR:    {metrics['ca_mrr']:.3f}")
    print(f"NDCG@5:                    {metrics['ndcg_at_5']:.3f}")
    print(f"NDCG@10:                   {metrics['ndcg_at_10']:.3f}")
    print(f"Critic Rescues:            {metrics['critic_rescues']}")
    print(f"Social Intent Accuracy:    {metrics['social_intent_accuracy']}% ({social_pass}/{len(social_cases)})")
    print(f"Keyword Hijack Rate:       {metrics['keyword_hijack_rate']}% ({hijacks}/{len(hijack_cases)})")
    print(f"Contamination Rate:        {metrics['contamination_rate']}% ({contaminated}/{total_queries})")
    print(f"Clarification Rate:        {metrics['clarification_rate']}% ({clarify_pass}/{len(clarify_cases)})")
    print(f"Conversation Continuity:   {metrics['continuity_resolution']}% ({cont_pass}/{len(continuity_results)})")

    print("\n--- Retrieval Ranking Diagnostics ---")
    for line in ranking_diagnostics:
        print(line)

    print("\n--- Clarification Diagnostics ---")
    for line in clarify_diagnostics:
        print(line)

    hist_path = os.path.join(os.path.dirname(__file__), "benchmark_retrieval_history.json")
    prev = None
    if os.path.exists(hist_path):
        try:
            with open(hist_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            if history:
                prev = history[-1]
        except Exception:
            history = []
    else:
        history = []

    if prev:
        print("\n--- Delta vs Previous Run ---")
        for k, v in metrics.items():
            if k in prev:
                diff = round(v - prev[k], 3)
                sign = "+" if diff > 0 else ""
                print(f"  {k}: {prev[k]} -> {v} ({sign}{diff})")

    history.append(metrics)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history[-20:], f, indent=2)

    return metrics


if __name__ == "__main__":
    run_benchmark()
