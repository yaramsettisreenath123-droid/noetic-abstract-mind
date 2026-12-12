"""
Human Understanding, Dialogue, Social Intuition & Alignment Dataset Integrator.

Loads locally cached real samples downloaded from Hugging Face Datasets:
- EmpatheticDialogues (Adapting/empathetic_dialogues_v2)
- OpenAssistant (OpenAssistant/oasst1)
- HellaSwag Commonsense Intuition (Rowan/hellaswag)
- GoEmotions 27-Emotion Pragmatics (google-research-datasets/go_emotions)
- FigQA Figurative Language & Implied Meaning (nightingal3/fig-qa)
- HelpSteer2 Human Preference Alignment (nvidia/HelpSteer2)
- Human Behavior Atlas (HumanBehaviorAtlas/human_behavior_atlas)

Connects all sources into SemanticLattice, OfflineDocumentRAG, and WorldStateModel.
"""

import json
import os
from typing import TYPE_CHECKING, Dict
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_human_intuition_data(mind: "NoeticMind") -> Dict[str, int]:
    """Incorporate human dialogue, intuition, emotion, figurative, and preference datasets into core."""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    cache_path = os.path.join(data_dir, "human_intuition_dialogue_cache.json")
    if not os.path.exists(cache_path):
        return {"concepts": 0, "edges": 0, "rag_documents": 0}

    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
    except (OSError, ValueError):
        return {"concepts": 0, "edges": 0, "rag_documents": 0}

    added_concepts = 0
    added_edges = 0
    added_docs = 0

    for src in bundle.get("sources", []):
        cid = str(src["id"])
        name = str(src["name"])
        domain = str(src.get("domain", "human_cognition"))
        summary = str(src.get("summary", ""))
        url = str(src.get("url", ""))

        is_new = cid not in mind.memory.lattice.nodes
        mind.perceive_concept(
            cid,
            name,
            domain=domain,
            level=AbstractionLevel.SCHEMA,
            properties={
                "aliases": [name.lower(), cid.replace("hi_", "").replace("_", " ")],
                "url": url,
                "source": "huggingface_datasets",
            },
            focus=False,
        )
        if is_new:
            added_concepts += 1

        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document(
                f"hi_meta_{cid}",
                f"{name}: {summary} Source: {url}",
                collection="domain_knowledge",
            )
            added_docs += 1

        if hasattr(mind, "world_state"):
            mind.world_state.record_claim(
                f"{name}: {summary}",
                epistemic_type="FACT",
                source=f"Hugging Face Datasets ({name})",
                confidence=0.92,
                category="learned_concepts",
                key=cid,
                domain=domain,
            )

    # Index compact, high-signal intuition, emotion, figurative, and empathetic examples into RAG
    if hasattr(mind, "rag_index"):
        hs_lines = [
            f"[{s.get('activity', 'situation')}] {s['context']} -> {s['correct_ending']}"
            for s in bundle.get("hellaswag_samples", [])[:25]
            if s.get("context") and s.get("correct_ending")
        ]
        if hs_lines:
            mind.rag_index.index_document(
                "hi_hellaswag_intuition",
                "Commonsense Social & Physical Intuition (HellaSwag):\n" + "\n".join(hs_lines),
                collection="domain_knowledge",
            )
            added_docs += 1

        _blocked_words = ("fuck", "shit", "bitch", "asshole", "damn")
        ge_lines = [
            f"Emotion({', '.join(s.get('emotions', []))}): {s['text']}"
            for s in bundle.get("go_emotions_samples", [])[:40]
            if s.get("text") and not any(bw in s["text"].lower() for bw in _blocked_words)
        ][:25]
        if ge_lines:
            mind.rag_index.index_document(
                "hi_go_emotions_pragmatics",
                "Human Emotion & Tone Signals (GoEmotions):\n" + "\n".join(ge_lines),
                collection="domain_knowledge",
            )
            added_docs += 1

        fig_lines = [
            f"Figurative: {s['phrase']} => Implied meaning: {s['meaning']}"
            for s in bundle.get("fig_qa_samples", [])[:30]
            if s.get("phrase") and s.get("meaning")
        ]
        if fig_lines:
            mind.rag_index.index_document(
                "hi_fig_qa_metaphor",
                "Figurative Language & Human Intuition (FigQA):\n" + "\n".join(fig_lines),
                collection="domain_knowledge",
            )
            added_docs += 1

        ed_lines = [
            f"[{s.get('emotion', 'empathy')}] User: {s['prompt']} | Empathetic Reply: {s['reply']}"
            for s in bundle.get("empathetic_samples", [])[:25]
            if s.get("prompt") and s.get("reply")
        ]
        if ed_lines:
            mind.rag_index.index_document(
                "hi_empathetic_dialogues_turns",
                "Empathetic Human Dialogue (EmpatheticDialogues):\n" + "\n".join(ed_lines),
                collection="episodic_chat",
            )
            added_docs += 1

    # Wire cross-domain bridges into core human-understanding & cognitive hubs
    bridges = [
        ("hi_empathetic_dialogues", "hu_empathy", "trains_response_for", 0.95),
        ("hi_oasst1", "hu_trust_building", "models_helpful_dialogue_for", 0.92),
        ("hi_hellaswag", "dsom_analogy_judgments", "benchmarks_commonsense_with", 0.91),
        ("hi_go_emotions", "hu_empathy", "granulates_affect_for", 0.94),
        ("hi_fig_qa", "hu_conflict_resolution", "decodes_implied_intent_for", 0.90),
        ("hi_helpsteer2", "hu_trust_building", "aligns_tone_for", 0.93),
        ("hi_human_behavior_atlas", "dsom_choices13k", "complements_multimodal", 0.92),
    ]
    for src_id, dst_id, rel, weight in bridges:
        if src_id in mind.memory.lattice.nodes and dst_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(src_id, [])
            if not any(e.target == dst_id and e.relation == rel for e in existing):
                mind.link(src_id, dst_id, rel, weight=weight)
                added_edges += 1

    return {
        "concepts": added_concepts,
        "edges": added_edges,
        "rag_documents": added_docs,
    }
