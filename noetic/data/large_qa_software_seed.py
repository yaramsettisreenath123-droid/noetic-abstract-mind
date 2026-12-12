"""
15K+ Unique Human Q&A and Software-Building Corpus Integrator.

Wires `human_qa_10k_cache.json` and `software_building_1k_cache.json` into
SemanticLattice, OfflineDocumentRAG, and WorldStateModel without slowing startup.
"""

import json
import os
from typing import TYPE_CHECKING, Dict
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_large_qa_and_software(mind: "NoeticMind") -> Dict[str, int]:
    """Register the 15K+ unique human Q&A and software-building corpora into core."""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    qa_path = os.path.join(data_dir, "human_qa_10k_cache.json")
    world_qa_path = os.path.join(data_dir, "world_everything_qa_cache.json")
    sw_path = os.path.join(data_dir, "software_building_1k_cache.json")

    qa_count = 0
    world_qa_count = 0
    sw_items = []
    if os.path.exists(qa_path):
        try:
            with open(qa_path, "r", encoding="utf-8") as f:
                qa_count = len(json.load(f))
        except (OSError, ValueError):
            qa_count = 0
    if os.path.exists(world_qa_path):
        try:
            with open(world_qa_path, "r", encoding="utf-8") as f:
                world_qa_count = len(json.load(f))
        except (OSError, ValueError):
            world_qa_count = 0
    if os.path.exists(sw_path):
        try:
            with open(sw_path, "r", encoding="utf-8") as f:
                sw_items = json.load(f)
        except (OSError, ValueError):
            sw_items = []

    if qa_count == 0 and world_qa_count == 0 and not sw_items:
        return {"concepts": 0, "edges": 0, "rag_documents": 0}

    added_concepts = 0
    added_edges = 0
    added_docs = 0

    specs = [
        (
            "qa_15k_human_knowledge",
            f"Human Q&A Corpus ({qa_count} Unique Pairs)",
            "human_cognition",
            f"Deduplicated {qa_count} unique human questions and answers across SciQ, SQuAD, CommonsenseQA, and EmpatheticDialogues.",
            "hu_empathy",
            "expands_human_understanding",
        ),
        (
            "sw_app_building_corpus",
            f"Software Building Corpus ({len(sw_items)} Unique Tasks)",
            "software_engineering",
            f"Deduplicated {len(sw_items)} unique Python and software-building specifications and implementations.",
            "code_unit_testing",
            "supplies_code_knowledge_for",
        ),
    ]
    if world_qa_count > 0:
        specs.append(
            (
                "world_everything_corpus",
                f"World Encyclopedia & Commonsense Corpus ({world_qa_count} Unique Pairs)",
                "general_knowledge",
                f"Deduplicated {world_qa_count} unique facts and Q&As across history, geography, science, arts, technology, and commonsense (SQuAD, CommonsenseQA, OpenBookQA, BoolQ).",
                "qa_15k_human_knowledge",
                "expands_world_knowledge",
            )
        )
    for cid, label, domain, summary, target_id, rel in specs:
        if cid not in mind.memory.lattice.nodes:
            added_concepts += 1
        mind.perceive_concept(
            cid,
            label,
            domain=domain,
            level=AbstractionLevel.SCHEMA,
            properties={"aliases": [label.lower(), cid.replace("_", " ")], "source": "huggingface_dedup"},
            focus=False,
        )
        if target_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(cid, [])
            if not any(e.target == target_id and e.relation == rel for e in existing):
                mind.link(cid, target_id, rel, weight=0.92)
                added_edges += 1
        if hasattr(mind, "world_state"):
            mind.world_state.record_claim(
                summary,
                epistemic_type="FACT",
                source="Hugging Face Deduplicated Corpus",
                confidence=0.93,
                category="learned_concepts",
                key=cid,
                domain=domain,
            )

    if sw_items and hasattr(mind, "rag_index"):
        batch = []
        for i, item in enumerate(sw_items[:150], 1):
            batch.append(f"Task: {item['instruction']}\nCode:\n{item['code'][:320]}")
            if len(batch) >= 15 or i == min(150, len(sw_items)):
                mind.rag_index.index_document(
                    f"sw_building_batch_{i}",
                    "\n---\n".join(batch),
                    collection="code_snippets",
                )
                added_docs += 1
                batch = []

    return {"concepts": added_concepts, "edges": added_edges, "rag_documents": added_docs}
