"""
Software Architecture & Full-Stack Code Patterns Dataset Integrator.

Loads locally cached real Python & Software Engineering examples downloaded from Hugging Face:
- iamtarun/python_code_instructions_18k_alpaca
- Vezora/Tested-143k-Python-Alpaca
- sahil2801/CodeAlpaca-20k

Connects all sources into SemanticLattice, OfflineDocumentRAG, and WorldStateModel.
"""

import json
import os
from typing import TYPE_CHECKING, Dict
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_app_architecture_data(mind: "NoeticMind") -> Dict[str, int]:
    """Incorporate Hugging Face Python & architecture instruction datasets into core."""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    cache_path = os.path.join(data_dir, "app_architecture_cache.json")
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
        domain = str(src.get("domain", "software_engineering"))
        summary = str(src.get("summary", ""))
        url = str(src.get("url", ""))

        is_new = cid not in mind.memory.lattice.nodes
        mind.perceive_concept(
            cid,
            name,
            domain=domain,
            level=AbstractionLevel.SCHEMA,
            properties={
                "aliases": [name.lower(), cid.replace("arch_", "").replace("_", " ")],
                "url": url,
                "source": "huggingface_datasets",
            },
            focus=False,
        )
        if is_new:
            added_concepts += 1

        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document(
                f"arch_meta_{cid}",
                f"{name}: {summary} Source: {url}",
                collection="code_snippets",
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

    samples = bundle.get("samples", [])
    if samples and hasattr(mind, "rag_index"):
        batch_lines = []
        for idx, s in enumerate(samples[:60], 1):
            inst = str(s.get("instruction", "")).strip()
            code = str(s.get("code", "")).strip()
            if inst and code:
                batch_lines.append(f"Task: {inst}\nCode:\n{code[:420]}")
            if len(batch_lines) >= 10 or idx == len(samples[:60]):
                if batch_lines:
                    mind.rag_index.index_document(
                        f"arch_samples_batch_{idx}",
                        "\n---\n".join(batch_lines),
                        collection="code_snippets",
                    )
                    added_docs += 1
                    batch_lines = []

    bridges = [
        ("arch_python_alpaca_18k", "code_unit_testing", "supplies_patterns_for", 0.92),
        ("arch_tested_python_143k", "code_unit_testing", "verifies_solutions_for", 0.94),
        ("arch_code_alpaca_20k", "swe_bench_lite", "complements_architecture_for", 0.90),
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
