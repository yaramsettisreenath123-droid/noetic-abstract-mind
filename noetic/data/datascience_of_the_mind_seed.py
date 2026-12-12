"""
Data Science of the Mind Lab (Boston University) Dataset Integrator.

Loads the locally cached datasets from https://datascienceofthemind.org/datasets.html
(choices13k, CIFAR-10H, Strategic Games, One Million Impressions, Object Memorability,
Analogy Judgments, Human Image Similarity, Psych-101 + real raw samples) into
NoeticMind's SemanticLattice, OfflineDocumentRAG, and WorldStateModel —
100% offline at runtime.
"""

import json
import os
from typing import TYPE_CHECKING, Dict
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_datascience_of_the_mind(mind: "NoeticMind") -> Dict[str, int]:
    """Incorporate Data Science of the Mind datasets into SemanticLattice, RAG, and WorldState."""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    cache_path = os.path.join(data_dir, "datascience_of_the_mind_cache.json")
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

    for ds in bundle.get("datasets", []):
        cid = str(ds["id"])
        name = str(ds["name"])
        domain = str(ds.get("domain", "human_cognition"))
        summary = str(ds.get("summary", ""))
        citation = str(ds.get("citation", ""))
        url = str(ds.get("url", ""))

        is_new = cid not in mind.memory.lattice.nodes
        mind.perceive_concept(
            cid,
            name,
            domain=domain,
            level=AbstractionLevel.SCHEMA,
            properties={
                "aliases": [name.lower(), cid.replace("dsom_", "").replace("_", " ")],
                "citation": citation,
                "url": url,
                "source": "datascienceofthemind.org",
            },
            focus=False,
        )
        if is_new:
            added_concepts += 1

        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document(
                f"dsom_{cid}",
                f"{name} ({citation}): {summary} Source: {url}",
            )
            added_docs += 1

        if hasattr(mind, "world_state"):
            mind.world_state.record_claim(
                f"{name}: {summary}",
                epistemic_type="FACT",
                source=f"Data Science of the Mind Lab ({citation})",
                confidence=0.92,
                category="learned_concepts",
                key=cid,
                domain=domain,
            )

    # Index real raw samples (choices13k, OMI, CIFAR-10H, Psych-101) into RAG & structured graph rules
    from ..ingestion.dataset_graph_adapter import map_choices13k_rows_to_graph
    for sample in bundle.get("raw_samples", []):
        tag = str(sample.get("tag", "sample"))
        preview = sample.get("preview_lines", [])
        if preview and hasattr(mind, "rag_index"):
            chunk_text = " | ".join(str(x) for x in preview[:12])
            mind.rag_index.index_document(f"dsom_raw_{tag}", f"[{tag}] {chunk_text[:800]}")
            added_docs += 1
        if tag == "choices13k_selections" and preview:
            m = map_choices13k_rows_to_graph(mind, preview)
            added_concepts += m.concepts_added
            added_edges += m.edges_added

    # Wire cross-domain bridges into core cognitive hubs
    bridges = [
        ("dsom_choices13k", "hu_loss_aversion", "measures", 0.94),
        ("dsom_choices13k", "math_bayesian_inference", "benchmarks", 0.90),
        ("dsom_strategic_games", "str_game_theory", "empirical_data_for", 0.95),
        ("dsom_omi", "hu_trust_building", "quantifies_impressions_of", 0.91),
        ("dsom_cifar10h", "phil_epistemology", "captures_uncertainty_in", 0.90),
        ("dsom_object_memorability", "bio_neuroplasticity", "relates_to", 0.87),
        ("dsom_analogy_judgments", "dsom_image_similarity", "complements", 0.88),
        ("dsom_psych101", "dsom_choices13k", "aggregates", 0.92),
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
