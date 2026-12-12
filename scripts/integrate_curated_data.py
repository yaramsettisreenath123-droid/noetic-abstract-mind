"""
Integrate curated offline Tier 1/2/3 datasets into NoeticMind's persistent
SemanticLattice, WorldState, OfflineDocumentRAG, and LargeScaleExperienceMemory.
100% offline, zero external LLMs or APIs.
"""

import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from noetic.core import NoeticMind


DATASETS = [
    ("world_everything_qa_cache.json", "wikipedia", "world_knowledge", 2500, True, 4000),
    ("human_qa_10k_cache.json", "openstax", "science", 2500, True, 4000),
    ("software_building_1k_cache.json", "curated", "coding", 500, True, 1500),
    ("nani_rules_100.json", "curated", "reasoning", 500, False, 0),
    ("nani_50k_reasoning_cache.json", "curated", "reasoning", 0, False, 0),
    ("nani_100k_extra_cache.json", "curated", "reasoning", 0, False, 0),
]


def main() -> None:
    db_path = os.path.join(ROOT_DIR, "noetic_memory.db")
    data_dir = os.path.join(ROOT_DIR, "noetic", "data")

    t0 = time.time()
    mind = NoeticMind(db_path=db_path, auto_seed=True, auto_persist=True)
    before = {
        "concepts": len(mind.memory.lattice.nodes),
        "synapses": sum(len(v) for v in mind.memory.lattice.out_edges.values()),
        "rag_documents": len(getattr(mind.rag_index, "documents", [])),
        "experiences": mind.experience_store.stats().get("total_experiences", 0),
    }
    print("BEFORE:", before)

    for filename, tier, domain, max_edges, idx_rag, max_rag in DATASETS:
        fpath = os.path.join(data_dir, filename)
        if not os.path.exists(fpath):
            print(f"SKIP (not found): {filename}")
            continue
        dt0 = time.time()
        rep = mind.ingest_curated_knowledge(
            fpath,
            source_tier=tier,
            default_domain=domain,
            max_graph_edges=max_edges,
            index_rag=idx_rag,
            max_rag_docs=max_rag,
        )
        print(
            f"[{filename}] seen={rep['records_seen']} nodes+={rep['nodes_added']} "
            f"edges+={rep['edges_added']} dup={rep['duplicates_skipped']} "
            f"contradictions={len(rep['contradictions_flagged'])} ({time.time() - dt0:.2f}s)"
        )

    patterns = mind.experience_store.consolidate_patterns()
    if hasattr(mind, "rag_index") and hasattr(mind.rag_index, "save_to_store"):
        mind.rag_index.save_to_store()
    if getattr(mind, "store", None) is not None:
        mind.store.save_mind(mind)

    after = {
        "concepts": len(mind.memory.lattice.nodes),
        "synapses": sum(len(v) for v in mind.memory.lattice.out_edges.values()),
        "rag_documents": len(getattr(mind.rag_index, "documents", [])),
        "experiences": mind.experience_store.stats().get("total_experiences", 0),
        "consolidated_patterns": len(patterns),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print("AFTER:", after)
    mind.experience_store.close()


if __name__ == "__main__":
    main()
