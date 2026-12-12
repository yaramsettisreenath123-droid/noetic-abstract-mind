"""
SWE-bench Software Engineering Dataset Integrator.

Loads the locally cached SWE-bench dataset variants and 100 real-world
GitHub issue + patch instances (from https://www.swebench.com/SWE-bench/guides/datasets/
and SWE-bench/SWE-bench_Lite) into NoeticMind's SemanticLattice,
OfflineDocumentRAG, and WorldStateModel — 100% offline at runtime.
"""

import json
import os
import re
from typing import TYPE_CHECKING, Dict
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_swebench_data(mind: "NoeticMind") -> Dict[str, int]:
    """Incorporate SWE-bench software engineering benchmarks & real issues into core."""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    cache_path = os.path.join(data_dir, "swebench_cache.json")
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

    # 1. SWE-bench benchmark family nodes
    for var in bundle.get("variants", []):
        cid = str(var["id"])
        name = str(var["name"])
        size = str(var.get("size", ""))
        summary = str(var.get("summary", ""))
        is_new = cid not in mind.memory.lattice.nodes
        mind.perceive_concept(
            cid,
            name,
            domain="software_engineering",
            level=AbstractionLevel.SCHEMA,
            properties={
                "aliases": [name.lower(), cid.replace("_", " "), "swe-bench", "swebench"],
                "size": size,
                "source": "swebench.com",
            },
            focus=False,
        )
        if is_new:
            added_concepts += 1
        if hasattr(mind, "rag_index"):
            mind.rag_index.index_document(f"swebench_{cid}", f"{name} ({size}): {summary}")
            added_docs += 1
        if hasattr(mind, "world_state"):
            mind.world_state.record_claim(
                f"{name} ({size}): {summary}",
                epistemic_type="FACT",
                source="SWE-bench Datasets Guide (swebench.com)",
                confidence=0.95,
                category="learned_concepts",
                key=cid,
                domain="software_engineering",
            )

    # 2. Repository nodes & real software bug-fix instances
    for repo_name, count in bundle.get("repos", {}).items():
        rslug = re.sub(r"[^a-z0-9]+", "_", repo_name.lower()).strip("_")
        rcid = f"swe_repo_{rslug}"
        is_new = rcid not in mind.memory.lattice.nodes
        mind.perceive_concept(
            rcid,
            f"Repository: {repo_name}",
            domain="software_engineering",
            level=AbstractionLevel.CATEGORICAL,
            properties={
                "aliases": [repo_name.lower(), repo_name.split("/")[-1].lower()],
                "instance_count": count,
            },
            focus=False,
        )
        if is_new:
            added_concepts += 1
        if "swe_bench_lite" in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get("swe_bench_lite", [])
            if not any(e.target == rcid and e.relation == "evaluates" for e in existing):
                mind.link("swe_bench_lite", rcid, "evaluates", weight=0.9)
                added_edges += 1

    for inst in bundle.get("instances", []):
        iid = str(inst.get("instance_id", "")).strip()
        repo = str(inst.get("repo", "")).strip()
        prob = str(inst.get("problem_statement", "")).strip()
        patch = str(inst.get("patch_preview", "")).strip()
        if iid and prob and hasattr(mind, "rag_index"):
            mind.rag_index.index_document(
                f"swebench_inst_{iid}",
                f"[SWE-bench {repo} | {iid}] Issue: {prob[:320]} | Patch: {patch[:200]}",
            )
            added_docs += 1

    # Map real SWE-bench rows into structured BugPattern -> Module -> Repo graph nodes & edges
    from ..ingestion.dataset_graph_adapter import map_swebench_instances_to_graph
    swe_metrics = map_swebench_instances_to_graph(mind, bundle.get("instances", []), max_instances=30)
    added_concepts += swe_metrics.concepts_added
    added_edges += swe_metrics.edges_added

    # 3. Wire to core software/AST/testing concepts
    bridges = [
        ("swe_bench_full", "code_unit_testing", "verifies_via", 0.94),
        ("swe_bench_lite", "cs_ast_parsing", "analyzes_code_with", 0.91),
        ("swe_bench_verified", "jrv_diagnostics", "analogous_to", 0.87),
        ("swe_bench_multilingual", "cs_compiler", "spans", 0.90),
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
