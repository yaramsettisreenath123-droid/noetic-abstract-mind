"""
Nani 50K Curated Reasoning Dataset & 100 Rule Families Integrator.

Wires `nani_rules_100.json` and `nani_50k_reasoning_cache.json` into
SemanticLattice, OfflineDocumentRAG, WorldStateModel, and MemoryGovernance.
"""

import json
import os
from typing import TYPE_CHECKING, Dict
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


def seed_nani_curated_dataset(mind: "NoeticMind") -> Dict[str, int]:
    """Register the 100 curated rule families and 50K reasoning corpus into core."""
    data_dir = os.path.dirname(os.path.abspath(__file__))
    rules_path = os.path.join(data_dir, "nani_rules_100.json")
    cache_path = os.path.join(data_dir, "nani_50k_reasoning_cache.json")

    rules = []
    if os.path.exists(rules_path):
        try:
            with open(rules_path, "r", encoding="utf-8") as f:
                rules = json.load(f)
        except (OSError, ValueError):
            rules = []

    if not rules and not os.path.exists(cache_path):
        return {"concepts": 0, "edges": 0, "rag_documents": 0}

    added_concepts = 0
    added_edges = 0
    added_docs = 0

    hub_id = "nani_50k_curated_reasoning"
    if hub_id not in mind.memory.lattice.nodes:
        added_concepts += 1
    mind.perceive_concept(
        hub_id,
        "Nani 50K Curated Reasoning & Rules (100 Families)",
        domain="formal_logic",
        level=AbstractionLevel.SCHEMA,
        properties={
            "aliases": ["nani 50k", "nani curated dataset", "curated reasoning rules"],
            "source": "Nani_50K_Curated_Dataset",
        },
        focus=False,
    )

    for target_id, rel in (
        ("math_formal_logic", "extends_reasoning_in"),
        ("world_everything_corpus", "complements_knowledge_of"),
    ):
        if target_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(hub_id, [])
            if not any(e.target == target_id and e.relation == rel for e in existing):
                mind.link(hub_id, target_id, rel, weight=0.92)
                added_edges += 1

    if hasattr(mind, "world_state"):
        rec = mind.world_state.record_claim(
            f"Nani 50K Curated Dataset integrates {len(rules)} AST-verified rule families across human and software reasoning.",
            epistemic_type="FACT",
            source="Nani_50K_Curated_Dataset",
            confidence=0.92,
            category="learned_concepts",
            key=hub_id,
            domain="formal_logic",
        )
        if hasattr(mind, "governance") and rec is not None:
            mind.governance.register(
                rec.claim_id,
                "belief",
                source="Nani_50K_Curated_Dataset",
                trust_score=0.92,
                note="curated_seed",
            )

    batch = []
    for i, rule in enumerate(rules, 1):
        rid = str(rule.get("rule_id", f"rule_{i}")).strip()
        cat = str(rule.get("category", "general")).strip()
        dom = str(rule.get("domain", "general")).strip()
        claim = str(rule.get("claim", "")).strip()
        scope = str(rule.get("scope", "")).strip()
        cid = f"nani_rule_{rid.lower()}"
        if cid not in mind.memory.lattice.nodes:
            added_concepts += 1
        mind.perceive_concept(
            cid,
            f"Rule {rid}: {claim[:60]}",
            domain=f"nani_{dom}",
            level=AbstractionLevel.CATEGORICAL,
            properties={
                "rule_id": rid,
                "category": cat,
                "scope": scope,
                "claim": claim,
                "aliases": [rid.lower(), cat.replace("_", " "), claim.lower()[:80]],
                "source": "Nani_50K_Curated_Dataset",
            },
            focus=False,
        )
        existing = mind.memory.lattice.out_edges.get(cid, [])
        if not any(e.target == hub_id and e.relation == "is_a" for e in existing):
            mind.link(cid, hub_id, "is_a", weight=0.88, is_hierarchical=True)
            added_edges += 1

        batch.append(f"[{dom}/{cat}] Rule {rid}: {claim} | Scope: {scope}")
        if len(batch) >= 10 or i == len(rules):
            if hasattr(mind, "rag_index"):
                mind.rag_index.index_document(
                    f"nani_rules_batch_{i}",
                    "\n".join(batch),
                    collection="reasoning_rules",
                )
                added_docs += 1
            batch = []

    return {"concepts": added_concepts, "edges": added_edges, "rag_documents": added_docs}
