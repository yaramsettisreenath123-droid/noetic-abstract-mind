"""
Structured Row-to-Graph Dataset Adapter & Ablation Measurer.

Converts raw dataset rows (e.g. choices13k CSV rows, SWE-bench issue/patch
instances) into explicit, non-noisy ConceptNodes, typed SynapticEdges, and
quantitative rules — and measures the exact before/after delta in isolation.
"""

import csv
from dataclasses import dataclass
import io
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, List
from ..memory.models import AbstractionLevel

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class AdapterMetrics:
    adapter_name: str
    rows_processed: int
    concepts_added: int
    edges_added: int
    rules_extracted: int


def map_choices13k_rows_to_graph(mind: "NoeticMind", csv_lines: List[str]) -> AdapterMetrics:
    """
    Parse choices13k CSV rows into explicit human-decision rule nodes & edges:
    EV(A) = Ha*pHa + La*(1-pHa), EV(B) = Hb*pHb + Lb*(1-pHb), compared vs bRate.
    """
    if not csv_lines:
        return AdapterMetrics("choices13k", 0, 0, 0, 0)

    before_nodes = len(mind.memory.lattice.nodes)
    before_edges = len(mind.memory.lattice.all_edges())

    reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
    counts = {"ev_seeking": 0, "risk_averse": 0, "ambiguity_aversion": 0, "feedback_driven": 0}
    rows_seen = 0

    for row in reader:
        try:
            ha, pha, la = float(row["Ha"]), float(row["pHa"]), float(row["La"])
            hb, phb, lb = float(row["Hb"]), float(row["pHb"]), float(row["Lb"])
            brate = float(row["bRate"])
            amb = str(row.get("Amb", "")).strip().lower() == "true"
            fb = str(row.get("Feedback", "")).strip().lower() == "true"
        except (KeyError, ValueError, TypeError):
            continue
        rows_seen += 1
        ev_a = ha * pha + la * (1.0 - pha)
        ev_b = hb * phb + lb * (1.0 - phb)

        if (ev_b > ev_a and brate >= 0.55) or (ev_a > ev_b and brate < 0.45):
            counts["ev_seeking"] += 1
        elif (ev_b > ev_a and brate < 0.45) or (ev_a > ev_b and brate >= 0.55):
            counts["risk_averse"] += 1
        if amb and brate < 0.50:
            counts["ambiguity_aversion"] += 1
        if fb:
            counts["feedback_driven"] += 1

    rules = [
        ("c13k_ev_seeking", "Expected-Value Maximizing Choice", "ev_seeking", "aligns_with", "dsom_choices13k"),
        ("c13k_risk_averse", "Risk-Averse Certainty Preference", "risk_averse", "quantifies", "hu_loss_aversion"),
        ("c13k_ambiguity_aversion", "Ambiguity Aversion Under Uncertainty", "ambiguity_aversion", "relates_to", "dsom_cifar10h"),
        ("c13k_feedback_driven", "Outcome-Feedback Choice Adaptation", "feedback_driven", "reinforces", "bio_neuroplasticity"),
    ]
    rules_extracted = 0
    for nid, label, key, rel, target in rules:
        cnt = counts[key]
        if cnt > 0:
            mind.perceive_concept(
                nid,
                label,
                domain="decision_science",
                level=AbstractionLevel.SCHEMA,
                properties={"observed_problems": cnt, "sample_rows": rows_seen, "source": "choices13k_selections.csv"},
                focus=False,
            )
            rules_extracted += 1
            if target in mind.memory.lattice.nodes:
                existing = mind.memory.lattice.out_edges.get(nid, [])
                if not any(e.target == target and e.relation == rel for e in existing):
                    weight = round(min(0.95, 0.65 + (cnt / max(1, rows_seen)) * 0.3), 2)
                    mind.link(nid, target, rel, weight=weight)

    return AdapterMetrics(
        adapter_name="choices13k",
        rows_processed=rows_seen,
        concepts_added=len(mind.memory.lattice.nodes) - before_nodes,
        edges_added=len(mind.memory.lattice.all_edges()) - before_edges,
        rules_extracted=rules_extracted,
    )


def map_swebench_instances_to_graph(mind: "NoeticMind", instances: List[Dict[str, Any]], max_instances: int = 30) -> AdapterMetrics:
    """
    Parse SWE-bench issue + patch instances into explicit BugPattern -> Module -> Repo
    nodes and typed diagnostic edges without creating noisy 1-off sentence nodes.
    """
    before_nodes = len(mind.memory.lattice.nodes)
    before_edges = len(mind.memory.lattice.all_edges())

    bug_patterns = {
        "type_or_value_error": ("TypeError / ValueError Handling Bug", ("typeerror", "valueerror", "invalid", "type")),
        "query_or_model_bug": ("ORM / QuerySet Filtering Bug", ("queryset", "filter", "aggregate", "migration", "model")),
        "coordinate_or_units_bug": ("Scientific Units / Coordinate Transform Bug", ("unit", "wcs", "fits", "coordinate", "table")),
        "formatting_or_repr_bug": ("Formatting / Serialization Bug", ("format", "repr", "string", "serialize", "json")),
    }

    rows_seen = 0
    rules_extracted = 0
    for inst in instances[:max_instances]:
        prob = str(inst.get("problem_statement", "")).lower()
        patch = str(inst.get("patch_preview", ""))
        repo = str(inst.get("repo", "")).strip()
        if not prob or not repo:
            continue
        rows_seen += 1

        # Extract primary modified module from git diff header
        mod_match = re.search(r"diff --git a/([^\s]+)", patch)
        mod_path = mod_match.group(1) if mod_match else ""
        mod_pkg = "/".join(mod_path.split("/")[:2]) if "/" in mod_path else repo

        mod_slug = re.sub(r"[^a-z0-9]+", "_", mod_pkg.lower()).strip("_")[:36]
        mod_id = f"swe_mod_{mod_slug}"
        mind.perceive_concept(
            mod_id,
            f"Module: {mod_pkg}",
            domain="software_engineering",
            level=AbstractionLevel.CATEGORICAL,
            properties={"repo": repo, "source": "SWE-bench_Lite"},
            focus=False,
        )

        repo_slug = re.sub(r"[^a-z0-9]+", "_", repo.lower()).strip("_")
        repo_id = f"swe_repo_{repo_slug}"
        if repo_id in mind.memory.lattice.nodes:
            existing = mind.memory.lattice.out_edges.get(mod_id, [])
            if not any(e.target == repo_id and e.relation == "part_of" for e in existing):
                mind.link(mod_id, repo_id, "part_of", weight=0.92, is_hierarchical=True)

        # Classify bug pattern and link to module
        matched_pat = None
        for pkey, (plabel, kws) in bug_patterns.items():
            if any(kw in prob for kw in kws):
                matched_pat = (pkey, plabel)
                break
        if matched_pat:
            pkey, plabel = matched_pat
            pat_id = f"swe_bug_{pkey}"
            mind.perceive_concept(
                pat_id,
                plabel,
                domain="software_engineering",
                level=AbstractionLevel.SCHEMA,
                properties={"source": "SWE-bench_Lite"},
                focus=False,
            )
            existing = mind.memory.lattice.out_edges.get(pat_id, [])
            if not any(e.target == mod_id and e.relation == "occurs_in" for e in existing):
                mind.link(pat_id, mod_id, "occurs_in", weight=0.84)
                rules_extracted += 1

    return AdapterMetrics(
        adapter_name="swebench_lite",
        rows_processed=rows_seen,
        concepts_added=len(mind.memory.lattice.nodes) - before_nodes,
        edges_added=len(mind.memory.lattice.all_edges()) - before_edges,
        rules_extracted=rules_extracted,
    )


def measure_adapter_impact(mind: "NoeticMind", adapter_fn: Callable[["NoeticMind"], AdapterMetrics]) -> Dict[str, Any]:
    """Run a single dataset adapter in isolation and return exact before/after deltas."""
    n0 = len(mind.memory.lattice.nodes)
    e0 = len(mind.memory.lattice.all_edges())
    metrics = adapter_fn(mind)
    return {
        "adapter": metrics.adapter_name,
        "rows_processed": metrics.rows_processed,
        "concepts_before": n0,
        "concepts_after": len(mind.memory.lattice.nodes),
        "concepts_added": metrics.concepts_added,
        "edges_before": e0,
        "edges_after": len(mind.memory.lattice.all_edges()),
        "edges_added": metrics.edges_added,
        "rules_extracted": metrics.rules_extracted,
    }
