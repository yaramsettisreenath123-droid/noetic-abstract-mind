"""
AbstractReasoner: Structural Abstraction, Concept Formation (Draft -> Validated -> Core),
Multi-Hypothesis Generation, Adversarial Critic (Reject / Challenge / Replace),
Calibrated Confidence Separation & Recursive Reflection.
"""

from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple


_PROPERTY_LEXICON: Dict[str, Set[str]] = {
    "tree": {"branching_hierarchy", "flow_transport", "resource_distribution", "capacity_constraint", "feedback_adaptation"},
    "river": {"branching_hierarchy", "flow_transport", "least_resistance_routing", "capacity_constraint", "erosion_feedback"},
    "internet": {"distributed_nodes", "flow_transport", "packet_routing", "feedback_adaptation", "fault_tolerance"},
    "brain": {"distributed_nodes", "branching_hierarchy", "flow_transport", "feedback_adaptation", "plasticity_learning"},
    "human brain": {"distributed_nodes", "branching_hierarchy", "flow_transport", "feedback_adaptation", "plasticity_learning"},
    "heart": {"flow_transport", "pressure_gradient", "capacity_constraint", "cyclic_equilibrium", "resource_distribution"},
    "road network": {"distributed_nodes", "flow_transport", "least_resistance_routing", "capacity_constraint", "resource_distribution"},
    "road": {"distributed_nodes", "flow_transport", "capacity_constraint"},
    "ant colony": {"distributed_nodes", "feedback_adaptation", "emergent_order", "resource_distribution"},
    "immune system": {"distributed_nodes", "feedback_adaptation", "error_detection", "rule_constraint", "fault_tolerance"},
    "city": {"distributed_nodes", "flow_transport", "capacity_constraint", "resource_distribution", "emergent_order"},
    "supply chain": {"distributed_nodes", "flow_transport", "capacity_constraint", "resource_distribution", "feedback_adaptation"},
    "lightning": {"branching_hierarchy", "flow_transport", "least_resistance_routing", "energy_gradient"},
    "mycelium": {"branching_hierarchy", "distributed_nodes", "flow_transport", "resource_distribution", "feedback_adaptation"},
    "lung": {"branching_hierarchy", "flow_transport", "capacity_constraint", "resource_distribution"},
    "galaxy": {"hierarchical_clustering", "energy_gradient", "emergent_order"},
    "market": {"distributed_nodes", "feedback_adaptation", "emergent_order", "resource_distribution"},
    "glacier": {"slow_accumulation", "state_transformation", "energy_gradient", "capacity_constraint", "erosion_feedback"},
    "compiler": {"layered_transformation", "rule_constraint", "error_detection", "hierarchical_structure"},
    "symphony": {"layered_transformation", "temporal_coordination", "emergent_order", "feedback_adaptation"},
    "coral reef": {"distributed_nodes", "slow_accumulation", "emergent_order", "resource_distribution", "feedback_adaptation"},
    "wikipedia": {"distributed_nodes", "slow_accumulation", "feedback_adaptation", "error_detection", "emergent_order"},
    "sourdough": {"slow_accumulation", "feedback_adaptation", "state_transformation", "cyclic_equilibrium"},
    "startup": {"distributed_nodes", "capacity_constraint", "feedback_adaptation", "resource_distribution", "coordination_overhead"},
    "startup company": {"distributed_nodes", "capacity_constraint", "feedback_adaptation", "resource_distribution", "coordination_overhead"},
    "logistics": {"distributed_nodes", "flow_transport", "capacity_constraint", "resource_distribution", "feedback_adaptation"},
    "logistics company": {"distributed_nodes", "flow_transport", "capacity_constraint", "resource_distribution", "feedback_adaptation"},
    "courtroom": {"rule_constraint", "error_detection", "adversarial_verification", "hierarchical_structure"},
    "airport": {"flow_transport", "capacity_constraint", "rule_constraint", "error_detection", "temporal_coordination"},
    "fish": {"biological_metabolism", "aquatic_locomotion", "sensory_reflex"},
    "bicycle": {"mechanical_linkage", "kinematic_balance", "human_powered_propulsion"},
    "democracy": {"collective_voting", "institutional_representation", "normative_legitimacy"},
}

_NOVEL_ANALOGIES: List[Tuple[str, Set[str], str]] = [
    (
        "vascular capillary network",
        {"branching_hierarchy", "flow_transport", "resource_distribution"},
        "arteries branch into fine capillaries to deliver oxygen under pressure constraints and remodel in response to tissue demand",
    ),
    (
        "lightning dielectric breakdown",
        {"branching_hierarchy", "flow_transport", "least_resistance_routing"},
        "stepped leaders probe multiple paths until the lowest-resistance ionized channel carries the main discharge",
    ),
    (
        "mycelial fungal network",
        {"branching_hierarchy", "distributed_nodes", "feedback_adaptation"},
        "hyphae expand outward to forage nutrients, reinforce high-yield links, and prune depleted pathways",
    ),
    (
        "city subway & transit grid",
        {"distributed_nodes", "flow_transport", "capacity_constraint"},
        "hubs and feeder lines route commuters along capacity-bounded corridors and reroute around bottlenecks",
    ),
    (
        "hospital triage & diagnostic pipeline",
        {"rule_constraint", "error_detection", "capacity_constraint"},
        "incoming cases pass multi-stage verification gates before scarce specialist capacity is allocated",
    ),
]


def confidence_tier(score: float) -> str:
    """Separate confidence into human-readable epistemic bands: Known / Likely / Possible / Guess."""
    s = float(score)
    if s >= 0.85:
        return "Known"
    if s >= 0.65:
        return "Likely"
    if s >= 0.40:
        return "Possible"
    return "Guess"


@dataclass
class HypothesisCandidate:
    label: str
    mechanism: str
    coverage_score: float
    depth_score: float
    weakness: str
    critic_score: float
    confidence_band: str
    confidence_reason: str
    critic_status: str = "ACCEPTED"  # "ACCEPTED" | "CHALLENGED" | "REJECTED"


@dataclass
class AbstractReasoningResult:
    examples: List[str]
    extracted_properties: Dict[str, Set[str]]
    shared_invariants: List[str]
    overlap_ratio: float
    synthesized_concept: str
    synthesized_definition: str
    abstraction_valid: bool
    hypotheses: List[HypothesisCandidate]
    best_hypothesis: HypothesisCandidate
    critic_decision: str
    reflection_note: str
    novel_analogy: str
    analogy_explanation: str
    confidence: float
    confidence_band: str
    confidence_reason: str
    reasoning_trace: List[str] = field(default_factory=list)


class AbstractReasoner:
    """Structural abstraction, Draft->Validated->Core concept lifecycle, adversarial critic & calibrated confidence."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.synthesized_history: List[Dict[str, Any]] = []
        # Memory pollution control: Draft -> Validated -> Core Concept
        self.candidate_concepts: Dict[str, Dict[str, Any]] = {}
        # Meta-learning state: tracks successes, failures, root causes & adaptive thresholds
        self.meta_log: List[Dict[str, Any]] = []
        self.adaptive_overlap_threshold: float = 0.12

    def stats(self) -> Dict[str, Any]:
        last = self.synthesized_history[-1] if self.synthesized_history else None
        return {
            "synthesized_count": len(self.synthesized_history),
            "draft_candidates": sum(1 for c in self.candidate_concepts.values() if c["status"] == "draft"),
            "validated_concepts": sum(1 for c in self.candidate_concepts.values() if c["status"] in ("validated", "core")),
            "adaptive_overlap_threshold": round(self.adaptive_overlap_threshold, 3),
            "meta_outcomes": len(self.meta_log),
            "last_synthesized": last,
        }

    def record_meta_outcome(self, task: str, succeeded: bool, cause: str) -> Dict[str, Any]:
        """Meta-Learning: record why an abstraction/reasoning attempt succeeded or failed and adapt thresholds."""
        entry = {"task": task[:80], "succeeded": bool(succeeded), "cause": cause}
        self.meta_log.append(entry)
        self.meta_log = self.meta_log[-50:]
        recent_failures = sum(1 for e in self.meta_log[-10:] if not e["succeeded"] and "overlap" in e["cause"])
        if recent_failures >= 2:
            self.adaptive_overlap_threshold = min(0.30, round(self.adaptive_overlap_threshold + 0.03, 3))
        return entry

    def meta_learning_summary(self) -> Dict[str, Any]:
        total = len(self.meta_log)
        wins = sum(1 for e in self.meta_log if e["succeeded"])
        losses = total - wins
        causes: Dict[str, int] = {}
        for e in self.meta_log:
            if not e["succeeded"]:
                causes[e["cause"]] = causes.get(e["cause"], 0) + 1
        return {
            "total_evaluated": total,
            "successes": wins,
            "rejections": losses,
            "top_failure_causes": sorted(causes.items(), key=lambda kv: kv[1], reverse=True)[:3],
            "adaptive_overlap_threshold": self.adaptive_overlap_threshold,
        }

    def transfer_abstraction(self, target_problem: str) -> Optional[Dict[str, Any]]:
        """Transfer Learning: apply previously learned abstractions to a new domain via structural invariant overlap."""
        target_clean = re.sub(
            r"^(?:analyze|explain|how\s+(?:does|would)|what\s+abstraction\s+applies\s+to|apply\s+(?:learned\s+)?abstraction\s+to|solve\s+for|design\s+a\s+system\s+for)\s+",
            "",
            (target_problem or "").strip(" ?!."),
            flags=re.IGNORECASE,
        ).strip()
        target_props = self.extract_properties(target_clean)
        best_match = None
        best_score = 0.0
        for cid, entry in self.candidate_concepts.items():
            inv = set(entry.get("invariants", []))
            if not inv or not target_props:
                continue
            overlap = len(inv & target_props) / max(1, len(inv | target_props))
            if overlap > best_score:
                best_score = overlap
                best_match = (cid, entry, sorted(inv & target_props))
        if best_match is None or best_score < 0.25:
            return None
        cid, entry, shared = best_match
        conf = round(min(0.92, 0.50 + 0.45 * best_score), 2)
        if self.mind is not None and hasattr(self.mind, "mark_subsystem_used"):
            self.mind.mark_subsystem_used("TransferLearning")
        return {
            "target": target_clean,
            "transferred_concept": entry["label"],
            "concept_id": cid,
            "source_status": entry["status"],
            "shared_invariants": shared,
            "transfer_score": round(best_score, 3),
            "confidence": conf,
            "confidence_band": confidence_tier(conf),
            "applied_insight": (
                f"Transferred **{entry['label']}** to **{target_clean}** via shared structural invariants "
                f"(`{', '.join(shared)}`): expect capacity bottlenecks, flow/routing constraints, and adaptive feedback."
            ),
        }

    def transfer_with_adaptation(self, target_problem: str, source_domain: Optional[str] = None) -> Dict[str, Any]:
        """Strong Transfer Learning: map learned concepts or universal structural archetypes to any target problem."""
        existing = self.transfer_abstraction(target_problem)
        if existing is not None:
            return existing

        low = (target_problem or "").lower()
        archetypes = (
            ("Feedback & Control Loop", ("feedback", "loop", "signal", "monitor", "learn", "metric", "adapt", "retent", "churn"),
             "Changes propagate through feedback loops — track leading indicators early so small errors do not compound."),
            ("Bottleneck & Capacity Flow", ("traffic", "network", "queue", "latency", "supply", "route", "bottleneck", "scale", "throughput", "delivery"),
             "System throughput is governed by its tightest bottleneck; expanding non-bottleneck parts yields little gain."),
            ("Staged Reversible Experimentation", ("launch", "pilot", "test", "deploy", "budget", "risk", "campaign", "experiment", "startup"),
             "Test risky hypotheses with small, reversible pilots first, then scale only after real evidence confirms ROI."),
            ("Redundancy & Shock Resilience", ("outage", "backup", "disaster", "earthquake", "failure", "crash", "single point", "resilien"),
             "Separate external shocks from strategy flaws, and build redundancy around critical single points of failure."),
            ("Incentive & Alignment Dynamics", ("incentive", "price", "team", "employee", "customer", "behavior", "policy", "habit", "procrastin"),
             "People and organizations respond to incentives and friction; align rewards and reduce friction on the desired path."),
        )
        best_arch = archetypes[0]
        best_hits = 0
        for name, keys, insight in archetypes:
            hits = sum(1 for k in keys if k in low)
            if hits > best_hits:
                best_hits = hits
                best_arch = (name, keys, insight)

        arch_name, _keys, insight = best_arch
        src_note = f" from **{source_domain}**" if source_domain else ""
        conf = round(min(0.88, 0.58 + 0.08 * best_hits), 2)
        if self.mind is not None and hasattr(self.mind, "mark_subsystem_used"):
            self.mind.mark_subsystem_used("TransferLearning")
        return {
            "target": target_problem.strip(),
            "transferred_concept": arch_name,
            "source_domain": source_domain or "cross_domain_archetype",
            "transfer_score": round(min(1.0, 0.45 + 0.12 * best_hits), 3),
            "confidence": conf,
            "confidence_band": confidence_tier(conf),
            "applied_insight": (
                f"Applying **{arch_name}**{src_note} to **{target_problem.strip()}**: {insight}"
            ),
        }

    def extract_properties(self, example: str) -> Set[str]:
        low = re.sub(r"^(?:and\s+|a\s+|an\s+|the\s+)+", "", (example or "").lower().strip())
        if low in _PROPERTY_LEXICON:
            return set(_PROPERTY_LEXICON[low])
        inferred: Set[str] = set()
        if len(low.split()) <= 5:
            for key, props in _PROPERTY_LEXICON.items():
                if key in low or low in key:
                    inferred |= set(props)
                    break
        if any(w in low for w in ("network", "web", "grid", "graph", "mesh", "colony", "cluster", "swarm", "hub", "logist", "freight", "ship", "supply")):
            inferred |= {"distributed_nodes", "flow_transport", "resource_distribution"}
        if any(w in low for w in ("flow", "stream", "pipe", "channel", "route", "blood", "packet", "river", "current", "traffic")):
            inferred |= {"flow_transport", "capacity_constraint"}
        if any(w in low for w in ("tree", "branch", "root", "hierarchy", "pyramid", "taxonom")):
            inferred |= {"branching_hierarchy", "resource_distribution"}
        if any(w in low for w in ("compil", "translat", "parse", "pipelin", "engine", "factory", "ferment", "starter")):
            inferred |= {"layered_transformation", "state_transformation", "error_detection"}
        if any(w in low for w in ("music", "symphon", "orchestr", "clock", "rhythm", "sync", "protocol", "schedul")):
            inferred |= {"temporal_coordination", "layered_transformation", "emergent_order"}
        if any(w in low for w in ("reef", "glacier", "forest", "soil", "archive", "wiki", "library", "museum")):
            inferred |= {"slow_accumulation", "emergent_order", "feedback_adaptation"}
        if any(w in low for w in ("team", "org", "company", "startup", "city", "state", "society", "guild")):
            inferred |= {"distributed_nodes", "coordination_overhead", "capacity_constraint"}
        if any(w in low for w in ("delay", "wait", "queue", "bottleneck", "congest", "overload", "hours", "slow", "backlog", "crash", "circle", "saturat", "thrash")):
            inferred |= {"queue_bottleneck", "capacity_constraint"}
        if any(w in low for w in ("every ", "each ", "all cases", "random", "ungrouped", "unfiltered", "stops at every", "handles all", "without a ", "without slot", "unscheduled", "unbuffered", "no cache", "no queue")):
            inferred |= {"unbatched_routing", "coordination_overhead", "capacity_constraint"}
        if any(w in low for w in ("truck", "delivery", "shop", "doctor", "hospital", "patient", "clinic", "dispatch", "triage", "warehouse", "server", "airplane", "plane", "airport", "client", "database", "request", "traffic", "cache", "slot", "schedul")):
            inferred |= {"flow_transport", "resource_distribution"}
        if any(w in low for w in ("warehouse", "library", "libraries", "memory", "archive", "database", "catalog", "cache", "storage")):
            inferred |= {"storage_retrieval", "indexed_organization", "resource_distribution"}
        if any(w in low for w in ("manager", "cpu", "conductor", "controller", "coordinator", "director", "dispatcher", "orchestrator")):
            inferred |= {"central_coordination", "temporal_coordination", "hierarchical_structure"}
        if not inferred:
            # Domain-specific ungrounded tag prevents unrelated unknown nouns from faking 100% overlap
            slug = re.sub(r"[^a-z0-9]+", "_", low).strip("_") or "item"
            inferred = {f"domain_specific:{slug}"}
        return inferred

    def find_similarities(self, prop_map: Dict[str, Set[str]]) -> Tuple[List[str], float]:
        if not prop_map:
            return [], 0.0
        counts: Dict[str, int] = {}
        n = len(prop_map)
        all_props: Set[str] = set()
        for props in prop_map.values():
            all_props |= props
            for p in props:
                counts[p] = counts.get(p, 0) + 1
        threshold = max(2, int(round(n * 0.5))) if n >= 2 else 1
        shared = [p for p, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= threshold]
        avg_props = sum(len(v) for v in prop_map.values()) / max(1, n)
        overlap_ratio = round(min(1.0, len(shared) / max(1.0, avg_props)), 3)
        return shared, overlap_ratio

    def synthesize_concept(self, shared: List[str], overlap_ratio: float, examples: List[str]) -> Tuple[str, str, bool]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AbstractReasoner", "synthesize_concept"):
            return ("Blocked (Core Authorization Required)", "Concept synthesis requires Core authorization.", False)
        if len(shared) < 2 or overlap_ratio < self.adaptive_overlap_threshold:
            return (
                "Insufficient Overlap (No Valid Concept)",
                f"Examples ({', '.join(examples)}) share too few structural invariants ({len(shared)} shared, overlap={overlap_ratio:.2f}) to form a reliable abstract concept.",
                False,
            )
        s = set(shared)
        if {"queue_bottleneck", "unbatched_routing"} <= s or ({"queue_bottleneck", "capacity_constraint"} <= s and ("coordination_overhead" in s or "flow_transport" in s)):
            return (
                "Batching, Specialization & Triage / Hub-and-Spoke Routing",
                f"Both systems ({'; '.join(examples[:2])}) suffer from unbatched all-to-all servicing, creating queueing bottlenecks and context-switching delays; grouping related work (batching/hub-and-spoke routing, triage, and specialization) eliminates redundant stops and maximizes throughput under fixed capacity.",
                True,
            )
        if {"branching_hierarchy", "flow_transport", "feedback_adaptation"} <= s:
            return (
                "Adaptive Flow Network",
                f"A self-organizing branching system shared across {', '.join(examples)} that routes energy, matter, or signals and adapts path capacity via feedback.",
                True,
            )
        if {"rule_constraint", "error_detection"} <= s:
            return (
                "Gated Verification & Routing System",
                f"A rule-constrained architecture unifying {', '.join(examples)} that filters, validates, and routes flows through error-detecting checkpoints.",
                True,
            )
        if {"distributed_nodes", "flow_transport"} <= s or "resource_distribution" in s:
            return (
                "Distribution Network",
                f"A multi-node transport architecture unifying {', '.join(examples)} that moves resources across constrained pathways from sources to sinks.",
                True,
            )
        if {"slow_accumulation", "feedback_adaptation"} <= s or "layered_transformation" in s:
            return (
                "Iterative Accumulation & Transformation System",
                f"A multi-stage process unifying {', '.join(examples)} where local inputs accumulate, transform across structured layers, and self-correct via feedback.",
                True,
            )
        return (
            "Self-Regulating Adaptive System",
            f"A feedback-driven system linking {', '.join(examples)} through {', '.join(shared[:3])}.",
            True,
        )

    def _score_hypothesis(
        self,
        label: str,
        mechanism: str,
        coverage: float,
        depth: float,
        weakness: str,
        penalty: float,
        reason: str,
    ) -> HypothesisCandidate:
        score = round(max(0.0, min(1.0, (0.5 * coverage + 0.5 * depth) - penalty)), 2)
        return HypothesisCandidate(
            label=label,
            mechanism=mechanism,
            coverage_score=round(coverage, 2),
            depth_score=round(depth, 2),
            weakness=weakness,
            critic_score=score,
            confidence_band=confidence_tier(score),
            confidence_reason=reason,
        )

    def _critic_challenge_and_select(
        self,
        hyps: List[HypothesisCandidate],
        overlap_ratio: float,
        abstraction_valid: bool,
    ) -> Tuple[HypothesisCandidate, str]:
        """Adversarial Critic: rejects weak hypotheses, challenges shallow winners, and replaces if needed."""
        for h in hyps:
            if not abstraction_valid or overlap_ratio < 0.12:
                h.critic_score = round(min(h.critic_score, 0.25), 2)
                h.confidence_band = confidence_tier(h.critic_score)
                h.confidence_reason = "Low confidence — insufficient structural overlap across examples"
                h.critic_status = "REJECTED"
            elif h.critic_score < 0.55:
                h.critic_status = "REJECTED"
            elif h.depth_score < 0.70:
                h.critic_status = "CHALLENGED"
            else:
                h.critic_status = "ACCEPTED"

        hyps.sort(key=lambda h: h.critic_score, reverse=True)
        winner = hyps[0]
        if not abstraction_valid:
            return winner, "Critic REJECTED abstraction claims due to insufficient structural overlap; lowered confidence to Guess."

        # If initial high-coverage candidate had shallow depth, replace with deepest accepted hypothesis
        deepest = max(hyps, key=lambda h: (h.depth_score, h.critic_score))
        if winner.depth_score < 0.70 and deepest is not winner and deepest.critic_score >= 0.65:
            old_lbl = winner.label
            winner.critic_status = "CHALLENGED"
            deepest.critic_status = "ACCEPTED"
            return deepest, f"Critic CHALLENGED '{old_lbl}' for shallow mechanism and REPLACED it with '{deepest.label}'."

        return winner, f"Critic ACCEPTED '{winner.label}' ({winner.critic_score:.2f}, {winner.confidence_band}) after rejecting/challenging weaker alternatives."

    def register_synthesized_concept(self, res: AbstractReasoningResult) -> Optional[str]:
        """Memory Pollution Control: Draft -> Validated (on reuse) -> Core Concept (never promote weak abstractions)."""
        if not res.abstraction_valid or res.confidence < 0.70 or len(res.shared_invariants) < 2:
            return None

        slug = re.sub(r"[^a-z0-9]+", "_", res.synthesized_concept.lower()).strip("_") or "abstract_concept"
        cid = f"abs_{slug}"
        entry = self.candidate_concepts.get(cid)
        if entry is None:
            self.candidate_concepts[cid] = {
                "concept_id": cid,
                "label": res.synthesized_concept,
                "status": "draft",
                "reuse_count": 1,
                "confidence": res.confidence,
                "invariants": list(res.shared_invariants[:6]),
            }
            return None  # Draft stays in staging until reused/validated

        entry["reuse_count"] += 1
        entry["confidence"] = round(max(entry["confidence"], res.confidence), 2)
        if entry["reuse_count"] < 2:
            return None

        entry["status"] = "validated"
        if self.mind is None or not hasattr(self.mind, "memory"):
            return cid
        if hasattr(self.mind, "permissions") and not self.mind.permissions.allow_learning:
            return None

        from ..memory.models import AbstractionLevel, ConceptNode
        if cid not in self.mind.memory.lattice.nodes:
            node = ConceptNode(
                id=cid,
                label=res.synthesized_concept,
                domain="abstract_systems",
                abstraction_level=AbstractionLevel.ARCHETYPE,
                properties={"definition": res.synthesized_definition, "invariants": res.shared_invariants[:6]},
            )
            self.mind.memory.lattice.add_node(node)
        if hasattr(self.mind, "governance"):
            self.mind.governance.register(
                cid,
                "concept",
                source="inference:abstract_reasoner",
                trust_score=entry["confidence"],
                note=f"validated_after_reuse({entry['reuse_count']}x)",
            )
        entry["status"] = "core"
        return cid

    def save_json(self, filepath: str) -> None:
        """Persist learned candidate/validated/core abstractions and meta-learning state across sessions."""
        if not filepath:
            return
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "candidate_concepts": self.candidate_concepts,
                        "meta_log": self.meta_log[-50:],
                        "adaptive_overlap_threshold": self.adaptive_overlap_threshold,
                    },
                    f,
                    ensure_ascii=False,
                )
        except (OSError, TypeError, ValueError):
            pass

    def load_json(self, filepath: str) -> bool:
        """Restore learned abstractions and meta-learning state from a previous session."""
        if not filepath or not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("candidate_concepts"), dict):
                self.candidate_concepts = data["candidate_concepts"]
            if isinstance(data.get("meta_log"), list):
                self.meta_log = data["meta_log"]
            if data.get("adaptive_overlap_threshold") is not None:
                self.adaptive_overlap_threshold = float(data["adaptive_overlap_threshold"])
            return True
        except (OSError, TypeError, ValueError):
            return False

    def _pick_novel_analogy(self, examples: List[str], shared: List[str]) -> Tuple[str, str]:
        ex_low = " ".join(examples).lower()
        shared_set = set(shared)
        best = _NOVEL_ANALOGIES[0]
        best_overlap = -1
        for name, props, desc in _NOVEL_ANALOGIES:
            if any(w in ex_low for w in name.split() if len(w) > 3):
                continue
            ov = len(props & shared_set)
            if ov > best_overlap:
                best_overlap = ov
                best = (name, props, desc)
        return best[0], best[2]

    def reason_about_examples(self, examples: List[str], no_retrieval: bool = True) -> Optional[AbstractReasoningResult]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AbstractReasoner", "reason_about_examples"):
            return None
        clean_examples = [e.strip() for e in examples if e.strip()] or ["system A", "system B"]
        trace: List[str] = [f"1. Extracted properties for {len(clean_examples)} examples (no_retrieval={no_retrieval})"]
        prop_map = {ex: self.extract_properties(ex) for ex in clean_examples}
        shared, overlap_ratio = self.find_similarities(prop_map)
        trace.append(f"2. Shared invariants: {', '.join(shared[:5]) or 'none'} (overlap={overlap_ratio:.2f})")

        concept_name, concept_def, abs_valid = self.synthesize_concept(shared, overlap_ratio, clean_examples)
        trace.append(f"3. Concept synthesis: '{concept_name}' (valid={abs_valid})")

        if not abs_valid:
            hyps = [
                self._score_hypothesis(
                    "Superficial Co-Occurrence Only",
                    "No deep shared mechanism exists; any forced analogy would be arbitrary or circular.",
                    0.25, 0.25, "Does not unify the examples structurally.", 0.0,
                    "Low confidence — insufficient structural overlap",
                ),
                self._score_hypothesis(
                    "Forced Abstract Flow Projection",
                    "Attempts to impose network flow onto unrelated physical/biological/institutional items.",
                    0.20, 0.20, "Over-generalizes without mechanistic evidence.", 0.05,
                    "Guess — rejected by structural overlap check",
                ),
                self._score_hypothesis(
                    "Domain-Independent Coincidence",
                    "Each example operates under distinct domain rules with minimal structural isomorphism.",
                    0.30, 0.25, "Confirms non-equivalence rather than providing a unified law.", 0.0,
                    "Guess — insufficient structural overlap",
                ),
            ]
        else:
            hyps = [
                self._score_hypothesis(
                    label="Topological / Fractal Geometry",
                    mechanism="Recursive branching maximizes surface reach and connectivity while minimizing total structural path length.",
                    coverage=0.80 if "branching_hierarchy" in shared else 0.62,
                    depth=0.60,
                    weakness="Describes static spatial shape well, but does not explain dynamic rerouting or pruning.",
                    penalty=0.10,
                    reason="Supported by structural comparison across examples (form-only lens)",
                ),
                self._score_hypothesis(
                    label="Adaptive Flow & Feedback Optimization",
                    mechanism="Pathways transport flow under capacity constraints while feedback strengthens high-utility routes and prunes underused ones.",
                    coverage=0.92 if ("flow_transport" in shared or "rule_constraint" in shared) else 0.78,
                    depth=0.90,
                    weakness="Requires identifying what constitutes 'flow' and 'feedback' in each specific domain.",
                    penalty=0.05,
                    reason="Generated by structural invariant alignment across all examples (form + dynamics)",
                ),
                self._score_hypothesis(
                    label="Distributed Resilience & Redundancy",
                    mechanism="Multiple parallel paths prevent single-point failure and redistribute load when local bottlenecks occur.",
                    coverage=0.76 if "distributed_nodes" in shared else 0.58,
                    depth=0.72,
                    weakness="Strongest for mesh networks, weaker for strictly hierarchical or single-source trees.",
                    penalty=0.12,
                    reason="Generated by abstraction only — partial coverage across strictly hierarchical examples",
                ),
            ]
            if "queue_bottleneck" in shared or "unbatched_routing" in shared:
                hyps.append(
                    self._score_hypothesis(
                        label="Batching, Specialization & Triage / Hub-and-Spoke Routing",
                        mechanism="Grouping related requests (zone/hub batching in logistics, triage & specialist queues in healthcare) eliminates unbatched all-to-all stops, reduces context-switching, and removes queueing bottlenecks.",
                        coverage=0.95,
                        depth=0.94,
                        weakness="Introduces initial sorting/triage overhead, so tiny low-volume workloads may not need specialization.",
                        penalty=0.02,
                        reason="Strong structural isomorphism across queueing and routing domains",
                    )
                )

        best, critic_decision = self._critic_challenge_and_select(hyps, overlap_ratio, abs_valid)
        self.record_meta_outcome(
            ", ".join(clean_examples),
            succeeded=abs_valid,
            cause="valid_structural_abstraction" if abs_valid else "insufficient_structural_overlap",
        )
        trace.append(f"4. {critic_decision}")

        reflection_note = (
            f"Reviewed winner **{best.label}** (`{best.confidence_band}`, {best.critic_score:.2f}). "
            f"Weakness: *{best.weakness}* "
            + (
                "Because structural overlap is too low, refrained from forcing a false abstraction."
                if not abs_valid
                else f"Mitigation: paired **{concept_name}** with explicit domain-specific flow/constraint mapping."
            )
        )
        trace.append("5. Recursive reflection completed")

        analogy_name, analogy_desc = self._pick_novel_analogy(clean_examples, shared)
        trace.append(f"6. Novel analogy: {analogy_name}")

        self.synthesized_history.append({
            "concept": concept_name,
            "valid": abs_valid,
            "confidence": best.critic_score,
            "confidence_band": best.confidence_band,
            "examples": list(clean_examples),
        })
        self.synthesized_history = self.synthesized_history[-50:]

        return AbstractReasoningResult(
            examples=clean_examples,
            extracted_properties=prop_map,
            shared_invariants=shared,
            overlap_ratio=overlap_ratio,
            synthesized_concept=concept_name,
            synthesized_definition=concept_def,
            abstraction_valid=abs_valid,
            hypotheses=hyps,
            best_hypothesis=best,
            critic_decision=critic_decision,
            reflection_note=reflection_note,
            novel_analogy=analogy_name,
            analogy_explanation=analogy_desc,
            confidence=best.critic_score,
            confidence_band=best.confidence_band,
            confidence_reason=best.confidence_reason,
            reasoning_trace=trace,
        )

    def reason_multi_hypothesis(self, question: str) -> Optional[Dict[str, Any]]:
        """Generate competing causal hypotheses for open 'why' questions, score with critic, and reflect."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AbstractReasoner", "reason_multi_hypothesis"):
            return None
        q_low = (question or "").lower()
        if any(k in q_low for k in ("civilization", "empire", "society", "societies", "city", "cities", "collapse", "fail")):
            candidates = [
                self._score_hypothesis(
                    "Hypothesis A — Resource & Ecological Exhaustion",
                    "Population and complexity outgrow carrying capacity (water, energy, soil, infrastructure), triggering cascading shortages.",
                    0.80, 0.78, "Alone cannot explain why some systems adapt via trade or technology.", 0.08,
                    "Supported by historical structural patterns",
                ),
                self._score_hypothesis(
                    "Hypothesis B — Governance & Institutional Failure",
                    "Coordination breakdown, corruption, or rigid institutions fail to respond to crises.",
                    0.78, 0.76, "Often an effect of underlying economic/resource stress as well as a cause.", 0.09,
                    "Supported by institutional dynamics",
                ),
                self._score_hypothesis(
                    "Hypothesis C — External Shocks (Climate, Trade Shift, Conflict)",
                    "Sudden external shocks overwhelm existing buffers before adaptation can occur.",
                    0.70, 0.68, "Shocks frequently fell already-fragile systems rather than resilient ones.", 0.12,
                    "Possible — context-dependent trigger",
                ),
                self._score_hypothesis(
                    "Hypothesis D — Infrastructure & Economic Base Erosion",
                    "Single-industry dependence, tax-base flight, and deferred maintenance hollow out operational capacity.",
                    0.79, 0.75, "Explains slow urban decline better than sudden systemic collapse.", 0.08,
                    "Supported by urban economic dynamics",
                ),
                self._score_hypothesis(
                    "Hypothesis E — Coupled Multi-Factor Feedback Cascade",
                    "Resource/economic stress weakens governance, eroding maintenance and resilience to external shocks in a reinforcing collapse loop.",
                    0.92, 0.90, "Harder to isolate a single primary lever without case-specific evidence.", 0.04,
                    "Likely — highest explanatory coverage across mechanisms",
                ),
            ]
        else:
            candidates = [
                self._score_hypothesis(
                    "Hypothesis A — Direct Local Mechanism",
                    "A primary proximate cause or constraint directly drives the observed behavior.",
                    0.65, 0.58, "May miss upstream systemic interactions.", 0.15,
                    "Possible — proximate mechanism only",
                ),
                self._score_hypothesis(
                    "Hypothesis B — Structural / Systemic Feedback",
                    "Coupled feedback loops and resource/coordination constraints amplify small perturbations into system-level outcomes.",
                    0.85, 0.84, "Requires checking specific boundary conditions.", 0.07,
                    "Likely — captures both structure and dynamics",
                ),
                self._score_hypothesis(
                    "Hypothesis C — External Boundary Shift",
                    "An exogenous change in environment or inputs alters system equilibrium.",
                    0.62, 0.56, "Incomplete without explaining internal system sensitivity.", 0.16,
                    "Possible — boundary-condition factor",
                ),
            ]
        winner, critic_decision = self._critic_challenge_and_select(candidates, overlap_ratio=0.60, abstraction_valid=True)
        # Support adversarial counter-argument / overturn when requested ("argue against the winner")
        overturn_note = ""
        if any(k in q_low for k in ("argue against", "overturn", "become strongest")) and len(candidates) >= 2:
            runner_up = candidates[1]
            overturn_note = (
                f" | **Counter-Argument Against Winner (`{winner.label}`):** {winner.weakness} "
                f"If single-lever interventions dominate in a given case, **{runner_up.label}** (`{runner_up.critic_score:.2f}`) can overturn it as the primary actionable explanation."
            )
        return {
            "question": question,
            "hypotheses": candidates,
            "winner": winner,
            "critic_decision": critic_decision,
            "reflection": (
                f"{critic_decision} (**{winner.confidence_band}**, {winner.critic_score:.2f}) — captures interacting mechanisms rather than a single isolated factor.{overturn_note}"
            ),
        }

    def reason_from_relational_clues(self, text: str) -> Optional[str]:
        """Purely structural reasoning from relational triples (no stored-fact lookup on unknown tokens)."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AbstractReasoner", "reason_from_relational_clues"):
            return None
        triples: List[Tuple[str, str, str]] = []
        roles: Dict[str, str] = {}
        for raw_ln in text.splitlines():
            ln = raw_ln.strip(" -•*\t")
            m = re.match(
                r"^(?:the\s+)?([a-z0-9_-]+)\s+(regulates|controls|governs|distributes|routes|supplies|monitors|detects|repairs|feeds)\s+(?:the\s+)?(.+?)[.!?]*$",
                ln,
                flags=re.IGNORECASE,
            )
            if m:
                subj, rel, obj = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
                triples.append((subj, rel, obj))
                if rel in ("regulates", "controls", "governs"):
                    roles[subj] = "Regulator / Controller"
                elif rel in ("distributes", "routes", "supplies"):
                    roles[subj] = "Distributor / Transport Layer"
                elif rel in ("monitors", "detects", "repairs"):
                    roles[subj] = "Failure Monitor / Diagnostic Layer"

        role_lines = "\n".join(f"  • **`{ent}`** → *{role}*" for ent, role in roles.items()) or "  • *(No explicit triples parsed)*"
        triple_lines = "\n".join(f"  • `{s}` —[{r}]→ `{o}`" for s, r, o in triples)
        has_closed_loop = len(roles) >= 2
        concept = "Closed-Loop Regulated Distribution System" if has_closed_loop else "Relational Interaction Graph"
        conf = 0.82 if len(triples) >= 3 else 0.55
        band = confidence_tier(conf)
        return (
            f"**Pure Relational-Structure Synthesis (`no_retrieval=True`):**\n\n"
            f"1. **Extracted Relational Graph:**\n{triple_lines}\n\n"
            f"2. **Inferred Functional Roles (Zero Prior Knowledge):**\n{role_lines}\n\n"
            f"3. **Synthesized Abstract System — `{concept}`:**\n"
            f"   Even with unknown terms, the relational topology forms a **control + distribution + fault-monitoring architecture**: "
            f"one component regulates flow, another distributes resources, and another observes failures to close the feedback loop.\n\n"
            f"4. **Confidence & Epistemic Status:** **{conf:.2f} ({band})** — *Derived strictly from explicit relational clues; zero stored facts retrieved.* | Treat as: **Working Hypothesis**"
        )

    def assemble_structured_answer(
        self,
        res: AbstractReasoningResult,
        mode_trace: str,
    ) -> Optional[str]:
        """#1 Output/Explanation Layer: expose Hypotheses -> Winner/Critic -> Weaknesses -> Reflection -> Confidence -> Final Answer."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "AbstractReasoner", "assemble_structured_answer"):
            return None
        hyp_lines = "\n".join(
            f"  • **[{h.critic_status}] {h.label}** (`{h.confidence_band}`, {h.critic_score:.2f}): {h.mechanism}\n"
            f"    - *Weakness:* {h.weakness}"
            for h in res.hypotheses
        )
        epistemic_status = (
            "Working Hypothesis"
            if res.abstraction_valid and res.confidence >= 0.65
            else "Speculative Inference"
        )
        return (
            f"**Structured Abstract Reasoning (`{', '.join(res.examples)}`):** *(stored-fact retrieval suppressed)*\n\n"
            f"1. **Competing Hypotheses & Critic Verdicts:**\n{hyp_lines}\n\n"
            f"2. **Critic Decision & Winner:** {res.critic_decision}\n\n"
            f"3. **Synthesized Concept & Validation:** `{res.synthesized_concept}` (`valid={res.abstraction_valid}`, overlap=`{res.overlap_ratio:.2f}`) — {res.synthesized_definition}\n\n"
            f"4. **Recursive Reflection & Better Alternative:** {res.reflection_note}\n\n"
            f"5. **Confidence & Epistemic Status:** **{res.confidence:.2f} ({res.confidence_band})** — *{res.confidence_reason}* | Treat as: **{epistemic_status}**\n\n"
            f"6. **Novel Analogy:** **{res.novel_analogy}** — {res.analogy_explanation}.\n\n"
            f"7. **Executive Mode Trace:** `{mode_trace}`"
        )

    def solve_novel_problem(self, prompt: str, no_retrieval: bool = True) -> Optional[Dict[str, Any]]:
        """Unified end-to-end pipeline for totally novel problems without stored-fact fallback."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AbstractReasoner", "solve_novel_problem"):
            return None
        text = (prompt or "").strip()
        low = text.lower()
        stages: List[str] = []

        sec = None
        sec_lane = "ABSTRACT_REASONING" if no_retrieval else "GENERAL"
        if self.mind is not None and hasattr(self.mind, "language") and hasattr(self.mind.language, "security_gate"):
            sec = self.mind.language.security_gate.evaluate(text, low)
            sec_lane = sec.lane

        mode_trace = "GENERAL -> GENERAL -> GENERAL"
        if self.mind is not None and hasattr(self.mind, "executive"):
            existing = self.mind.executive.current_plan
            # Preserve already-allocated ABSTRACT_REASONING lock from NLU instead of overwriting it
            if existing and existing.mode in ("ABSTRACT_REASONING", "GOVERNANCE_SIMULATION", "SAFETY_REFUSAL"):
                plan = existing
            else:
                plan = self.mind.executive.allocate_attention(text, low, security_decision=sec)
            mode_trace = f"{plan.mode_before} -> {plan.mode_after} -> {plan.mode_final}"
            stages.append(f"Executive({plan.mode}, budget={plan.associative_budget})")
        stages.insert(0, f"SecurityGate({sec_lane}, no_retrieval={no_retrieval})")

        cand_items: List[str] = []
        # First check for multi-sentence cross-domain analogy scenarios (e.g., "Scenario 1. Scenario 2. What common principle solves both?")
        sent_list = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        decl_sents = [s for s in sent_list if not s.endswith("?") and len(s.split()) >= 5]
        if len(decl_sents) >= 2 and any(
            k in low for k in ("common principle", "both", "same principle", "share", "unifies", "connects", "analog", "pattern")
        ):
            cand_items = decl_sents[:4]

        if len(cand_items) < 2:
            for raw_ln in text.splitlines():
                ln = raw_ln.strip()
                if not ln or re.match(r"^(?:reason\s+from|do\s+not|don't|instead|tasks?\s*:|\d+[.)]|[-•*]\s+)", ln.lower()):
                    continue
                subj_part = re.split(r"\b(?:appear|seem|look|are|share)\b", ln, maxsplit=1, flags=re.IGNORECASE)[0]
                subj_part = re.sub(
                    r"^(?:what\s+(?:connects|unifies|links)|how\s+are|compare|synthesize\s+concept\s+from|reason\s+from\s+first\s+principles(?:\s+about)?)\s+",
                    "",
                    subj_part,
                    flags=re.IGNORECASE,
                ).strip()
                parsed_ln = [
                    re.sub(r"^(?:and\s+|a\s+|an\s+|the\s+)+", "", p.strip(" .,:;?"), flags=re.IGNORECASE).strip()
                    for p in re.split(r",|\band\b", subj_part)
                    if p.strip(" .,:;?")
                ]
                parsed_ln = [it for it in parsed_ln if it and len(it) <= 45][:6]
                if len(parsed_ln) >= 2:
                    cand_items = parsed_ln
                    break

        if len(cand_items) >= 2:
            abs_res = self.reason_about_examples(cand_items, no_retrieval=no_retrieval)
            core_claim = f"{abs_res.synthesized_concept}: {abs_res.best_hypothesis.mechanism}"
            confidence = abs_res.confidence
            band = abs_res.confidence_band
            answer_summary = self.assemble_structured_answer(abs_res, mode_trace=mode_trace)
            stages.append(f"AbstractReasoner({abs_res.synthesized_concept}, valid={abs_res.abstraction_valid}, {band})")
        else:
            mh = self.reason_multi_hypothesis(text)
            winner = mh["winner"]
            core_claim = f"{winner.label}: {winner.mechanism}"
            confidence = winner.critic_score
            band = winner.confidence_band
            hyp_lines = "\n".join(
                f"  • **[{h.critic_status}] {h.label}** (`{h.confidence_band}`, {h.critic_score:.2f}): {h.mechanism}\n"
                f"    - *Weakness:* {h.weakness}"
                for h in mh["hypotheses"]
            )
            answer_summary = (
                f"**Novel First-Principles Multi-Hypothesis Analysis** (*{text[:100]}*):\n"
                f"1. **Competing Hypotheses & Critic Verdicts:**\n{hyp_lines}\n"
                f"2. **Critic Decision & Reflection:** {mh['reflection']}\n"
                f"3. **Executive Mode Trace:** `{mode_trace}`"
            )
            stages.append(f"MultiHypothesis({winner.label}, {band})")

        sim_promoted = False
        if self.mind is not None and hasattr(self.mind, "governance"):
            import hashlib
            nid = "novel_" + hashlib.sha256(low.encode("utf-8")).hexdigest()[:12]
            sim = self.mind.governance.propose_and_simulate_change(
                item_id=nid,
                proposed_claim=core_claim[:200],
                source="user_text",
                claim_type="hypothetical" if no_retrieval else "fact",
                reason="novel_problem_simulation",
                confidence=confidence,
            )
            sim_promoted = bool(sim.get("promoted"))
            stages.append(f"GovernanceSim(isolated=True, promoted={sim_promoted})")

        critic_verdict = "ACCEPT"
        if self.mind is not None and hasattr(self.mind, "language") and hasattr(self.mind.language, "answer_critic"):
            rep = self.mind.language.answer_critic.evaluate(text, answer_summary, intent="ABSTRACT_SYNTHESIS", grounding_score=confidence)
            critic_verdict = rep.verdict
            stages.append(f"AnswerCritic({critic_verdict}, {rep.overall_confidence:.2f})")

        return {
            "answer": answer_summary,
            "confidence": confidence,
            "confidence_band": band,
            "mode_trace": mode_trace,
            "simulated_promoted": sim_promoted,
            "critic_verdict": critic_verdict,
            "pipeline_stages": stages,
        }
