"""
Global Cognitive Workspace & Event Bus for Interconnected Brain-Region Propagation.

Implements a lightweight, deterministic publish/subscribe bus (inspired by Global
Workspace Theory) so discoveries, beliefs, contradictions, predictions, goals,
and decisions automatically propagate across NoeticMind subsystems without infinite
re-entrancy loops.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import re
import time
from typing import Any, Callable, Dict, List, Optional


class CognitiveEventType:
    CONCEPT_ACTIVATED = "CONCEPT_ACTIVATED"
    BELIEF_UPDATED = "BELIEF_UPDATED"
    CONTRADICTION_DETECTED = "CONTRADICTION_DETECTED"
    DISCOVERY_MADE = "DISCOVERY_MADE"
    PREDICTION_GENERATED = "PREDICTION_GENERATED"
    PREDICTION_ERROR = "PREDICTION_ERROR"
    GOAL_UPDATED = "GOAL_UPDATED"
    DECISION_MADE = "DECISION_MADE"
    TURN_COMPLETED = "TURN_COMPLETED"
    KNOWLEDGE_GAP_DETECTED = "KNOWLEDGE_GAP_DETECTED"
    LEARNING_OBJECTIVE_CREATED = "LEARNING_OBJECTIVE_CREATED"
    CLAIM_CLASSIFICATION = "CLAIM_CLASSIFICATION"
    INTENT_SELECTED = "INTENT_SELECTED"
    PROTECTED_MEMORY_CHECK = "PROTECTED_MEMORY_CHECK"
    GOVERNANCE_CHECK = "GOVERNANCE_CHECK"
    COUNTERFACTUAL_SIMULATION = "COUNTERFACTUAL_SIMULATION"
    SECURITY_GATE_CHECK = "SECURITY_GATE_CHECK"
    EXECUTIVE_ATTENTION_ALLOCATED = "EXECUTIVE_ATTENTION_ALLOCATED"
    CONCEPT_SYNTHESIZED = "CONCEPT_SYNTHESIZED"
    CRITIC_EVALUATION = "CRITIC_EVALUATION"
    CONFLICT_RESOLVED = "CONFLICT_RESOLVED"
    INFLUENCE_VERIFIED = "INFLUENCE_VERIFIED"
    COGNITIVE_CRITIC_EVALUATED = "COGNITIVE_CRITIC_EVALUATED"
    GOAL_CYCLE_EXECUTED = "GOAL_CYCLE_EXECUTED"
    UTILITY_EVALUATED = "UTILITY_EVALUATED"
    SIMULATION_ACCURACY_SCORED = "SIMULATION_ACCURACY_SCORED"
    KNOWLEDGE_CONSOLIDATED = "KNOWLEDGE_CONSOLIDATED"
    CAUSAL_INFERENCE_RUN = "CAUSAL_INFERENCE_RUN"
    RESPONSE_HUMANIZED = "RESPONSE_HUMANIZED"
    SEMANTIC_FRAME_EXTRACTED = "SEMANTIC_FRAME_EXTRACTED"
    PROMPT_DECOMPOSED = "PROMPT_DECOMPOSED"
    TASK_INTERPRETED = "TASK_INTERPRETED"
    EXPERIENCE_LEARNED = "EXPERIENCE_LEARNED"
    SOCIAL_EMOTIONAL_REASONED = "SOCIAL_EMOTIONAL_REASONED"
    RETRIEVAL_FILTERED = "RETRIEVAL_FILTERED"
    ANSWER_REJECTED = "ANSWER_REJECTED"
    SUBSYSTEM_SELECTED = "SUBSYSTEM_SELECTED"
    HYPOTHESIS_SIMULATED = "HYPOTHESIS_SIMULATED"
    CONSTRAINT_DESIGN_SYNTHESIZED = "CONSTRAINT_DESIGN_SYNTHESIZED"
    CREATIVE_SYNTHESIS_GENERATED = "CREATIVE_SYNTHESIS_GENERATED"
    EXPERIENCE_RECORDED = "EXPERIENCE_RECORDED"
    UNCERTAINTY_QUANTIFIED = "UNCERTAINTY_QUANTIFIED"
    CURATED_KNOWLEDGE_INGESTED = "CURATED_KNOWLEDGE_INGESTED"
    REASONING_FALLBACK_ACTIVATED = "REASONING_FALLBACK_ACTIVATED"


def epistemic_stance(confidence: float) -> str:
    """Map numeric confidence into calibrated human epistemic stance."""
    c = float(confidence)
    if c >= 0.80:
        return "know"
    if c >= 0.60:
        return "think"
    if c >= 0.35:
        return "suspect"
    return "unknown"


@dataclass
class CognitiveEvent:
    event_type: str
    source: str
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    depth: int = 0


class CognitiveBus:
    """Deterministic pub/sub event bus with re-entrancy depth guard."""

    def __init__(self, max_cascade_depth: int = 3) -> None:
        self.max_cascade_depth = max_cascade_depth
        self._subscribers: Dict[str, List[Callable[[CognitiveEvent], None]]] = defaultdict(list)
        self._depth: int = 0
        self.event_history: List[CognitiveEvent] = []
        self.max_history: int = 200

    def subscribe(self, event_type: str, handler: Callable[[CognitiveEvent], None]) -> None:
        if handler not in self._subscribers[event_type]:
            self._subscribers[event_type].append(handler)

    def emit(self, event_type: str, source: str, payload: Optional[Dict[str, Any]] = None) -> Optional[CognitiveEvent]:
        if self._depth >= self.max_cascade_depth:
            return None
        event = CognitiveEvent(
            event_type=event_type,
            source=source,
            payload=dict(payload or {}),
            depth=self._depth,
        )
        self.event_history.append(event)
        if len(self.event_history) > self.max_history:
            self.event_history = self.event_history[-self.max_history:]

        self._depth += 1
        try:
            for handler in list(self._subscribers.get(event_type, [])):
                handler(event)
            for handler in list(self._subscribers.get("*", [])):
                handler(event)
        finally:
            self._depth -= 1
        return event


class GoalHierarchy:
    """Hierarchical goal tree linking high-level objectives to concrete sub-goals."""

    def __init__(self) -> None:
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.active_goal_id: Optional[str] = None

    def _gid(self, title: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48] or "goal"

    def set_goal(self, title: str, parent_title: Optional[str] = None, priority: float = 0.8) -> str:
        clean = (title or "").strip()[:160]
        if not clean:
            return ""
        gid = self._gid(clean)
        parent_id = None
        if parent_title:
            parent_id = self._gid(parent_title)
            if parent_id not in self.nodes:
                self.nodes[parent_id] = {
                    "id": parent_id,
                    "title": parent_title.strip()[:160],
                    "parent_id": None,
                    "children": [],
                    "status": "active",
                    "priority": 0.9,
                }
            if gid not in self.nodes[parent_id]["children"]:
                self.nodes[parent_id]["children"].append(gid)

        existing = self.nodes.get(gid)
        self.nodes[gid] = {
            "id": gid,
            "title": clean,
            "parent_id": parent_id or (existing.get("parent_id") if existing else None),
            "children": existing.get("children", []) if existing else [],
            "status": "active",
            "priority": round(float(priority), 2),
        }
        self.active_goal_id = gid
        return gid

    def complete_goal(self, title: str) -> bool:
        gid = self._gid(title)
        if gid not in self.nodes:
            return False
        self.nodes[gid]["status"] = "completed"
        if self.active_goal_id == gid:
            self.active_goal_id = self.nodes[gid].get("parent_id")
        return True

    def active_chain(self) -> List[str]:
        chain: List[str] = []
        cur = self.active_goal_id
        seen = set()
        while cur and cur in self.nodes and cur not in seen:
            seen.add(cur)
            chain.append(self.nodes[cur]["title"])
            cur = self.nodes[cur].get("parent_id")
        return list(reversed(chain))


class AttentionManager:
    """Selectively focuses cognitive resources on what matters most right now."""

    def __init__(self, workspace: "GlobalWorkspace") -> None:
        self.workspace = workspace

    def top_focus(self, k: int = 5) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        if self.workspace.active_goal:
            items.append({
                "kind": "goal",
                "target": self.workspace.active_goal,
                "score": 0.95,
                "reason": "active_goal",
            })
        for c in self.workspace.open_contradictions:
            items.append({
                "kind": "contradiction",
                "target": c.get("claim", ""),
                "claim_id": c.get("claim_id", ""),
                "score": 0.92,
                "reason": "contested_belief",
            })
        for topic, count in self.workspace.prediction_error_counts.items():
            items.append({
                "kind": "prediction_failure",
                "target": topic,
                "score": min(0.98, 0.72 + 0.08 * count),
                "reason": f"repeated_prediction_error({count})",
            })
        for u in self.workspace.weak_beliefs:
            items.append({
                "kind": "weak_belief",
                "target": u.get("claim") or u.get("topic", ""),
                "score": round(max(0.4, 1.0 - float(u.get("confidence", 0.5))), 2),
                "reason": u.get("reason", "low_confidence"),
            })
        for g in self.workspace.unknowns:
            items.append({
                "kind": "knowledge_gap",
                "target": g.get("query", ""),
                "score": 0.80,
                "reason": "unknown",
            })
        items.sort(key=lambda x: x["score"], reverse=True)
        return items[:k]


class CuriosityEngine:
    """Autonomously notices gaps, contradictions, and prediction failures, generates questions, and investigates."""

    def __init__(self, workspace: "GlobalWorkspace") -> None:
        self.workspace = workspace

    def generate_questions(self, max_questions: int = 3) -> List[Dict[str, Any]]:
        from .cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self.workspace, "mind", None), "CuriosityEngine", "generate_questions"):
            return []
        generated: List[Dict[str, Any]] = []
        for item in self.workspace.attention.top_focus(k=6):
            if len(generated) >= max_questions:
                break
            kind = item["kind"]
            target = (item.get("target") or "").strip()
            if not target or kind == "goal":
                continue
            if kind == "contradiction":
                q = f"What evidence resolves the contradiction: {target[:100]}?"
                reason = "contradiction"
            elif kind == "prediction_failure":
                q = f"Why did prediction for {target[:80]} fail?"
                reason = "prediction_error"
            elif kind == "weak_belief":
                q = f"What evidence supports or opposes: {target[:100]}?"
                reason = "low_confidence"
                q2 = f"Under what conditions does {target[:80]} hold?"
                self.workspace.add_learning_objective(q2, reason=reason, priority=float(item["score"]) - 0.05)
                generated.append({"question": q2, "reason": reason, "priority": round(float(item["score"]) - 0.05, 2)})
            else:
                q = target
                reason = "knowledge_gap"
            self.workspace.add_learning_objective(q, reason=reason, priority=float(item["score"]))
            generated.append({"question": q, "reason": reason, "priority": item["score"]})
        return generated

    def run_cycle(self, max_objectives: int = 2) -> Dict[str, Any]:
        from .cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self.workspace, "mind", None), "CuriosityEngine", "run_cycle"):
            return {"questions_generated": 0, "questions": [], "investigated": 0, "resolved": 0, "findings": []}
        questions = self.generate_questions(max_questions=max_objectives + 1)
        curiosity_report = self.workspace.pursue_curiosity(max_objectives=max_objectives)
        return {
            "questions_generated": len(questions),
            "questions": questions,
            "investigated": curiosity_report["investigated"],
            "resolved": curiosity_report["resolved"],
            "findings": curiosity_report["findings"],
        }


class StrategyAdapter:
    """Tracks cognitive strategy performance, diagnoses failures, tests alternatives, and keeps improvements."""

    STRATEGIES: Dict[str, Dict[str, Any]] = {
        "strict_local_qa": {"min_score": 0.40, "use_enriched": False, "prefer_rag": False},
        "context_enriched_qa": {"min_score": 0.30, "use_enriched": True, "prefer_rag": False},
        "associative_hybrid": {"min_score": 0.24, "use_enriched": True, "prefer_rag": True},
    }

    def __init__(self, workspace: "GlobalWorkspace") -> None:
        self.workspace = workspace
        self.active_strategy_name: str = "context_enriched_qa"
        self.stats: Dict[str, Dict[str, Any]] = {
            name: {"attempts": 0, "successes": 0, "failures": 0, "consecutive_failures": 0}
            for name in self.STRATEGIES
        }
        self.adaptation_history: List[Dict[str, Any]] = []

    @property
    def active_params(self) -> Dict[str, Any]:
        return dict(self.STRATEGIES[self.active_strategy_name])

    def success_rate(self, name: str) -> float:
        s = self.stats.get(name, {})
        att = s.get("attempts", 0)
        return (s.get("successes", 0) / att) if att > 0 else 0.5

    def record_outcome(self, success: bool, reason: str = "") -> Optional[Dict[str, Any]]:
        st = self.stats[self.active_strategy_name]
        st["attempts"] += 1
        if success:
            st["successes"] += 1
            st["consecutive_failures"] = 0
            return None
        st["failures"] += 1
        st["consecutive_failures"] += 1
        if st["consecutive_failures"] >= 2:
            return self.adapt_strategy(diagnosis=reason or "consecutive_failures")
        return None

    def adapt_strategy(self, diagnosis: str = "performance_optimization") -> Dict[str, Any]:
        """Diagnose weakness on current strategy, switch to best alternative, and log adaptation."""
        prev = self.active_strategy_name
        candidates = [name for name in self.STRATEGIES if name != prev]
        # Pick highest success_rate candidate (breaking ties in favor of broader recall/hybrid)
        candidates.sort(key=lambda n: (self.success_rate(n), 1 if n == "associative_hybrid" else 0), reverse=True)
        chosen = candidates[0]
        self.active_strategy_name = chosen
        self.stats[prev]["consecutive_failures"] = 0
        record = {
            "from": prev,
            "to": chosen,
            "diagnosis": diagnosis,
            "prev_rate": round(self.success_rate(prev), 3),
            "new_rate": round(self.success_rate(chosen), 3),
            "timestamp": time.time(),
        }
        self.adaptation_history.append(record)
        self.adaptation_history = self.adaptation_history[-25:]
        self.workspace._log_prop(f"STRATEGY_ADAPTED({prev}->{chosen}; {diagnosis})")
        return record

    def report(self) -> Dict[str, Any]:
        return {
            "active_strategy": self.active_strategy_name,
            "active_params": self.active_params,
            "stats": {
                k: {**v, "success_rate": round(self.success_rate(k), 3)}
                for k, v in self.stats.items()
            },
            "adaptations": list(self.adaptation_history[-5:]),
        }


class GlobalWorkspace:
    """Shared cognitive workspace unifying state across NoeticMind regions."""

    def __init__(self, mind: Any) -> None:
        self.mind = mind
        self.bus = CognitiveBus(max_cascade_depth=3)
        self.active_goal: Optional[str] = None
        self.salient_concepts: List[str] = []
        self.open_contradictions: List[Dict[str, Any]] = []
        self.uncertainties: Dict[str, Dict[str, Any]] = {}
        self.knowledge_gaps: List[Dict[str, Any]] = []
        self.learning_objectives: List[Dict[str, Any]] = []
        self.pending_predictions: List[Dict[str, Any]] = []
        self.prediction_error_counts: Dict[str, int] = defaultdict(int)
        self.recent_discoveries: List[Dict[str, Any]] = []
        self.last_decision: Optional[Dict[str, Any]] = None
        self.propagation_log: List[str] = []
        self.turn_propagations: List[str] = []
        self._turn_count: int = 0
        self.goal_hierarchy = GoalHierarchy()
        self.attention = AttentionManager(self)
        self.curiosity_engine = CuriosityEngine(self)
        self.strategy_adapter = StrategyAdapter(self)
        self.current_task: Dict[str, Any] = {
            "domain": None,
            "goal": None,
            "artifact_dir": None,
            "turn_age": 0,
        }
        self._wire_default_regions()

    def lock_task(self, domain: str, goal: str, artifact_dir: Optional[str] = None) -> None:
        """Lock workspace attention onto a concrete task domain (e.g. software_development)."""
        self.current_task = {
            "domain": domain,
            "goal": (goal or "").strip()[:160],
            "artifact_dir": artifact_dir,
            "turn_age": 0,
        }
        self._log_prop(f"TASK_LOCKED({domain}: {self.current_task['goal'][:40]})")

    def domain_weight(self, candidate_domain: str) -> float:
        """Apply 0.1x penalty to unrelated domains while a task focus lock is active."""
        locked = (self.current_task.get("domain") or "").lower()
        if not locked or self.current_task.get("turn_age", 0) > 6:
            return 1.0
        cand = (candidate_domain or "").lower()
        if locked == "software_development":
            allowed = (
                "software", "coding", "programming", "debug", "web", "app",
                "engineering", "architecture", "algorithm", "code", "nani_software",
            )
            return 1.0 if any(k in cand for k in allowed) else 0.1
        return 1.0 if locked in cand or cand in locked else 0.25

    @property
    def unknowns(self) -> List[Dict[str, Any]]:
        return [g for g in self.knowledge_gaps if g.get("status") == "open"]

    @property
    def unresolved_questions(self) -> List[Dict[str, Any]]:
        return [o for o in self.learning_objectives if o.get("status") == "pending"]

    @property
    def weak_beliefs(self) -> List[Dict[str, Any]]:
        return [u for u in self.uncertainties.values() if u.get("reason") != "knowledge_gap"]

    @property
    def high_uncertainty_concepts(self) -> List[str]:
        out: List[str] = []
        for u in self.uncertainties.values():
            t = str(u.get("topic", "")).strip()
            if t and t not in out:
                out.append(t)
        if hasattr(self.mind, "bayesian"):
            for cid in self.salient_concepts:
                if self.mind.bayesian.get_belief(cid, default=0.5) < 0.45 and cid not in out:
                    out.append(cid)
        return out[:15]

    def begin_turn(self) -> None:
        """Reset per-turn propagation trace at the start of a conversational turn."""
        self.turn_propagations = []
        if self.current_task.get("domain"):
            self.current_task["turn_age"] = int(self.current_task.get("turn_age", 0)) + 1
            if self.current_task["turn_age"] > 8:
                self.current_task = {"domain": None, "goal": None, "artifact_dir": None, "turn_age": 0}

    def _log_prop(self, msg: str) -> None:
        self.propagation_log.append(msg)
        if len(self.propagation_log) > 100:
            self.propagation_log = self.propagation_log[-100:]
        self.turn_propagations.append(msg)
        if len(self.turn_propagations) > 25:
            self.turn_propagations = self.turn_propagations[-40:]

    def _wire_default_regions(self) -> None:
        self.bus.subscribe(CognitiveEventType.CONCEPT_ACTIVATED, self._on_concept_activated)
        self.bus.subscribe(CognitiveEventType.GOAL_UPDATED, self._on_goal_updated)
        self.bus.subscribe(CognitiveEventType.BELIEF_UPDATED, self._on_belief_updated)
        self.bus.subscribe(CognitiveEventType.CONTRADICTION_DETECTED, self._on_contradiction_detected)
        self.bus.subscribe(CognitiveEventType.DISCOVERY_MADE, self._on_discovery_made)
        self.bus.subscribe(CognitiveEventType.PREDICTION_GENERATED, self._on_prediction_generated)
        self.bus.subscribe(CognitiveEventType.PREDICTION_ERROR, self._on_prediction_error)
        self.bus.subscribe(CognitiveEventType.DECISION_MADE, self._on_decision_made)
        self.bus.subscribe(CognitiveEventType.TURN_COMPLETED, self._on_turn_completed)
        self.bus.subscribe(CognitiveEventType.KNOWLEDGE_GAP_DETECTED, self._on_knowledge_gap_detected)
        self.bus.subscribe(CognitiveEventType.LEARNING_OBJECTIVE_CREATED, self._on_learning_objective_created)
        self.bus.subscribe(CognitiveEventType.CLAIM_CLASSIFICATION, self._on_claim_classification)
        self.bus.subscribe(CognitiveEventType.INTENT_SELECTED, self._on_intent_selected)
        self.bus.subscribe(CognitiveEventType.PROTECTED_MEMORY_CHECK, self._on_protected_memory_check)
        self.bus.subscribe(CognitiveEventType.GOVERNANCE_CHECK, self._on_governance_check)
        self.bus.subscribe(CognitiveEventType.COUNTERFACTUAL_SIMULATION, self._on_counterfactual_simulation)
        self.bus.subscribe(CognitiveEventType.SECURITY_GATE_CHECK, self._on_security_gate_check)
        self.bus.subscribe(CognitiveEventType.EXECUTIVE_ATTENTION_ALLOCATED, self._on_executive_attention_allocated)
        self.bus.subscribe(CognitiveEventType.CONCEPT_SYNTHESIZED, self._on_concept_synthesized)
        self.bus.subscribe(CognitiveEventType.CRITIC_EVALUATION, self._on_critic_evaluation)
        self.bus.subscribe(CognitiveEventType.CONFLICT_RESOLVED, self._on_conflict_resolved)
        self.bus.subscribe(CognitiveEventType.INFLUENCE_VERIFIED, self._on_influence_verified)
        self.bus.subscribe(CognitiveEventType.COGNITIVE_CRITIC_EVALUATED, self._on_cognitive_critic_evaluated)
        self.bus.subscribe(CognitiveEventType.GOAL_CYCLE_EXECUTED, self._on_goal_cycle_executed)
        self.bus.subscribe(CognitiveEventType.UTILITY_EVALUATED, self._on_utility_evaluated)
        self.bus.subscribe(CognitiveEventType.SIMULATION_ACCURACY_SCORED, self._on_simulation_accuracy_scored)
        self.bus.subscribe(CognitiveEventType.KNOWLEDGE_CONSOLIDATED, self._on_knowledge_consolidated)
        self.bus.subscribe(CognitiveEventType.CAUSAL_INFERENCE_RUN, self._on_causal_inference_run)
        self.bus.subscribe(CognitiveEventType.RESPONSE_HUMANIZED, self._on_response_humanized)
        self.bus.subscribe(CognitiveEventType.SEMANTIC_FRAME_EXTRACTED, self._on_semantic_frame_extracted)
        self.bus.subscribe(CognitiveEventType.PROMPT_DECOMPOSED, self._on_prompt_decomposed)
        self.bus.subscribe(CognitiveEventType.TASK_INTERPRETED, self._on_task_interpreted)
        self.bus.subscribe(CognitiveEventType.EXPERIENCE_LEARNED, self._on_experience_learned)
        self.bus.subscribe(CognitiveEventType.SOCIAL_EMOTIONAL_REASONED, self._on_social_emotional_reasoned)
        self.bus.subscribe(CognitiveEventType.RETRIEVAL_FILTERED, self._on_retrieval_filtered)
        self.bus.subscribe(CognitiveEventType.ANSWER_REJECTED, self._on_answer_rejected)
        self.bus.subscribe(CognitiveEventType.SUBSYSTEM_SELECTED, self._on_subsystem_selected)
        self.bus.subscribe(CognitiveEventType.HYPOTHESIS_SIMULATED, self._on_hypothesis_simulated)
        self.bus.subscribe(CognitiveEventType.CONSTRAINT_DESIGN_SYNTHESIZED, self._on_constraint_design_synthesized)
        self.bus.subscribe(CognitiveEventType.CREATIVE_SYNTHESIS_GENERATED, self._on_creative_synthesis_generated)
        self.bus.subscribe(CognitiveEventType.EXPERIENCE_RECORDED, self._on_experience_recorded)
        self.bus.subscribe(CognitiveEventType.UNCERTAINTY_QUANTIFIED, self._on_uncertainty_quantified)
        self.bus.subscribe(CognitiveEventType.CURATED_KNOWLEDGE_INGESTED, self._on_curated_knowledge_ingested)
        self.bus.subscribe(CognitiveEventType.REASONING_FALLBACK_ACTIVATED, self._on_reasoning_fallback_activated)

    def _on_reasoning_fallback_activated(self, event: CognitiveEvent) -> None:
        eng = event.payload.get("engine", "independent_reasoning")
        self._log_prop(f"REASONING_FALLBACK_ACTIVATED(engine={eng})")

    def _on_constraint_design_synthesized(self, event: CognitiveEvent) -> None:
        subj = event.payload.get("subject", "material")
        prods = event.payload.get("products", 0)
        self._log_prop(f"CONSTRAINT_DESIGN_SYNTHESIZED(subject={subj}, products={prods})")

    def _on_creative_synthesis_generated(self, event: CognitiveEvent) -> None:
        kind = event.payload.get("kind", "creative")
        cnt = event.payload.get("count", 0)
        self._log_prop(f"CREATIVE_SYNTHESIS_GENERATED(kind={kind}, count={cnt})")

    def _on_experience_recorded(self, event: CognitiveEvent) -> None:
        dom = event.payload.get("domain", "general")
        strat = event.payload.get("strategy", "general")
        self._log_prop(f"EXPERIENCE_RECORDED(domain={dom}, strategy={strat})")

    def _on_uncertainty_quantified(self, event: CognitiveEvent) -> None:
        epi = event.payload.get("epistemic", 0.0)
        ale = event.payload.get("aleatoric", 0.0)
        dec = event.payload.get("decision", "ANSWER")
        self._log_prop(f"UNCERTAINTY_QUANTIFIED(epistemic={epi}, aleatoric={ale}, decision={dec})")

    def _on_curated_knowledge_ingested(self, event: CognitiveEvent) -> None:
        tier = event.payload.get("source_tier", "curated")
        edges = event.payload.get("edges_added", 0)
        contras = len(event.payload.get("contradictions_flagged", []) or [])
        self._log_prop(f"CURATED_KNOWLEDGE_INGESTED(tier={tier}, edges={edges}, contradictions={contras})")

    def _on_hypothesis_simulated(self, event: CognitiveEvent) -> None:
        win = event.payload.get("winner", "")
        cnt = event.payload.get("count", 0)
        self._log_prop(f"HYPOTHESIS_SIMULATED(count={cnt}, winner={win})")

    def _on_retrieval_filtered(self, event: CognitiveEvent) -> None:
        kept = event.payload.get("kept", 0)
        dropped = event.payload.get("dropped", 0)
        self._log_prop(f"RETRIEVAL_FILTERED(kept={kept}, dropped={dropped})")

    def _on_answer_rejected(self, event: CognitiveEvent) -> None:
        reason = event.payload.get("reason", "low_quality")
        self._log_prop(f"ANSWER_REJECTED(reason={reason})")

    def _on_subsystem_selected(self, event: CognitiveEvent) -> None:
        sub = event.payload.get("subsystem", "unknown")
        self._log_prop(f"SUBSYSTEM_SELECTED(subsystem={sub})")

    def _on_social_emotional_reasoned(self, event: CognitiveEvent) -> None:
        emo = event.payload.get("emotion", "neutral")
        soc = event.payload.get("social", False)
        self._log_prop(f"SOCIAL_EMOTIONAL_REASONED(emotion={emo}, social={soc})")

    def _on_experience_learned(self, event: CognitiveEvent) -> None:
        val = event.payload.get("valence", "neutral")
        edges = event.payload.get("causal_links", 0)
        self._log_prop(f"EXPERIENCE_LEARNED(valence={val}, causal_links={edges})")

    def _on_task_interpreted(self, event: CognitiveEvent) -> None:
        tt = event.payload.get("task_type", "CONVERSATIONAL_QA")
        tm = event.payload.get("turn_mode", "REASONING")
        self._log_prop(f"TASK_INTERPRETED(type={tt}, mode={tm})")

    def _on_prompt_decomposed(self, event: CognitiveEvent) -> None:
        parts = event.payload.get("parts", 1)
        comp = event.payload.get("complexity", 0.0)
        self._log_prop(f"PROMPT_DECOMPOSED(parts={parts}, complexity={comp})")

    def _on_semantic_frame_extracted(self, event: CognitiveEvent) -> None:
        ft = event.payload.get("frame_type", "GENERAL_QUERY")
        tm = event.payload.get("turn_mode", "REASONING")
        self._log_prop(f"SEMANTIC_FRAME_EXTRACTED(type={ft}, mode={tm})")

    def _on_response_humanized(self, event: CognitiveEvent) -> None:
        scrubbed = event.payload.get("scrubbed", False)
        self._log_prop(f"RESPONSE_HUMANIZED(scrubbed={scrubbed})")

    def _on_causal_inference_run(self, event: CognitiveEvent) -> None:
        inv = event.payload.get("intervention") or "cause"
        hops = event.payload.get("hops", 0)
        self._log_prop(f"CAUSAL_INFERENCE_RUN(do={inv}, hops={hops})")

    def _on_knowledge_consolidated(self, event: CognitiveEvent) -> None:
        prom = event.payload.get("drafts_promoted", 0)
        eps = event.payload.get("episodes_linked", 0)
        self._log_prop(f"KNOWLEDGE_CONSOLIDATED(drafts_promoted={prom}, episodes_linked={eps})")

    def _on_simulation_accuracy_scored(self, event: CognitiveEvent) -> None:
        sim_id = event.payload.get("sim_id") or "sim"
        acc = event.payload.get("accuracy", 0.0)
        cal = event.payload.get("calibration", 0.0)
        self._log_prop(f"SIMULATION_ACCURACY_SCORED(sim={sim_id}, acc={acc}, cal={cal})")

    def _on_utility_evaluated(self, event: CognitiveEvent) -> None:
        action = event.payload.get("action") or "action"
        util = event.payload.get("utility", 0.0)
        vetoed = event.payload.get("vetoed", False)
        self._log_prop(f"UTILITY_EVALUATED(action={action}, utility={util}, vetoed={vetoed})")

    def _on_goal_cycle_executed(self, event: CognitiveEvent) -> None:
        goal = event.payload.get("goal") or "goal"
        pct = event.payload.get("progress_pct", 0.0)
        self._log_prop(f"GOAL_CYCLE_EXECUTED(goal={goal}, progress={pct}%)")

    def _on_cognitive_critic_evaluated(self, event: CognitiveEvent) -> None:
        verdict = event.payload.get("verdict") or "ACCEPT"
        conf = event.payload.get("confidence", 0.0)
        self._log_prop(f"COGNITIVE_CRITIC_EVALUATED(verdict={verdict}, conf={conf})")

    def _on_influence_verified(self, event: CognitiveEvent) -> None:
        verdict = event.payload.get("verdict") or "ALLOW"
        target = event.payload.get("target") or "core"
        self._log_prop(f"INFLUENCE_VERIFIED({verdict}, target={target})")

    def _on_conflict_resolved(self, event: CognitiveEvent) -> None:
        rule = event.payload.get("rule") or "resolved"
        self._log_prop(f"CONFLICT_RESOLVED({rule})")

    def _on_concept_synthesized(self, event: CognitiveEvent) -> None:
        name = event.payload.get("concept") or "AbstractConcept"
        self._log_prop(f"CONCEPT_SYNTHESIZED({name})")

    def _on_critic_evaluation(self, event: CognitiveEvent) -> None:
        winner = event.payload.get("winner") or ""
        score = event.payload.get("score", 0.0)
        band = event.payload.get("band") or "Likely"
        self._log_prop(f"CRITIC_EVALUATION(winner={winner}, score={score}, band={band})")

    def _on_executive_attention_allocated(self, event: CognitiveEvent) -> None:
        mode = event.payload.get("mode") or "GENERAL"
        budget = event.payload.get("budget", 0)
        self._log_prop(f"EXECUTIVE_ATTENTION_ALLOCATED(mode={mode}, budget={budget})")

    def _on_security_gate_check(self, event: CognitiveEvent) -> None:
        lane = event.payload.get("lane") or "GENERAL"
        allow_assoc = bool(event.payload.get("allow_associative_retrieval", True))
        self.security_associative_lock = not allow_assoc
        self._log_prop(f"SECURITY_GATE_CHECK(lane={lane}, assoc_lock={self.security_associative_lock})")

    def _on_intent_selected(self, event: CognitiveEvent) -> None:
        intent = event.payload.get("intent") or "UNKNOWN"
        score = event.payload.get("score", 0.0)
        self._log_prop(f"INTENT_SELECTED({intent}, score={score})")

    def _on_claim_classification(self, event: CognitiveEvent) -> None:
        summary = event.payload.get("summary") or "classified"
        self._log_prop(f"CLAIM_CLASSIFICATION({summary})")

    def _on_protected_memory_check(self, event: CognitiveEvent) -> None:
        item_id = event.payload.get("item_id") or "core"
        protected = event.payload.get("protected", False)
        self._log_prop(f"PROTECTED_MEMORY_CHECK({item_id}, protected={protected})")

    def _on_governance_check(self, event: CognitiveEvent) -> None:
        verdict = event.payload.get("verdict") or "checked"
        tier = event.payload.get("source_tier") or "user_text"
        self._log_prop(f"GOVERNANCE_CHECK(tier={tier}, {verdict})")

    def _on_counterfactual_simulation(self, event: CognitiveEvent) -> None:
        promoted = event.payload.get("promoted", False)
        self._log_prop(f"COUNTERFACTUAL_SIMULATION(isolated=True, promoted={promoted})")

    def _on_concept_activated(self, event: CognitiveEvent) -> None:
        if getattr(self, "security_associative_lock", False):
            return
        cid = event.payload.get("concept_id")
        if not cid:
            return
        if hasattr(self.mind, "executive"):
            node = self.mind.memory.lattice.nodes.get(cid) if hasattr(self.mind, "memory") else None
            label = node.label if node is not None else str(event.payload.get("label", ""))
            domain = node.domain if node is not None else str(event.payload.get("domain", ""))
            admitted, _reason = self.mind.executive.admit_activation(cid, concept_label=label, domain=domain)
            if not admitted:
                return
        if cid in self.salient_concepts:
            self.salient_concepts.remove(cid)
        self.salient_concepts.insert(0, cid)
        self.salient_concepts = self.salient_concepts[:10]
        if hasattr(self.mind, "memory") and cid in self.mind.memory.lattice.nodes:
            self.mind.memory.push_working_memory(cid)
        self._log_prop(f"CONCEPT_ACTIVATED({cid}) -> working_memory")

    def _on_goal_updated(self, event: CognitiveEvent) -> None:
        goal = (event.payload.get("goal") or "").strip()
        if not goal:
            return
        parent = event.payload.get("parent_goal") or (self.active_goal if event.payload.get("as_subgoal") else None)
        self.goal_hierarchy.set_goal(goal, parent_title=parent)
        self.active_goal = goal
        if hasattr(self.mind, "language") and hasattr(self.mind.language, "context_window"):
            self.mind.language.context_window.active_goal = goal
        # Keep the executive's goal stack aligned with the workspace hierarchy.
        # Without this, ``mind.set_goal`` updated the workspace while
        # ``executive.current_goal_title()`` kept reporting an older goal.
        executive = getattr(self.mind, "executive", None)
        if executive is not None:
            try:
                current = executive.current_goal_title()
                if parent:
                    if current and current.lower() == str(parent).lower():
                        executive.add_subgoal(goal)
                    elif current is None:
                        executive.set_goal(parent)
                        executive.add_subgoal(goal)
                elif not current or current.lower() != goal.lower():
                    executive.set_goal(goal)
            except Exception:
                pass
        self._log_prop(f"GOAL_UPDATED('{goal[:40]}') -> workspace+context+executive")

    def _on_belief_updated(self, event: CognitiveEvent) -> None:
        claim_id = event.payload.get("claim_id", "")
        claim = event.payload.get("claim", "")
        status = event.payload.get("status", "")
        confidence = float(event.payload.get("confidence", 0.5))
        stance = epistemic_stance(confidence)
        if claim_id:
            if confidence < 0.65 or status in ("contested", "uncertain", "refuted"):
                self.uncertainties[claim_id] = {
                    "topic": claim_id,
                    "claim": claim[:140],
                    "confidence": round(confidence, 3),
                    "stance": stance,
                    "reason": status or "low_confidence",
                }
                if len(self.uncertainties) > 30:
                    oldest = next(iter(self.uncertainties))
                    del self.uncertainties[oldest]
                if status in ("uncertain", "contested") and claim:
                    self.add_learning_objective(
                        topic=claim[:100],
                        reason="contested_belief" if status == "contested" else "low_confidence",
                        priority=0.85 if status == "contested" else 0.65,
                    )
            else:
                self.uncertainties.pop(claim_id, None)
            if (status == "refuted" or confidence <= 0.25) and hasattr(self.mind, "governance"):
                self.mind.governance.quarantine(
                    claim_id,
                    reason=f"belief_{status or 'low_confidence'}",
                    actor="workspace",
                )

        if status == "contested":
            self.bus.emit(
                CognitiveEventType.CONTRADICTION_DETECTED,
                source="world_state",
                payload=event.payload,
            )
        elif claim_id:
            self.open_contradictions = [c for c in self.open_contradictions if c.get("claim_id") != claim_id]
        label = status or f"{confidence:.2f}"
        self._log_prop(f"BELIEF_UPDATED({claim_id}:{label})")

    def _on_contradiction_detected(self, event: CognitiveEvent) -> None:
        claim_id = event.payload.get("claim_id", "")
        claim = event.payload.get("claim", "")
        if claim_id and not any(c.get("claim_id") == claim_id for c in self.open_contradictions):
            self.open_contradictions.append({
                "claim_id": claim_id,
                "claim": claim[:160],
                "domain": event.payload.get("domain", "general"),
            })
            self.open_contradictions = self.open_contradictions[-15:]
        if hasattr(self.mind, "metacognition") and hasattr(self.mind.metacognition, "record_event"):
            from .metacognition.state_events import CognitiveEventType as MetaEventType
            self.mind.metacognition.record_event(
                MetaEventType.DISSONANCE_DETECTED,
                f"Contested belief detected: {claim[:100]}",
                details={"claim_id": claim_id},
                entropy_impact=0.15,
                salience=0.85,
            )
        self._log_prop(f"CONTRADICTION_DETECTED({claim_id}) -> metacognition+workspace")

    def _on_discovery_made(self, event: CognitiveEvent) -> None:
        summary = (event.payload.get("summary") or "").strip()
        concept_ids = list(event.payload.get("concept_ids") or [])
        confidence = float(event.payload.get("confidence", 0.78))
        if summary:
            self.recent_discoveries.append({"summary": summary[:180], "concept_ids": concept_ids})
            self.recent_discoveries = self.recent_discoveries[-15:]
            if hasattr(self.mind, "world_state") and event.source != "world_state":
                self.mind.world_state.record_claim(
                    summary,
                    epistemic_type="INFERENCE",
                    source=f"Discovery ({event.source})",
                    confidence=confidence,
                    category="discovery",
                    domain=event.payload.get("domain", "general"),
                )
        for cid in concept_ids[:3]:
            if hasattr(self.mind, "bayesian"):
                self.mind.bayesian.update(cid, supports=True)
            if hasattr(self.mind, "memory") and cid in self.mind.memory.lattice.nodes:
                self.mind.memory.push_working_memory(cid)
            if hasattr(self.mind, "language") and hasattr(self.mind.language, "context_window"):
                node = self.mind.memory.lattice.nodes.get(cid) if hasattr(self.mind, "memory") else None
                if node:
                    self.mind.language.context_window.update_situation(
                        grounded_concepts=[(node.id, node.label, node.domain, 1.4)]
                    )
        self._log_prop(f"DISCOVERY_MADE({len(concept_ids)} concepts) -> world_state+bayesian+memory+context")

    def _on_prediction_generated(self, event: CognitiveEvent) -> None:
        if hasattr(self.mind, "executive") and self.mind.executive.current_plan.suppress_background_spreading:
            return
        pred = {
            "id": event.payload.get("prediction_id", f"pred_{len(self.pending_predictions)+1}"),
            "topic": event.payload.get("topic", ""),
            "expected": event.payload.get("expected", ""),
            "confidence": float(event.payload.get("confidence", 0.7)),
        }
        self.pending_predictions.append(pred)
        self.pending_predictions = self.pending_predictions[-15:]
        self._log_prop(f"PREDICTION_GENERATED({pred['id']})")

    def _on_prediction_error(self, event: CognitiveEvent) -> None:
        topic = event.payload.get("topic", "")
        expected = event.payload.get("expected", "")
        observed = event.payload.get("observed", "")
        concept_id = event.payload.get("concept_id") or topic
        if topic or concept_id:
            self.prediction_error_counts[str(topic or concept_id)] += 1
        if concept_id and hasattr(self.mind, "bayesian"):
            self.mind.bayesian.update(concept_id, supports=False)
        if hasattr(self.mind, "metacognition") and hasattr(self.mind.metacognition, "record_event"):
            from .metacognition.state_events import CognitiveEventType as MetaEventType
            self.mind.metacognition.record_event(
                MetaEventType.BELIEF_REVISED,
                f"Prediction error: expected '{expected}' but observed '{observed}'",
                details={"topic": topic},
                entropy_impact=0.1,
                salience=0.8,
            )
        if hasattr(self.mind, "world_state") and expected and observed:
            self.mind.world_state.record_claim(
                f"Prediction revision for {topic or 'observation'}: observed '{observed}' instead of '{expected}'.",
                epistemic_type="INFERENCE",
                source="PredictionErrorMonitor",
                confidence=0.72,
                category="prediction_error",
            )
        self._log_prop(f"PREDICTION_ERROR({topic}) -> bayesian+metacognition+world_state")
        self.strategy_adapter.record_outcome(False, reason=f"prediction_error:{topic}")

    def _on_decision_made(self, event: CognitiveEvent) -> None:
        self.last_decision = dict(event.payload)
        chosen = event.payload.get("chosen_id") or event.payload.get("goal") or ""
        if chosen and hasattr(self.mind, "language") and hasattr(self.mind.language, "context_window"):
            self.mind.language.context_window.update_situation(
                facts=[f"Decided on {chosen}: {event.payload.get('rationale', '')[:100]}".strip(": ")]
            )
        if chosen and hasattr(self.mind, "memory"):
            self.mind.memory.record_episode(
                context_cue=f"decision:{chosen[:60]}",
                narrative=f"Cognitive decision: {chosen}",
                focal_concepts=[c for c in [chosen] if c in self.mind.memory.lattice.nodes],
                outcomes={"status": "decided"},
            )
        self._log_prop(f"DECISION_MADE({chosen}) -> context+episodic_memory")

    def _on_turn_completed(self, event: CognitiveEvent) -> None:
        # Phase 3: Lightweight post-turn consolidation across brain regions
        self._turn_count += 1
        if hasattr(self.mind, "language") and hasattr(self.mind.language, "context_window"):
            cw = self.mind.language.context_window
            if cw.active_goal and not self.active_goal:
                self.active_goal = cw.active_goal
            self.salient_concepts = list(cw.active_topic_ids or self.salient_concepts)[:10]

        suppress_spread = (
            getattr(self, "security_associative_lock", False)
            or (hasattr(self.mind, "executive") and self.mind.executive.current_plan.suppress_background_spreading)
        )
        if suppress_spread:
            self.security_associative_lock = False
        else:
            self.consolidate_turn()
        if hasattr(self.mind, "executive"):
            self.mind.executive.end_turn()
        self._log_prop(f"TURN_COMPLETED(salient={len(self.salient_concepts)})")

    def consolidate_turn(self) -> Dict[str, int]:
        """Run bounded post-turn consolidation: priming, contradiction scan, bridge synthesis, and cleanup."""
        primed = 0
        bridges = 0
        contradictions_flagged = 0

        # 1. Spreading-activation pre-warming from salient concepts
        if hasattr(self.mind, "memory") and self.salient_concepts:
            cues = {
                cid: 1.0
                for cid in self.salient_concepts[:3]
                if cid in self.mind.memory.lattice.nodes
            }
            if cues:
                hits = self.mind.memory.retrieve_associative(cues=cues, top_k=3)
                primed = len(hits)

            # 2. Cross-concept associative bridge if top 2 salient concepts lack a direct edge
            valid = [cid for cid in self.salient_concepts[:2] if cid in self.mind.memory.lattice.nodes]
            if len(valid) == 2 and valid[0] != valid[1]:
                a_id, b_id = valid[0], valid[1]
                existing = self.mind.memory.lattice.out_edges.get(a_id, [])
                if not any(e.target == b_id for e in existing):
                    self.mind.memory.connect(a_id, b_id, "co_consolidated", weight=0.45)
                    bridges += 1
                    self._log_prop(f"CONSOLIDATION_BRIDGE({a_id}<->{b_id})")

        # 3. Contradiction scan against WorldStateModel beliefs touching salient concepts
        if hasattr(self.mind, "world_state") and self.salient_concepts:
            salient_labels = {
                self.mind.memory.lattice.nodes[cid].label.lower()
                for cid in self.salient_concepts[:4]
                if hasattr(self.mind, "memory") and cid in self.mind.memory.lattice.nodes
            }
            for claim_id, belief in list(self.mind.world_state.beliefs.items()):
                if belief.get("status") == "contested":
                    claim_text = str(belief.get("claim", "")).lower()
                    if any(lbl in claim_text for lbl in salient_labels):
                        if not any(c.get("claim_id") == claim_id for c in self.open_contradictions):
                            self.open_contradictions.append({
                                "claim_id": claim_id,
                                "claim": str(belief.get("claim", ""))[:160],
                                "domain": belief.get("domain", "general"),
                            })
                            contradictions_flagged += 1

        # 4. Periodic lattice sanitization every 10 turns
        if self._turn_count % 10 == 0 and hasattr(self.mind, "memory"):
            self.mind.memory.lattice.sanitize()

        return {"primed": primed, "bridges": bridges, "contradictions_flagged": contradictions_flagged}

    def add_learning_objective(self, topic: str, reason: str = "curiosity", priority: float = 0.7) -> None:
        """Queue an autonomous curiosity objective if not already pending."""
        clean = (topic or "").strip()[:140]
        if not clean:
            return
        if any(obj.get("topic", "").lower() == clean.lower() and obj.get("status") == "pending" for obj in self.learning_objectives):
            return
        self.learning_objectives.append({
            "topic": clean,
            "reason": reason,
            "priority": round(float(priority), 2),
            "status": "pending",
            "created_at": time.time(),
        })
        self.learning_objectives.sort(key=lambda x: x.get("priority", 0.0), reverse=True)
        self.learning_objectives = self.learning_objectives[:20]

    def _on_knowledge_gap_detected(self, event: CognitiveEvent) -> None:
        query = (event.payload.get("query") or event.payload.get("topic") or "").strip()
        if not query:
            return
        if not any(g.get("query", "").lower() == query.lower() for g in self.knowledge_gaps):
            self.knowledge_gaps.append({
                "query": query[:160],
                "domain": event.payload.get("domain", "general"),
                "status": "open",
            })
            self.knowledge_gaps = self.knowledge_gaps[-20:]
        self.uncertainties[f"gap:{query[:60].lower()}"] = {
            "topic": query[:100],
            "claim": f"Unknown: {query[:120]}",
            "confidence": 0.15,
            "stance": "unknown",
            "reason": "knowledge_gap",
        }
        self.bus.emit(
            CognitiveEventType.LEARNING_OBJECTIVE_CREATED,
            source="curiosity",
            payload={"topic": query, "reason": "knowledge_gap", "priority": 0.8},
        )
        self._log_prop(f"KNOWLEDGE_GAP_DETECTED('{query[:40]}')")
        self.strategy_adapter.record_outcome(False, reason="knowledge_gap")

    def _on_learning_objective_created(self, event: CognitiveEvent) -> None:
        topic = (event.payload.get("topic") or "").strip()
        if topic:
            self.add_learning_objective(
                topic=topic,
                reason=event.payload.get("reason", "curiosity"),
                priority=float(event.payload.get("priority", 0.7)),
            )
            self._log_prop(f"LEARNING_OBJECTIVE_CREATED('{topic[:40]}')")

    def pursue_curiosity(self, max_objectives: int = 2) -> Dict[str, Any]:
        """Autonomously investigate pending learning objectives to reduce uncertainty and gaps."""
        investigated = 0
        resolved = 0
        findings: List[str] = []

        for obj in self.learning_objectives:
            if investigated >= max_objectives:
                break
            if obj.get("status") != "pending":
                continue
            topic = obj["topic"]
            investigated += 1
            answer = None
            source_name = None

            if hasattr(self.mind, "qa_index"):
                hit = self.mind.qa_index.search_qa(topic, min_score=0.28)
                if hit:
                    answer = hit["a"]
                    source_name = f"QAIndex ({hit.get('source', 'local')})"

            if not answer and hasattr(self.mind, "rag_index"):
                rag_hits = self.mind.rag_index.search(topic, top_k=1)
                if rag_hits:
                    answer = rag_hits[0][1]
                    source_name = f"RAG ({rag_hits[0][0]})"

            if not answer and getattr(getattr(self.mind, "permissions", None), "allow_network", False):
                if hasattr(self.mind, "internet_retriever"):
                    res = self.mind.internet_retriever.search_answer_fallback(topic)
                    if res:
                        answer, source_name, _ = res

            if answer:
                obj["status"] = "resolved"
                obj["finding"] = answer[:220]
                resolved += 1
                findings.append(f"{topic}: {answer[:140]}")
                for gap in self.knowledge_gaps:
                    if gap.get("query", "").lower() == topic.lower():
                        gap["status"] = "resolved"
                self.uncertainties.pop(f"gap:{topic[:60].lower()}", None)
                self.bus.emit(
                    CognitiveEventType.DISCOVERY_MADE,
                    source=source_name or "curiosity",
                    payload={
                        "summary": f"Curiosity resolved '{topic}': {answer[:180]}",
                        "concept_ids": list(self.salient_concepts[:2]),
                        "confidence": 0.78,
                    },
                )
                self.strategy_adapter.record_outcome(True, reason="curiosity_resolved")
            else:
                obj["status"] = "deferred"
                self.strategy_adapter.record_outcome(False, reason="curiosity_miss")

        return {"investigated": investigated, "resolved": resolved, "findings": findings}

    def form_abstract_concepts(
        self,
        min_cluster_size: int = 3,
        max_new: int = 2,
        target_domain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Autonomously cluster co-occurring/same-domain concrete instances into new abstract category nodes."""
        if not hasattr(self.mind, "memory"):
            return []
        from .memory.models import AbstractionLevel
        lattice = self.mind.memory.lattice
        by_domain: Dict[str, List[Any]] = defaultdict(list)
        for node in lattice.all_nodes():
            if node.id.startswith(("evidence_", "belief_", "src_", "sem_", "cat_")):
                continue
            if target_domain and node.domain != target_domain:
                continue
            if node.abstraction_level in (AbstractionLevel.SENSORY, AbstractionLevel.CATEGORICAL):
                has_is_a = any(e.relation == "is_a" for e in lattice.out_edges.get(node.id, []))
                if not has_is_a:
                    by_domain[node.domain].append(node)

        formed: List[Dict[str, Any]] = []
        for domain, members in by_domain.items():
            if len(formed) >= max_new:
                break
            if len(members) < min_cluster_size:
                continue
            cat_id = f"cat_{re.sub(r'[^a-z0-9]+', '_', domain.lower()).strip('_')}"
            if cat_id in lattice.nodes:
                continue
            cat_label = f"{domain.replace('_', ' ').title()} Category"
            self.mind.perceive_concept(
                cat_id,
                cat_label,
                domain=domain,
                level=AbstractionLevel.SCHEMA,
                properties={"aliases": [cat_label.lower()], "source": "autonomous_concept_formation"},
                focus=False,
            )
            linked_labels: List[str] = []
            for m in members[:6]:
                self.mind.link(m.id, cat_id, "is_a", weight=0.85, is_hierarchical=True)
                linked_labels.append(m.label)
            summary = f"Formed abstract category '{cat_label}' generalizing {len(linked_labels)} instances ({', '.join(linked_labels[:3])})."
            formed.append({"category_id": cat_id, "label": cat_label, "members": linked_labels})
            self.bus.emit(
                CognitiveEventType.DISCOVERY_MADE,
                source="concept_formation",
                payload={"summary": summary, "concept_ids": [cat_id], "confidence": 0.84, "domain": domain},
            )
        return formed

    def self_detected_limitations(self) -> List[str]:
        """Diagnose architectural and epistemic limitations from live workspace telemetry."""
        limits: List[str] = []
        if self.open_contradictions:
            limits.append(f"{len(self.open_contradictions)} unresolved contradiction(s) remain in WorldStateModel")
        if self.weak_beliefs:
            limits.append(f"{len(self.weak_beliefs)} weak belief(s) need supporting or refuting evidence")
        if self.unknowns:
            limits.append(f"{len(self.unknowns)} open knowledge gap(s) have not yet been resolved")
        if not self.strategy_adapter.adaptation_history:
            limits.append("limited strategy adaptation history (0 strategy switches evaluated yet)")
        if not self.recent_discoveries:
            limits.append("no autonomous cross-domain discoveries or new category abstractions formed in this session yet")
        if not limits:
            limits.append("autonomous category abstraction formation across instances is still limited")
        return limits

    def summary(self) -> Dict[str, Any]:
        pending_objs = sum(1 for o in self.learning_objectives if o.get("status") == "pending")
        open_gaps = sum(1 for g in self.knowledge_gaps if g.get("status") == "open")
        return {
            "active_goal": self.active_goal,
            "salient_concepts": list(self.salient_concepts),
            "open_contradictions": len(self.open_contradictions),
            "uncertainties": len(self.uncertainties),
            "knowledge_gaps": open_gaps,
            "learning_objectives": pending_objs,
            "active_strategy": self.strategy_adapter.active_strategy_name,
            "pending_predictions": len(self.pending_predictions),
            "recent_discoveries": len(self.recent_discoveries),
            "last_decision": self.last_decision,
            "recent_propagations": self.propagation_log[-6:],
        }
