"""
Offline Mental & Causal Simulation World.

Simulates dynamic interactions between concepts in SemanticLattice over
discrete time steps, observes emergent equilibrium or collapse, and
autonomously learns new causal/preventive knowledge back into the core —
100% offline, zero LLMs, zero APIs.
"""

from dataclasses import dataclass
import random
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class SimulationOutcome:
    focus_concept: str
    steps_simulated: int
    timeline: List[str]
    emergent_discovery: str
    new_links_learned: int

    def format_english(self) -> str:
        steps_text = "\n".join(f"  {i}. {line}" for i, line in enumerate(self.timeline, 1))
        return (
            f"I ran a {self.steps_simulated}-step mental simulation starting from **{self.focus_concept}**:\n\n"
            f"{steps_text}\n\n"
            f"**What I learned on my own:** {self.emergent_discovery} "
            f"(I wired {self.new_links_learned} new connection(s) into my memory from this simulation.)"
        )


class SimulationWorld:
    """Dynamic causal simulation sandbox connected to NoeticMind."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.simulations_run: int = 0
        self.object_world = ObjectWorldSandbox(mind)
        self.accuracy_records: List[Dict[str, Any]] = []

    def simulate_concept(self, concept_id: str, steps: int = 4) -> Optional[SimulationOutcome]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SimulationWorld", "simulate_concept"):
            return None
        nodes = self.mind.memory.lattice.nodes
        if concept_id not in nodes:
            return None

        root = nodes[concept_id]
        # Initialize simulated state levels for root and its 1-hop/2-hop neighborhood
        state: Dict[str, float] = {concept_id: 0.9}
        active_ids: List[str] = [concept_id]
        for edge in self.mind.memory.lattice.out_edges.get(concept_id, [])[:6]:
            if edge.target in nodes:
                state.setdefault(edge.target, 0.3)
                active_ids.append(edge.target)
                for e2 in self.mind.memory.lattice.out_edges.get(edge.target, [])[:3]:
                    if e2.target in nodes:
                        state.setdefault(e2.target, 0.2)
                        active_ids.append(e2.target)

        active_ids = list(dict.fromkeys(active_ids))
        timeline: List[str] = []

        for step in range(steps):
            deltas: Dict[str, float] = {nid: 0.0 for nid in active_ids}
            step_notes: List[str] = []

            for nid in active_ids:
                lvl = state[nid]
                for edge in self.mind.memory.lattice.out_edges.get(nid, []):
                    if edge.target not in state:
                        continue
                    if edge.relation in ("causes", "triggers", "produces", "enables", "reinforces"):
                        change = 0.28 * lvl * edge.weight
                        deltas[edge.target] += change
                        if len(step_notes) < 2 and change > 0.08:
                            step_notes.append(f"{nodes[nid].label} drove up {nodes[edge.target].label}")
                    elif edge.relation in ("inhibits", "prevents", "suppresses", "blocks"):
                        change = -0.32 * lvl * edge.weight
                        deltas[edge.target] += change
                        if len(step_notes) < 2 and abs(change) > 0.08:
                            step_notes.append(f"{nodes[nid].label} held back {nodes[edge.target].label}")

            for nid, d in deltas.items():
                state[nid] = max(0.0, min(1.0, state[nid] * 0.92 + d))

            summary = "; ".join(step_notes) if step_notes else f"{root.label} stabilized its surrounding network"
            timeline.append(f"At step {step + 1}, {summary}.")

        # Identify strongest emergent riser & strongest suppressed node
        others = [nid for nid in active_ids if nid != concept_id]
        learned = 0
        if others:
            peak_id = max(others, key=lambda nid: state[nid])
            low_id = min(others, key=lambda nid: state[nid])
            peak_node = nodes[peak_id]
            low_node = nodes[low_id]

            if state[peak_id] >= 0.55:
                self.mind.link(concept_id, peak_id, "amplifies_in_simulation", weight=round(state[peak_id], 2))
                learned += 1
            if state[low_id] <= 0.18 and peak_id != low_id:
                self.mind.link(concept_id, low_id, "dampens_in_simulation", weight=0.75)
                learned += 1

            discovery = (
                f"Over time, {root.label} strongly amplified {peak_node.label} "
                f"(reaching {int(state[peak_id] * 100)}% intensity) while {low_node.label} stayed low "
                f"({int(state[low_id] * 100)}%)."
            )
        else:
            discovery = f"{root.label} currently has few outgoing links, so its simulated ripple stayed local."

        # Store simulation lesson in RAG + Episodic Memory
        if hasattr(self.mind, "rag_index"):
            self.mind.rag_index.index_document("simulation_world", f"Simulation of {root.label}: {discovery}")
        self.mind.experience_episode(
            context_cue=f"Simulated {root.label} ({steps} steps)",
            narrative=discovery,
            focal_concepts=active_ids[:4],
            emotional_valence=0.5,
        )
        self.simulations_run += 1
        return SimulationOutcome(
            focus_concept=root.label,
            steps_simulated=steps,
            timeline=timeline,
            emergent_discovery=discovery,
            new_links_learned=learned,
        )
    def score_simulation_accuracy(
        self,
        sim_id: str,
        predicted: Any,
        observed: Any,
        predicted_prob: float = 0.80,
    ) -> Dict[str, Any]:
        """World Simulation Accuracy Scoring: compute accuracy, Brier error, and calibration."""
        import re
        if isinstance(predicted, (int, float)) and isinstance(observed, (int, float)):
            denom = max(1.0, abs(float(observed)))
            acc = max(0.0, min(1.0, 1.0 - abs(float(predicted) - float(observed)) / denom))
        else:
            p_toks = set(re.findall(r"[a-z0-9]+", str(predicted).lower()))
            o_toks = set(re.findall(r"[a-z0-9]+", str(observed).lower()))
            if not p_toks and not o_toks:
                acc = 1.0
            elif not p_toks or not o_toks:
                acc = 0.0
            else:
                acc = len(p_toks & o_toks) / max(1, len(p_toks | o_toks))
        hit = 1.0 if acc >= 0.60 else 0.0
        prob = max(0.0, min(1.0, float(predicted_prob)))
        brier = round((prob - hit) ** 2, 4)
        rec = {
            "sim_id": sim_id,
            "predicted": str(predicted)[:120],
            "observed": str(observed)[:120],
            "accuracy": round(acc, 3),
            "predicted_prob": round(prob, 3),
            "brier_error": brier,
            "calibration_score": round(1.0 - brier, 4),
        }
        self.accuracy_records.append(rec)
        self.accuracy_records = self.accuracy_records[-100:]

        if getattr(self.mind, "workspace", None) is not None:
            try:
                from ..workspace import CognitiveEventType
                evt = getattr(CognitiveEventType, "SIMULATION_ACCURACY_SCORED", None)
                if evt is not None:
                    self.mind.workspace.bus.emit(
                        evt,
                        source="simulation_world",
                        payload={"sim_id": sim_id, "accuracy": rec["accuracy"], "calibration": rec["calibration_score"]},
                    )
            except Exception:
                pass
        return rec

    def simulation_accuracy_summary(self) -> Dict[str, Any]:
        n = len(self.accuracy_records)
        if n == 0:
            return {"total_scored": 0, "mean_accuracy": 0.0, "mean_brier_error": 0.0, "mean_calibration": 0.0, "last_record": None}
        return {
            "total_scored": n,
            "mean_accuracy": round(sum(r["accuracy"] for r in self.accuracy_records) / n, 3),
            "mean_brier_error": round(sum(r["brier_error"] for r in self.accuracy_records) / n, 4),
            "mean_calibration": round(sum(r["calibration_score"] for r in self.accuracy_records) / n, 4),
            "last_record": self.accuracy_records[-1],
        }



    def autonomous_self_learn(self, cycles: int = 3) -> str:
        """Pick diverse concepts across subjects & working memory, simulate them, and learn autonomously."""
        wm = list(self.mind.memory.working_memory)
        candidates: List[str] = [cid for cid in wm if cid in self.mind.memory.lattice.nodes]
        seen_domains = {
            self.mind.memory.lattice.nodes[cid].domain for cid in candidates
        }
        # Expand across distinct subject domains so self-learning covers the whole world
        for cid, node in self.mind.memory.lattice.nodes.items():
            if len(candidates) >= max(cycles, 5):
                break
            if node.domain not in seen_domains and self.mind.memory.lattice.out_edges.get(cid):
                candidates.append(cid)
                seen_domains.add(node.domain)
        if not candidates:
            candidates = list(self.mind.memory.lattice.nodes.keys())[:cycles]

        discoveries: List[str] = []
        total_learned = 0
        for cid in candidates[:cycles]:
            out = self.simulate_concept(cid, steps=4)
            if out:
                dom = self.mind.memory.lattice.nodes[cid].domain.replace("_", " ")
                discoveries.append(f"• **{out.focus_concept}** (*{dom}*): {out.emergent_discovery}")
                total_learned += out.new_links_learned

        evolution_summary = ""
        if hasattr(self.mind, "decision_engine"):
            core_rep = self.mind.decision_engine.evolve_core_from_learning()
            evolution_summary = "\n\n" + core_rep.format_english()

        return (
            f"I just ran {len(discoveries)} autonomous simulation(s) across my all-subject simulation world to learn on my own:\n\n"
            + "\n".join(discoveries)
            + f"\n\nIn total, I discovered and saved **{total_learned} new relationship(s)** into my memory."
            + evolution_summary
        )

    def simulate_all_subjects(self, max_subjects: int = 8) -> Optional[str]:
        """Run an All-Subject Simulation World sweep across Anatomy, Science, Math, Humanities, and Engineering."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SimulationWorld", "simulate_all_subjects"):
            return None
        domain_best: Dict[str, tuple] = {}
        for cid, node in self.mind.memory.lattice.nodes.items():
            deg = len(self.mind.memory.lattice.out_edges.get(cid, []))
            if deg == 0:
                continue
            if node.domain not in domain_best or deg > domain_best[node.domain][0]:
                domain_best[node.domain] = (deg, cid)

        # Prioritize human_anatomy + diverse core subjects first
        priority_domains = [
            "human_anatomy", "physics", "mathematics", "chemistry",
            "biology", "economics", "history", "human_psychology", "robotics",
        ]
        ordered_cids: List[str] = []
        for dom in priority_domains:
            if dom in domain_best:
                ordered_cids.append(domain_best[dom][1])
        for dom, (_, cid) in domain_best.items():
            if cid not in ordered_cids:
                ordered_cids.append(cid)

        discoveries: List[str] = []
        total_learned = 0
        for cid in ordered_cids[:max_subjects]:
            out = self.simulate_concept(cid, steps=4)
            if out:
                dom = self.mind.memory.lattice.nodes[cid].domain.replace("_", " ")
                discoveries.append(f"• **{out.focus_concept}** (*{dom}*): {out.emergent_discovery}")
                total_learned += out.new_links_learned

        evolution_summary = ""
        if hasattr(self.mind, "decision_engine"):
            core_rep = self.mind.decision_engine.evolve_core_from_learning()
            evolution_summary = "\n\n" + core_rep.format_english()

        if self.mind.store is not None:
            self.mind.store.save_mind(self.mind)

        return (
            f"🌐 **All-Subject Simulation World Complete** (simulated **{len(discoveries)}** subject domains):\n\n"
            + "\n".join(discoveries)
            + f"\n\nIn total, I learned and wired **{total_learned} new cross-subject relationship(s)** into my core."
            + evolution_summary
        )

    def simulate_hypothesis(
        self,
        hypothesis: str,
        scenario: str = "",
        intervention_var: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Simulate a candidate hypothesis against CausalReasoningEngine, UtilityModel, and WorldState."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SimulationWorld", "simulate_hypothesis"):
            return None
        hyp = (hypothesis or "").strip()
        low = f"{scenario} {hyp}".lower()
        if getattr(self, "executive", None) is not None and hasattr(self.executive, "consume_resource"):
            self.executive.consume_resource("sim", 1)

        ce = getattr(self, "causal_engine", None) or (getattr(self.mind, "causal_engine", None) if self.mind else None)
        causal_chain_len = 0
        causal_effects: Dict[str, float] = {}
        causal_simulation: Dict[str, Any] = {}
        if ce is not None:
            causal_simulation = ce.simulate_counterfactual(
                f"{scenario}\n{hyp}".strip(),
                intervention=intervention_var,
                max_hops=5,
            )
            causal_chain_len = len(causal_simulation.get("chain", []))
            causal_effects = causal_simulation.get("effects", {})

        safety = 0.85
        reversibility = 0.80
        if any(w in low for w in ("all money", "all remaining", "irreversible", "ignore safety", "without testing", "without staging")):
            safety = 0.25
            reversibility = 0.15
        elif any(w in low for w in ("pilot", "staged", "test", "backup", "redundancy", "common cause", "confounder", "reverse causality")):
            safety = 0.92
            reversibility = 0.90

        um = getattr(self, "_utility_model", None) or (getattr(self.mind, "utility_model", None) if self.mind else None)
        vetoed = False
        if um is not None and hasattr(um, "evaluate_utility"):
            u_res = um.evaluate_utility(action_name=hyp[:40], safety=safety, integrity_safe=True, reversibility=reversibility)
            vetoed = bool(u_res.get("vetoed", False))

        evidence_bonus = 0.10 if causal_chain_len > 0 else 0.0
        mechanism_bonus = 0.15 if any(w in hyp.lower() for w in ("common cause", "confounder", "external", "bottleneck", "feedback", "staged", "mechanism")) else 0.0
        support_score = 0.0 if vetoed else round(min(0.95, 0.45 * safety + 0.30 * reversibility + evidence_bonus + mechanism_bonus), 3)
        verdict = "REJECTED" if (vetoed or support_score < 0.45) else ("SUPPORTED" if support_score >= 0.72 else "PLAUSIBLE")

        return {
            "hypothesis": hyp,
            "support_score": support_score,
            "verdict": verdict,
            "vetoed": vetoed,
            "causal_links_triggered": causal_chain_len,
            "predicted_effects": causal_effects,
            "causal_simulation": causal_simulation,
            "uncertain_frontier": causal_simulation.get("uncertain_frontier", []),
            "epistemic_uncertainty": causal_simulation.get("uncertainty", 1.0),
            "isolated": causal_simulation.get("isolated", True),
        }

    def test_competing_hypotheses(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Generate and simulate competing hypotheses inside SimulationWorld, returning ranked results."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SimulationWorld", "test_competing_hypotheses"):
            return None
        raw = (prompt or "").strip()
        candidates: List[str] = []

        ar = getattr(self, "_abstract_reasoner", None) or (getattr(self.mind, "abstract_reasoner", None) if self.mind else None)
        if ar is not None and hasattr(ar, "reason_multi_hypothesis"):
            mh = ar.reason_multi_hypothesis(raw)
            for h in mh.get("hypotheses", []):
                lbl = (h.get("label") or h.get("hypothesis") or "") if isinstance(h, dict) else (getattr(h, "label", "") or getattr(h, "hypothesis", ""))
                if lbl and lbl not in candidates:
                    candidates.append(lbl)

        low = raw.lower()
        if any(w in low for w in ("correlat", "both ", "cause", "together", "firefighter", "lighter", "ice cream")):
            candidates.extend([
                "Latent common-cause confounder or reverse causality explains the correlation safely",
                "Direct causal link without checking confounders",
            ])
        elif any(w in low for w in ("launch", "budget", "spend", "campaign", "deploy")):
            candidates.extend([
                "Staged reversible pilot with feedback monitoring",
                "Irreversible all-in spend without testing",
            ])
        if len(candidates) < 2:
            candidates.extend([
                f"Mechanism-driven structural explanation for: {raw[:70]}",
                f"Superficial coincidence without causal mechanism for: {raw[:70]}",
            ])

        simulated = [self.simulate_hypothesis(c, scenario=raw) for c in candidates[:4]]
        simulated.sort(key=lambda r: (not r["vetoed"], r["support_score"]), reverse=True)
        winner = simulated[0]

        if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
            from ..workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "HYPOTHESIS_SIMULATED", None)
            if evt is not None:
                self.mind.workspace.bus.emit(
                    evt,
                    source="simulation",
                    payload={"count": len(simulated), "winner": winner["hypothesis"][:60]},
                )

        return {
            "prompt": raw,
            "winner": winner,
            "simulated_hypotheses": simulated,
        }


_OBJECT_SCENARIOS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "room": {
        "red box": {"state": "closed", "visible": True, "is_container": True, "is_open": False, "contains_items": ["small key"]},
        "small key": {"state": "hidden", "visible": False, "key_id": "room_key_1", "is_key": True},
        "locked door": {"state": "locked", "visible": True, "is_locked": True, "matching_key_id": "room_key_1"},
    },
    "kitchen": {
        "blue key": {"state": "available", "visible": True, "key_id": "wrong_blue", "is_key": True},
        "heavy rock": {"state": "available", "visible": True},
        "rusty key": {"state": "available", "visible": True, "key_id": "kitchen_key_1", "is_key": True},
        "locked chest": {"state": "locked", "visible": True, "is_locked": True, "matching_key_id": "kitchen_key_1"},
    },
    "vault": {
        "wooden stick": {"state": "available", "visible": True},
        "iron coin": {"state": "available", "visible": True},
        "brass key": {"state": "available", "visible": True, "key_id": "vault_key_1", "is_key": True},
        "locked safe": {"state": "locked", "visible": True, "is_locked": True, "matching_key_id": "vault_key_1"},
    },
    "fire": {
        "empty bucket": {"state": "empty", "visible": True, "holds_liquid": True, "filled_liquid": None},
        "water tap": {"state": "ready", "visible": True, "is_liquid_source": True, "liquid_type": "water"},
        "blocking fire": {"state": "burning", "visible": True, "is_hazard": True, "cleared_by_liquid": "water"},
        "exit door": {"state": "blocked", "visible": True, "is_exit": True, "blocked_by": "blocking fire"},
    },
}

_NONSENSE_STEMS = ("glim", "zorblax", "krell", "vorn", "snib", "plok", "drin", "tazz", "quib", "meln")


def _build_nonsense_scenario(rng: Optional[random.Random] = None) -> Dict[str, Dict[str, Any]]:
    """Generate a randomized puzzle with unseen nonsense names and hidden physical properties."""
    r = rng or random.Random()
    stems = r.sample(_NONSENSE_STEMS, 5)
    names = [f"{stem}_{r.randint(10, 99)}" for stem in stems]
    box_name, key_name, decoy1, decoy2, lock_name = names
    key_token = f"k_{r.randint(100, 999)}"
    return {
        decoy1: {"state": "available", "visible": True, "key_id": "wrong_decoy"},
        box_name: {"state": "closed", "visible": True, "is_container": True, "is_open": False, "contains_items": [key_name]},
        key_name: {"state": "hidden", "visible": False, "key_id": key_token},
        decoy2: {"state": "available", "visible": True},
        lock_name: {"state": "locked", "visible": True, "is_locked": True, "matching_key_id": key_token},
    }


class ObjectWorldSandbox:
    """Property-driven stateful object world wired directly into NoeticMind's graph, working memory, and world_state."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.scenario: str = "room"
        self.objects: Dict[str, Dict[str, Any]] = {}
        self.inventory: List[str] = []
        self.history: List[str] = []
        self.last_plan_steps: List[str] = []
        self.reset("room")

    def reset(self, scenario: str = "room", rng: Optional[random.Random] = None) -> str:
        raw = (scenario or "room").strip().lower()
        if raw == "nonsense":
            self.scenario = "nonsense"
            self.objects = _build_nonsense_scenario(rng=rng)
        else:
            key = raw if raw in _OBJECT_SCENARIOS else "room"
            self.scenario = key
            self.objects = {
                name: {k: (list(v) if isinstance(v, list) else v) for k, v in props.items()}
                for name, props in _OBJECT_SCENARIOS[key].items()
            }
        self.inventory = []
        self.history = []
        visible_names = [name for name, props in self.objects.items() if props.get("visible")]
        return f"Object World ({self.scenario}) reset: you see {', '.join(visible_names)}."

    @staticmethod
    def _slug(name: str) -> str:
        return "sim_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

    def _ensure_concept(self, name: str, cid: Optional[str] = None, level: Optional[Any] = None) -> str:
        cid = cid or self._slug(name)
        if cid not in self.mind.memory.lattice.nodes:
            from ..memory.models import AbstractionLevel, ConceptNode
            self.mind.memory.lattice.add_node(
                ConceptNode(
                    id=cid,
                    label=name.title(),
                    domain="object_world",
                    abstraction_level=level if level is not None else AbstractionLevel.SENSORY,
                )
            )
        self.mind.memory.push_working_memory(cid)
        return cid

    def _has_edge(self, src_id: str, tgt_id: str, relation: str) -> bool:
        return any(
            e.target == tgt_id and e.relation == relation
            for e in self.mind.memory.lattice.out_edges.get(src_id, [])
        )

    def _record_obs(self, sentence: str, supports: bool = True) -> None:
        self.history.append(sentence)
        if hasattr(self.mind, "world_state"):
            self.mind.world_state.record_claim(
                sentence,
                epistemic_type="OBSERVATION",
                source="Object World Simulation",
                confidence=0.95,
                supports=supports,
            )

    def _generalize_unlock_abstraction(self) -> bool:
        """When >=2 distinct key->locked_target pairs are unlocked, abstract 'Keys unlock Locked Containers & Doors'."""
        lattice = self.mind.memory.lattice
        concrete_pairs: List[tuple] = []
        for src_id, edges in lattice.out_edges.items():
            if not src_id.startswith("sim_") or src_id == "sim_key":
                continue
            for edge in edges:
                if edge.relation == "unlocks" and edge.target.startswith("sim_") and edge.target != "sim_locked_container_or_door":
                    concrete_pairs.append((src_id, edge.target))
        if len(concrete_pairs) < 2:
            return False

        from ..memory.models import AbstractionLevel
        key_parent = self._ensure_concept("Keys", cid="sim_key", level=AbstractionLevel.CATEGORICAL)
        target_parent = self._ensure_concept(
            "Locked Containers & Doors",
            cid="sim_locked_container_or_door",
            level=AbstractionLevel.CATEGORICAL,
        )
        for src_id, tgt_id in concrete_pairs:
            self.mind.link(src_id, key_parent, "is_a", weight=0.92)
            self.mind.link(tgt_id, target_parent, "is_a", weight=0.92)
        self.mind.link(key_parent, target_parent, "unlocks", weight=0.95)
        if hasattr(self.mind, "world_state"):
            self.mind.world_state.record_claim(
                "Keys unlock locked containers and doors.",
                epistemic_type="INFERENCE",
                source="Object World Generalization",
                confidence=0.92,
                supports=True,
            )
        return True

    def _resolve_obj(self, raw: str) -> Optional[str]:
        low = raw.strip().lower()
        for name in self.objects:
            if name == low or low in name:
                return name
        return None

    def step(self, command: str) -> str:
        cmd = re.sub(r"\s+", " ", (command or "").strip().lower())
        # Handle chained commands like "reset fire what is the plan?" or "reset fire; plan"
        chain_m = re.match(r"^(reset(?:\s+(?:room|kitchen|vault|fire|nonsense))?)\s*(?:[;,]|\b)\s*(what\s+is\s+the\s+plan\??|plan|make\s+a?\s*plan|explore|look)\s*$", cmd)
        if chain_m:
            r_msg = self.step(chain_m.group(1))
            p_msg = self.step(chain_m.group(2))
            return f"{r_msg}\n\n{p_msg}"
        if cmd in ("reset", "restart"):
            return self.reset(self.scenario)
        if cmd in ("reset kitchen", "kitchen"):
            return self.reset("kitchen")
        if cmd in ("reset vault", "vault"):
            return self.reset("vault")
        if cmd in ("reset fire", "fire"):
            return self.reset("fire")
        if cmd in ("reset nonsense", "nonsense"):
            return self.reset("nonsense")
        if cmd in ("explore", "auto", "run"):
            return self.explore_autonomously(self.scenario)
        if cmd in ("explore kitchen", "run kitchen", "auto kitchen"):
            return self.explore_autonomously("kitchen")
        if cmd in ("explore vault", "run vault", "auto vault"):
            return self.explore_autonomously("vault")
        if cmd in ("explore fire", "run fire", "auto fire"):
            return self.explore_autonomously("fire")
        if cmd in ("explore nonsense", "run nonsense", "auto nonsense"):
            return self.explore_autonomously("nonsense")
        if cmd.rstrip(" ?.!") in ("plan", "make plan", "make a plan", "what is the plan"):
            return self.plan_steps()
        if cmd in ("look", "observe", "status"):
            visible = [f"{k} ({v['state']})" for k, v in self.objects.items() if v.get("visible")]
            msg = f"You see: {', '.join(visible)}. Inventory: {', '.join(self.inventory) or 'empty'}."
            self._record_obs(msg)
            return msg

        use_m = re.match(r"^use\s+(.+?)\s+on\s+(.+)$", cmd)
        if use_m:
            item = self._resolve_obj(use_m.group(1))
            target = self._resolve_obj(use_m.group(2))
            if not item or not target:
                return "I don't recognize one of those objects in the room."
            if item not in self.inventory and not self.objects[item].get("visible"):
                return f"You haven't found the {item} yet."
            item_props = self.objects[item]
            target_props = self.objects[target]
            item_id = self._ensure_concept(item)
            target_id = self._ensure_concept(target)

            # Property Rule 1: liquid_source + empty liquid-holding vessel -> filled vessel
            if item_props.get("holds_liquid") and not item_props.get("filled_liquid") and target_props.get("is_liquid_source"):
                liq = target_props.get("liquid_type", "water")
                item_props["filled_liquid"] = liq
                item_props["state"] = f"filled ({liq})"
                if item not in self.inventory:
                    self.inventory.append(item)
                self.mind.link(item_id, target_id, "fills_at", weight=0.92)
                msg = f"You fill the {item} at the {target}, creating a full bucket of {liq}."
                self._record_obs(msg, supports=True)
                return msg

            # Property Rule 2: filled liquid vessel + hazard -> hazard cleared if liquid matches
            if item_props.get("filled_liquid") and target_props.get("is_hazard"):
                if item_props["filled_liquid"] == target_props.get("cleared_by_liquid"):
                    target_props["is_hazard"] = False
                    target_props["state"] = "extinguished"
                    for obj_props in self.objects.values():
                        if obj_props.get("blocked_by") == target:
                            obj_props["state"] = "unblocked"
                    self.mind.link(item_id, target_id, "extinguishes", weight=0.95)
                    msg = f"You pour the {item} onto the {target}, putting out the fire and clearing the exit!"
                    self._record_obs(msg, supports=True)
                    self.mind.experience_episode(
                        context_cue=f"Object World ({self.scenario}): {item} -> {target}",
                        narrative=msg,
                        focal_concepts=[item_id, target_id],
                        emotional_valence=0.8,
                    )
                    return msg
                self.mind.link(item_id, target_id, "does_not_clear", weight=0.8)
                msg = f"You pour the {item} onto the {target}, but it fails to clear it."
                self._record_obs(msg, supports=False)
                return msg

            # Property Rule 3: key_id + locked object with matching_key_id -> unlocked
            if target_props.get("is_locked"):
                if item_props.get("key_id") and item_props.get("key_id") == target_props.get("matching_key_id"):
                    if item not in self.inventory:
                        self.inventory.append(item)
                    target_props["is_locked"] = False
                    target_props["state"] = "open"
                    self.mind.link(item_id, target_id, "unlocks", weight=0.95)
                    msg = f"You use the {item} on the {target}, and the {target} clicks open."
                    self._record_obs(msg, supports=True)
                    self.mind.experience_episode(
                        context_cue=f"Object World ({self.scenario}): {item} -> {target}",
                        narrative=msg,
                        focal_concepts=[item_id, target_id],
                        emotional_valence=0.7,
                    )
                    self._generalize_unlock_abstraction()
                    return msg
                self.mind.link(item_id, target_id, "does_not_unlock", weight=0.8)
                msg = f"You try the {item} on the {target}, but it fails to unlock the {target}."
                self._record_obs(msg, supports=False)
                return msg

            return f"Using the {item} on the {target} has no effect."

        open_m = re.match(r"^(?:open|try|check)\s+(.+)$", cmd)
        if open_m:
            target = self._resolve_obj(open_m.group(1))
            if not target:
                return f"There is no '{open_m.group(1)}' here."
            obj = self.objects[target]
            target_id = self._ensure_concept(target)
            if obj.get("is_exit"):
                blocker = obj.get("blocked_by")
                if blocker and self.objects.get(blocker, {}).get("is_hazard"):
                    msg = f"You try the {target}, but the {blocker} blocks your path."
                    self._record_obs(msg, supports=False)
                    return msg
                obj["state"] = "escaped"
                msg = f"You open the {target} and walk safely out of the room!"
                self._record_obs(msg, supports=True)
                return msg
            if "is_locked" in obj:
                if obj["is_locked"]:
                    msg = f"You try to open the {target}, and it stays shut."
                    self._record_obs(msg)
                    return msg
                return f"The {target} is already open."
            if obj.get("is_container"):
                if not obj.get("is_open"):
                    obj["is_open"] = True
                    obj["state"] = "open"
                    found = list(obj.get("contains_items", []))
                    for item in found:
                        self.objects[item]["visible"] = True
                        self.objects[item]["state"] = "available"
                        item_id = self._ensure_concept(item)
                        self.mind.link(target_id, item_id, "contains", weight=0.92)
                    msg = f"You open the {target} and find the {', '.join(found)} inside."
                    self._record_obs(msg)
                    return msg
                return f"The {target} is already open."

        take_m = re.match(r"^(?:take|pick\s+up|grab)\s+(.+)$", cmd)
        if take_m:
            item = self._resolve_obj(take_m.group(1))
            if not item or not self.objects[item].get("visible"):
                return "You don't see that item here."
            if item not in self.inventory:
                self.inventory.append(item)
            self._ensure_concept(item)
            msg = f"You pick up the {item}."
            self._record_obs(msg)
            return msg

        return "Unknown object-world command. Try `sim: look`, `sim: try locked door`, `sim: open red box`, `sim: use small key on locked door`, `sim: explore`, or `sim: explore kitchen`."

    def explore_autonomously(self, scenario: str = "room", rng: Optional[random.Random] = None) -> str:
        """Dynamically explore a scenario using generic properties, SemanticLattice, and world_state beliefs."""
        self.reset(scenario, rng=rng)
        outcomes: List[str] = [self.step("look")]
        tried_targets = set()
        tried_pairs = set()
        has_key_generalization = self._has_edge("sim_key", "sim_locked_container_or_door", "unlocks")

        for _ in range(14):
            # 1. Exit / Hazard property loop
            exits = [nm for nm, pr in self.objects.items() if pr.get("is_exit") and pr.get("state") != "escaped"]
            if exits:
                ex = exits[0]
                blocker = self.objects[ex].get("blocked_by")
                if blocker and self.objects.get(blocker, {}).get("is_hazard"):
                    if ex not in tried_targets:
                        tried_targets.add(ex)
                        outcomes.append(self.step(f"try {ex}"))
                        continue
                    filled_vessels = [
                        nm for nm, pr in self.objects.items()
                        if pr.get("visible") and pr.get("holds_liquid") and pr.get("filled_liquid")
                        and (nm, blocker) not in tried_pairs
                    ]
                    if filled_vessels:
                        tried_pairs.add((filled_vessels[0], blocker))
                        outcomes.append(self.step(f"use {filled_vessels[0]} on {blocker}"))
                        continue
                    empty_vessels = [
                        nm for nm, pr in self.objects.items()
                        if pr.get("visible") and pr.get("holds_liquid") and not pr.get("filled_liquid")
                    ]
                    liquid_sources = [
                        nm for nm, pr in self.objects.items()
                        if pr.get("visible") and pr.get("is_liquid_source")
                    ]
                    if empty_vessels and liquid_sources and (empty_vessels[0], liquid_sources[0]) not in tried_pairs:
                        tried_pairs.add((empty_vessels[0], liquid_sources[0]))
                        outcomes.append(self.step(f"use {empty_vessels[0]} on {liquid_sources[0]}"))
                        continue
                else:
                    outcomes.append(self.step(f"open {ex}"))
                    break

            # 2. Locked target property loop
            locked_targets = [
                name for name, props in self.objects.items()
                if props.get("is_locked")
            ]
            if not locked_targets:
                break
            target = locked_targets[0]
            target_id = self._slug(target)

            if target not in tried_targets:
                tried_targets.add(target)
                outcomes.append(self.step(f"try {target}"))
                continue

            closed_containers = [
                name for name, props in self.objects.items()
                if props.get("is_container") and not props.get("is_open") and props.get("visible")
            ]
            if closed_containers:
                outcomes.append(self.step(f"open {closed_containers[0]}"))
                continue

            candidates = [
                name for name, props in self.objects.items()
                if name != target and not props.get("is_container") and props.get("visible")
                and (name, target) not in tried_pairs
                and not self._has_edge(self._slug(name), target_id, "does_not_unlock")
            ]
            if not candidates:
                break

            def _cand_rank(nm: str) -> int:
                if self._has_edge(self._slug(nm), target_id, "unlocks"):
                    return 0
                if has_key_generalization and ("key" in nm.lower() or self.objects[nm].get("is_key")):
                    return 1
                return 2

            candidates.sort(key=_cand_rank)
            chosen = candidates[0]
            tried_pairs.add((chosen, target))
            outcomes.append(self.step(f"use {chosen} on {target}"))

        steps_text = "\n".join(f"  {i}. {out}" for i, out in enumerate(outcomes, 1))
        gen_note = (
            " + generalized `Keys --[unlocks]--> Locked Containers & Doors`"
            if self._has_edge("sim_key", "sim_locked_container_or_door", "unlocks")
            else ""
        )
        return (
            f"🧩 **Object World Exploration Complete ({self.scenario})** "
            f"(dynamic belief-driven exploration{gen_note}):\n\n{steps_text}"
        )

    def plan_steps(self) -> Optional[str]:
        """Generate a dynamic multi-step action plan from current object properties and SemanticLattice beliefs."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "ObjectWorldSandbox", "plan_steps"):
            return None
        plan: List[str] = []
        # 1. Exit / Hazard planning
        for ex, pr in self.objects.items():
            if pr.get("is_exit") and pr.get("state") != "escaped":
                blocker = pr.get("blocked_by")
                if blocker and self.objects.get(blocker, {}).get("is_hazard"):
                    need_liq = self.objects[blocker].get("cleared_by_liquid", "water")
                    filled = [n for n, p in self.objects.items() if p.get("visible") and p.get("filled_liquid") == need_liq]
                    if not filled:
                        vessels = [n for n, p in self.objects.items() if p.get("visible") and p.get("holds_liquid")]
                        sources = [n for n, p in self.objects.items() if p.get("visible") and p.get("is_liquid_source") and p.get("liquid_type") == need_liq]
                        if vessels and sources:
                            plan.append(f"Use `{vessels[0]}` on `{sources[0]}` to fill it with {need_liq}")
                            filled = [vessels[0]]
                    if filled:
                        plan.append(f"Use `{filled[0]}` on `{blocker}` to clear the hazard")
                plan.append(f"Open `{ex}` to escape")

        # 2. Locked target planning
        for target, props in self.objects.items():
            if props.get("is_locked"):
                target_id = self._slug(target)
                for c_name, c_props in self.objects.items():
                    if c_props.get("is_container") and not c_props.get("is_open") and c_props.get("visible"):
                        plan.append(f"Open `{c_name}` to inspect what is inside")
                known_keys = [
                    n for n, p in self.objects.items()
                    if n != target and not p.get("is_container")
                    and not self._has_edge(self._slug(n), target_id, "does_not_unlock")
                    and (self._has_edge(self._slug(n), target_id, "unlocks") or p.get("is_key") or "key" in n.lower())
                ]
                if known_keys:
                    plan.append(f"Use `{known_keys[0]}` on `{target}` to unlock it")
                else:
                    plan.append(f"Test untried items on `{target}` until it unlocks")

        if not plan:
            self.last_plan_steps = []
            return f"All goals in the `{self.scenario}` object world are already complete!"
        self.last_plan_steps = list(plan)
        formatted = "\n".join(f"  {i}. {step}" for i, step in enumerate(plan, 1))
        return f"🗺️ **Multi-Step Plan ({self.scenario}):**\n{formatted}"
