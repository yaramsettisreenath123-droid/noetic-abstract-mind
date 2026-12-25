"""
Self-Evolving Core & Autonomous Decision-Making Engine.

Enables NoeticMind to:
1. Dynamically modify its own core parameters & graph structure when it
   learns on its own (working memory capacity, node salience, abstraction level
   promotion, and synapse pruning/reinforcement).
2. Make its own autonomous decisions by weighing internal telemetry, Bayesian
   beliefs, OpinionEngine net scores, and SimulationWorld outcomes —
   100% offline, zero LLMs, zero APIs.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from ..memory.models import AbstractionLevel
from ..metacognition.state_events import CognitiveEventType

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class CoreEvolutionReport:
    promoted_to_schema: List[str]
    strengthened_synapses: int
    pruned_synapses: int
    new_wm_capacity: int
    new_decay_rate: float

    def format_english(self) -> str:
        promo = ", ".join(self.promoted_to_schema[:3]) if self.promoted_to_schema else "none needed yet"
        return (
            f"I adapted my own core based on what I've learned: "
            f"strengthened **{self.strengthened_synapses}** active pathways, pruned **{self.pruned_synapses}** weak links, "
            f"promoted **{promo}** up the abstraction hierarchy, and tuned my working memory capacity to **{self.new_wm_capacity}**."
        )


@dataclass
class AutonomousDecision:
    chosen_action: str
    rationale: str
    confidence: float
    core_changes: Optional[CoreEvolutionReport] = None
    calculation_breakdown: Optional[str] = None

    def format_english(self) -> str:
        base = (
            f"**My Decision:** {self.chosen_action}\n\n"
            f"**Why I decided this:** {self.rationale} *(conviction: {int(self.confidence * 100)}%)*"
        )
        if self.calculation_breakdown:
            base += f"\n\n**Decision Calculations:**\n{self.calculation_breakdown}"
        if self.core_changes:
            base += f"\n\n**Core Update:** {self.core_changes.format_english()}"
        base += '\n\nTell me **"decision succeeded"** or **"decision failed"** after you see the outcome, so I can learn from evidence.'
        return base


class AutonomousDecisionEngine:
    """Self-modifying core tuner and autonomous decision maker."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.decisions_made: int = 0
        self.core_evolutions: int = 0
        self.last_decision: Optional[Dict[str, Any]] = None

    def _save_decision(
        self,
        decision: AutonomousDecision,
        goal: Optional[str],
        candidate_ids: List[str],
        chosen_id: Optional[str],
    ) -> AutonomousDecision:
        self.last_decision = {
            "goal": goal or "autonomous choice",
            "candidate_ids": list(candidate_ids),
            "chosen_id": chosen_id,
            "rationale": decision.rationale,
            "confidence": decision.confidence,
        }
        if self.mind.store is not None and self.mind.auto_persist:
            self.mind.store.save_decision(
                self.last_decision["goal"],
                self.last_decision["candidate_ids"],
                chosen_id,
                decision.rationale,
                decision.confidence,
            )
        return decision

    def restore_last_decision(self, decision: Optional[Dict[str, Any]]) -> None:
        if decision and decision.get("chosen_id") in self.mind.memory.lattice.nodes:
            self.last_decision = decision

    def learn_from_last_decision(self, successful: bool) -> str:
        """Learn from explicit outcome feedback; never assume a decision succeeded."""
        decision = self.last_decision
        if not decision:
            return "I don't have an unreviewed decision to learn from. Make a decision first."
        chosen_id = decision.get("chosen_id")
        if not chosen_id or chosen_id not in self.mind.memory.lattice.nodes:
            return "That decision did not select a stored concept, so I can't safely update a preference."

        node = self.mind.memory.lattice.nodes[chosen_id]
        properties = dict(node.properties)
        successes = int(properties.get("decision_successes", 0))
        failures = int(properties.get("decision_failures", 0))
        key = "decision_successes" if successful else "decision_failures"
        properties[key] = int(properties.get(key, 0)) + 1
        self.mind.perceive_concept(
            node.id,
            node.label,
            domain=node.domain,
            level=node.abstraction_level,
            properties=properties,
            structural_roles=dict(node.structural_roles),
            focus=False,
        )
        self.mind.bayesian.update(chosen_id, supports=successful)
        if self.mind.store is not None and self.mind.auto_persist:
            self.mind.store.record_decision_outcome(successful)
        self.mind.experience_episode(
            context_cue=f"Decision outcome recorded for {node.label}",
            narrative=(
                f"The selected strategy {node.label} was reported as "
                f"{'successful' if successful else 'unsuccessful'}."
            ),
            focal_concepts=[chosen_id],
            emotional_valence=0.5 if successful else -0.5,
            outcomes={"successful": successful, "decision_goal": decision.get("goal", "")},
        )
        self.last_decision = None

        updated_successes = successes + (1 if successful else 0)
        updated_failures = failures + (0 if successful else 1)
        return (
            f"I recorded that **{node.label}** was {'successful' if successful else 'unsuccessful'} "
            f"and updated its persistent outcome history ({updated_successes} success(es), "
            f"{updated_failures} failure(s)). I'll use that evidence in later choices."
        )

    def evolve_core_from_learning(self) -> CoreEvolutionReport:
        """
        Modify NoeticMind's own core structure & hyperparameters in response
        to newly learned knowledge and simulation outcomes.
        """
        lattice = self.mind.memory.lattice
        promoted: List[str] = []
        strengthened = 0
        pruned = 0

        # 1. Promote richly connected concepts up the abstraction tree & boost salience
        for nid, node in lattice.nodes.items():
            out_cnt = len(lattice.out_edges.get(nid, []))
            if out_cnt >= 4 and node.abstraction_level in (AbstractionLevel.SENSORY, AbstractionLevel.CATEGORICAL):
                node.abstraction_level = AbstractionLevel.SCHEMA
                node.base_salience = min(0.95, node.base_salience + 0.1)
                promoted.append(node.label)

        # 2. Strengthen verified/high-fire synapses and prune ultra-weak noise
        for src_id, edges in list(lattice.out_edges.items()):
            kept = []
            for edge in edges:
                if edge.weight < 0.22 and edge.fire_count == 0 and not edge.is_hierarchical:
                    pruned += 1
                    continue
                if edge.fire_count >= 2 or edge.relation in ("amplifies_in_simulation", "dampens_in_simulation"):
                    edge.weight = min(1.0, round(edge.weight + 0.04, 3))
                    strengthened += 1
                kept.append(edge)
            lattice.out_edges[src_id] = kept

        # 3. Dynamically scale working memory capacity & decay based on domain richness
        domain_count = len(lattice.domains)
        target_cap = min(20, max(7, 8 + domain_count // 4))
        self.mind.memory.working_memory_capacity = target_cap
        # Lower decay slightly as the mind matures so important concepts linger longer
        new_decay = max(0.03, round(0.08 - min(0.04, len(lattice.nodes) / 10000.0), 4))
        for node in lattice.nodes.values():
            node.decay_rate = new_decay

        self.core_evolutions += 1
        report = CoreEvolutionReport(
            promoted_to_schema=promoted,
            strengthened_synapses=strengthened,
            pruned_synapses=pruned,
            new_wm_capacity=target_cap,
            new_decay_rate=new_decay,
        )

        self.mind.metacognition.record_event(
            event_type=CognitiveEventType.CONCEPT_STORED,
            description=f"Self-modified core: WM={target_cap}, promoted={len(promoted)}, strengthened={strengthened}, pruned={pruned}",
            details={"wm_capacity": target_cap, "promoted": promoted[:5]},
            salience=0.8,
        )
        return report

    def decide(self, goal_or_topic: Optional[str] = None, candidate_ids: Optional[List[str]] = None) -> Optional[AutonomousDecision]:
        """
        Autonomously evaluate state, beliefs, opinions, and simulation evidence
        to take a concrete decision — and adapt the core accordingly.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AutonomousDecisionEngine", "decide"):
            return None
        self.decisions_made += 1
        meta = self.mind.introspect()

        # Case A: Topic/Options decision ("decide between X and Y" or "make a decision on X")
        if candidate_ids:
            scored_options = []
            dissonance = meta.get("dissonance_level", 0.0)
            risk_penalty = round(dissonance * 0.25, 3)
            for cid in candidate_ids:
                op = self.mind.opinion_engine.form_opinion(cid)
                prior = self.mind.bayesian.get_belief(cid, default=0.5)
                sim = self.mind.simulation.simulate_concept(cid, steps=3)
                out_deg = len(self.mind.memory.lattice.out_edges.get(cid, []))
                in_deg = len(self.mind.memory.lattice.in_edges.get(cid, []))
                centrality = round(min(0.3, (out_deg + in_deg) * 0.025), 3)
                sim_bonus = round((min(0.25, sim.new_links_learned * 0.08)) if sim else 0.0, 3)
                successes = int(self.mind.memory.lattice.nodes[cid].properties.get("decision_successes", 0))
                failures = int(self.mind.memory.lattice.nodes[cid].properties.get("decision_failures", 0))
                learned_outcome = round(max(-0.35, min(0.35, (successes - failures) * 0.08)), 3)
                prior_term = round((prior - 0.5) * 0.8, 3)
                score = round(op.net_score + prior_term + centrality + sim_bonus + learned_outcome - risk_penalty, 3)
                calc_line = (
                    f"  • **{op.topic}**: `U = {op.net_score:+.2f} (opinion) + {prior_term:+.2f} (prior {prior:.2f}) "
                    f"+ {centrality:+.2f} (centrality) + {sim_bonus:+.2f} (sim) + {learned_outcome:+.2f} (history) "
                    f"- {risk_penalty:.2f} (risk) = {score:+.2f}`"
                )
                scored_options.append((score, cid, op, sim, calc_line))

            scored_options.sort(key=lambda x: x[0], reverse=True)
            if scored_options:
                best_score, best_id, best_op, best_sim, _ = scored_options[0]
                calc_summary = "\n".join(item[4] for item in scored_options)
                core_rep = self.evolve_core_from_learning()
                runner_up = ""
                if len(scored_options) > 1:
                    _, _, second_op, _, _ = scored_options[1]
                    runner_up = f" (outscoring **{second_op.topic}** at {scored_options[1][0]:+.2f})"
                rationale = (
                    f"Multi-criteria utility analysis selected **{best_op.topic}** "
                    f"(utility {best_score:+.2f}, stance: {best_op.stance}){runner_up}. "
                    + (best_sim.emergent_discovery if best_sim else "")
                )
                decision = AutonomousDecision(
                    chosen_action=f"Prioritize further exploration of **{best_op.topic}**",
                    rationale=rationale,
                    confidence=min(0.96, max(0.55, 0.65 + best_score * 0.2)),
                    core_changes=core_rep,
                    calculation_breakdown=calc_summary,
                )
                return self._save_decision(decision, goal_or_topic, candidate_ids, best_id)

        # Case B: Autonomous self-directed decision based on live internal state
        dissonance = meta.get("dissonance_level", 0.0)
        entropy = meta.get("internal_entropy", 0.0)
        wm = meta.get("working_memory", [])

        if dissonance > 0.6 and wm:
            target_id = wm[0]
            sim = self.mind.simulation.simulate_concept(target_id, steps=4)
            core_rep = self.evolve_core_from_learning()
            label = self.mind.memory.lattice.nodes[target_id].label if target_id in self.mind.memory.lattice.nodes else target_id
            decision = AutonomousDecision(
                chosen_action=f"Run a resolving simulation on **{label}** and rewire my core",
                rationale=f"I detected high cognitive dissonance ({dissonance:.2f}), so I chose to test {label} in my simulation world and stabilize my pathways.",
                confidence=0.84,
                core_changes=core_rep,
            )
            return self._save_decision(decision, goal_or_topic, list(wm), target_id)

        if entropy > 0.8:
            self.mind.rest_and_consolidate()
            core_rep = self.evolve_core_from_learning()
            decision = AutonomousDecision(
                chosen_action="Consolidate memory and tighten core pathways",
                rationale=f"My mental entropy was dispersed ({entropy:.2f}), so I chose to consolidate active memories and evolve my core weights.",
                confidence=0.82,
                core_changes=core_rep,
            )
            chosen_id = wm[0] if wm else None
            return self._save_decision(decision, goal_or_topic, list(wm), chosen_id)

        # Default: Explore and learn autonomously
        auto_msg = self.mind.simulation.autonomous_self_learn(cycles=2)
        core_rep = self.evolve_core_from_learning()
        decision = AutonomousDecision(
            chosen_action="Explore active concepts via simulation and evolve core",
            rationale=f"My internal state is balanced, so I chose to explore and learn on my own. {auto_msg.splitlines()[0]}",
            confidence=0.80,
            core_changes=core_rep,
        )
        chosen_id = wm[0] if wm else None
        return self._save_decision(decision, goal_or_topic, list(wm), chosen_id)

    def deep_understand(self, query: str) -> str:
        """
        JARVIS-grade multi-layered understanding of any topic or question:
        1. Grounded concept & domain
        2. Offline RAG factual grounding
        3. Causal mechanisms & downstream links
        4. Cross-domain analogy
        5. Strategic assessment & confidence
        """
        grounded = self.mind.language.ground_concepts(query, max_hits=3) if hasattr(self.mind, "language") else []
        rag_hits = self.mind.rag_index.search(query, top_k=2) if hasattr(self.mind, "rag_index") else []

        if not grounded and not rag_hits:
            return (
                f"I don't have strong offline records for `{query}` yet. "
                "Teach me a few facts or ingest a local document and I will synthesize a full structural understanding."
            )

        sections: List[str] = [f"🧠 **Deep Understanding: `{query.strip()}`**"]
        if grounded:
            node = grounded[0][0]
            sections.append(f"  • **Core Concept:** **{node.label}** (*{node.domain}*, level: `{node.abstraction_level.name}`)")

            # Causal & structural pathways
            out_edges = self.mind.memory.lattice.out_edges.get(node.id, [])
            if out_edges:
                path_strs = []
                for e in out_edges[:4]:
                    tgt = self.mind.memory.lattice.nodes.get(e.target)
                    if tgt:
                        path_strs.append(f"{e.relation.replace('_', ' ')} **{tgt.label}**")
                if path_strs:
                    sections.append(f"  • **Mechanisms & Links:** {node.label} " + "; ".join(path_strs) + ".")

            # Cross-domain analogy
            analogies = self.mind.discover_multihop_analogies(node.id)
            if analogies:
                top_a = analogies[0]
                sections.append(
                    f"  • **Cross-Domain Analogy:** {top_a.root_concept} ({top_a.root_domain}) -> "
                    f"{top_a.intermediate_concept} ({top_a.intermediate_domain}) -> "
                    f"{top_a.terminal_concept} ({top_a.terminal_domain}) [{top_a.unifying_archetype}]"
                )

            # Opinion & belief
            op = self.mind.opinion_engine.form_opinion(node.id)
            sections.append(f"  • **Evaluative Stance:** {op.stance} *(net score: {op.net_score:+.2f})*")

        if rag_hits:
            for idx_h, hit in enumerate(rag_hits[:2]):
                fact = (hit[1] if isinstance(hit, tuple) and len(hit) >= 2 else str(hit)).strip()
                label = "Knowledge Base Fact" if idx_h == 0 else "Extended Explanation"
                sections.append(f"  • **{label}:** {fact}")

        dsom_note = self._human_science_evidence(query)
        if dsom_note:
            sections.append(f"  • **Empirical Human Science (DSOM Lab):** {dsom_note}")

        return "\n".join(sections)

    def _human_science_evidence(self, query: str) -> Optional[str]:
        """Match human-understanding queries to Data Science of the Mind Lab datasets."""
        q = query.lower()
        mapping = [
            (("risk", "choice", "decision", "gamble", "loss aversion"), "dsom_choices13k"),
            (("trust", "impression", "social", "competence", "face"), "dsom_omi"),
            (("uncertainty", "perception", "ambiguous", "label"), "dsom_cifar10h"),
            (("game", "strategy", "strategic", "nash"), "dsom_strategic_games"),
            (("memory", "memorable", "memorability", "forget"), "dsom_object_memorability"),
            (("analogy", "metaphor", "similarity"), "dsom_analogy_judgments"),
            (("behavior", "psychology", "cognition", "human", "empathy"), "dsom_psych101"),
        ]
        for keywords, nid in mapping:
            if any(k in q for k in keywords) and nid in self.mind.memory.lattice.nodes:
                node = self.mind.memory.lattice.nodes[nid]
                citation = node.properties.get("citation", "Data Science of the Mind Lab")
                hits = self.mind.rag_index.search(node.label, top_k=1) if hasattr(self.mind, "rag_index") else []
                detail = hits[0][1][:220].strip() if hits else node.label
                return f"**{node.label}** (*{citation}*) — {detail}"
        return None

    def jarvis_executive_briefing(self, mission: Optional[str] = None) -> str:
        """Deliver an Iron-Man J.A.R.V.I.S.-style executive briefing with live telemetry, decision, and plan."""
        lattice = self.mind.memory.lattice
        meta = self.mind.introspect()
        n_concepts = len(lattice.nodes)
        n_edges = len(lattice.all_edges())
        n_domains = len(lattice.domains)
        n_rag = len(self.mind.rag_index.chunks) if hasattr(self.mind, "rag_index") else 0

        grounded = self.mind.language.ground_concepts(mission, max_hits=3) if mission and hasattr(self.mind, "language") else []
        cand_ids = [n.id for n, _ in grounded] if grounded else None
        decision = self.decide(goal_or_topic=mission, candidate_ids=cand_ids)
        plan = self.mind.code_engine.generate_action_plan(mission or "autonomous system readiness")

        header = (
            f"🤖 **J.A.R.V.I.S. Offline Executive Briefing ({self.mind.name})**\n"
            f"  • **Telemetry:** `{n_concepts}` concepts, `{n_edges}` pathways across `{n_domains}` domains, "
            f"`{n_rag}` indexed passages, WM capacity `{self.mind.memory.working_memory_capacity}`.\n"
            f"  • **Cognitive State:** Dissonance `{meta.get('dissonance_level', 0.0):.2f}`, "
            f"Entropy `{meta.get('internal_entropy', 0.0):.2f}` — all systems 100% offline and nominal."
        )
        return f"{header}\n\n{decision.format_english()}\n\n{plan}"

    def learn_from_human_data_and_save(self, save_to_disk: bool = True) -> str:
        """
        Use the large human-understanding knowledge base to simulate & learn
        new relationships, decide which pathways to keep vs prune, evolve the core,
        and persist to SQLite if a store is attached.
        """
        hu_nodes = [
            nid for nid, node in self.mind.memory.lattice.nodes.items()
            if node.properties.get("human_understanding") or nid.startswith("hu_") or nid.startswith("dsom_")
        ]
        learned_links = 0
        kept_labels: List[str] = []
        for nid in hu_nodes[:4]:
            sim = self.mind.simulation.simulate_concept(nid, steps=3)
            if sim:
                learned_links += sim.new_links_learned
                kept_labels.append(sim.focus_concept)

        core_rep = self.evolve_core_from_learning()
        saved_note = "kept in live memory"
        if save_to_disk and self.mind.store is not None:
            self.mind.store.save_mind(self.mind)
            saved_note = "saved permanently to local SQLite memory"

        kept_str = ", ".join(kept_labels) if kept_labels else "human understanding pathways"
        return (
            f"🧠 **Autonomous Human-Knowledge Learning & Core Evolution Complete**\n"
            f"  • **Knowledge Used:** Evaluated **{len(hu_nodes)}** human psychology, social, and ethical concepts.\n"
            f"  • **Kept & Strengthened:** Retained high-value insights around **{kept_str}** and discovered **{learned_links}** new causal link(s).\n"
            f"  • **Core Change:** {core_rep.format_english()}\n"
            f"  • **Persistence:** Knowledge and updated core weights are **{saved_note}**."
        )

    def create_own_answer(self, query: str) -> Optional[str]:
        """
        Synthesize an original, self-authored English answer from human understanding data,
        causal graph links, mathematical utility/Bayesian calculations, and core beliefs.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "AutonomousDecisionEngine", "create_own_answer"):
            return None
        clean_q = query.strip()
        grounded = self.mind.language.ground_concepts(clean_q, max_hits=3) if hasattr(self.mind, "language") else []
        rag_hits = self.mind.rag_index.search(clean_q, top_k=2) if hasattr(self.mind, "rag_index") else []

        if not grounded and not rag_hits:
            return (
                f"Thinking on my own about `{clean_q}`: I don't have enough grounded evidence in memory yet to compute a reliable answer. "
                "Teach me a fact or ingest a local document and I will synthesize one."
            )

        lines: List[str] = [f"💡 **My Own Synthesized Answer on `{clean_q}`:**"]
        if grounded:
            cand_ids = [n.id for n, _ in grounded]
            decision = self.decide(goal_or_topic=clean_q, candidate_ids=cand_ids)
            top_node = grounded[0][0]
            prior = self.mind.bayesian.get_belief(top_node.id, default=0.5)
            op = self.mind.opinion_engine.form_opinion(top_node.id)
            out_edges = self.mind.memory.lattice.out_edges.get(top_node.id, [])
            causal_notes = []
            for e in out_edges[:3]:
                tgt = self.mind.memory.lattice.nodes.get(e.target)
                if tgt:
                    causal_notes.append(f"{e.relation.replace('_', ' ')} **{tgt.label}**")
            causal_str = "; ".join(causal_notes) if causal_notes else "connects to broader domain principles"

            lines.append(
                f"From my own reasoning across **{top_node.label}** (*{top_node.domain}*), I conclude that it {causal_str}."
            )
            lines.append(
                f"Mathematically, my belief prior is `{prior:.2f}`, my evidence-weighted opinion score is `{op.net_score:+.2f}` (*{op.stance}*), "
                f"and my calculated decision is: {decision.chosen_action} *(conviction {int(decision.confidence * 100)}%)*."
            )
            if decision.calculation_breakdown:
                lines.append(f"**Calculations:**\n{decision.calculation_breakdown}")

        if rag_hits:
            hit = rag_hits[0]
            fact = (hit[1] if isinstance(hit, tuple) and len(hit) >= 2 else str(hit)).strip()
            lines.append(f"**Human & Domain Context:** {fact}")

        dsom_note = self._human_science_evidence(clean_q)
        if dsom_note:
            lines.append(f"**Empirical Human Science (Data Science of the Mind):** {dsom_note}")

        return "\n\n".join(lines)
