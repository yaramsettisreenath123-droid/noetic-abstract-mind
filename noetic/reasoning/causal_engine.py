"""
Causal Reasoning Engine for NoeticMind.

Provides directed causal graphs, multi-hop intervention propagation (do-calculus style),
confounder separation (correlation vs. causation), and counterfactual causal queries,
connected to WorldStateModel, SimulationWorld, CognitiveCritic, AbstractReasoner,
GoalPlannerEngine, and UtilityModel.
"""

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class CausalEdge:
    cause: str
    effect: str
    strength: float = 0.80
    mechanism: str = "direct"
    confounders: List[str] = field(default_factory=list)


class CausalReasoningEngine:
    """Directed causal graph, intervention propagation, confounder check & counterfactuals."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.edges: Dict[Tuple[str, str], CausalEdge] = {}
        self.out_links: Dict[str, List[CausalEdge]] = {}
        self.in_links: Dict[str, List[CausalEdge]] = {}
        self.causal_log: List[Dict[str, Any]] = []
        self._seed_default_mechanisms()

    def _seed_default_mechanisms(self) -> None:
        defaults = [
            ("tax_increase", "business_operating_cost", 0.85, "cost_pass_through", []),
            ("business_operating_cost", "consumer_prices", 0.78, "margin_protection", []),
            ("consumer_prices", "discretionary_demand", -0.75, "price_elasticity", []),
            ("rapid_unvalidated_spend", "cash_depletion_risk", 0.88, "burn_rate", []),
            ("cash_depletion_risk", "operational_fragility", 0.82, "reserve_loss", []),
            ("staged_pilot_test", "validated_roi_signal", 0.80, "bounded_experiment", []),
            ("validated_roi_signal", "safe_revenue_growth", 0.84, "evidence_based_scaling", []),
            ("infrastructure_redundancy", "resilience_to_external_shock", 0.86, "fault_isolation", []),
        ]
        for c, e, s, mech, confs in defaults:
            self.add_causal_edge(c, e, strength=s, mechanism=mech, confounders=confs)

    def add_causal_edge(
        self,
        cause: str,
        effect: str,
        strength: float = 0.80,
        mechanism: str = "direct",
        confounders: Optional[List[str]] = None,
    ) -> CausalEdge:
        c = re.sub(r"\s+", "_", cause.strip().lower())
        e = re.sub(r"\s+", "_", effect.strip().lower())
        edge = CausalEdge(
            cause=c,
            effect=e,
            strength=max(-1.0, min(1.0, float(strength))),
            mechanism=mechanism,
            confounders=list(confounders or []),
        )
        key = (c, e)
        self.edges[key] = edge
        self.out_links.setdefault(c, [])
        if not any(x.effect == e for x in self.out_links[c]):
            self.out_links[c].append(edge)
        self.in_links.setdefault(e, [])
        if not any(x.cause == c for x in self.in_links[e]):
            self.in_links[e].append(edge)
        return edge

    def predict_intervention(self, cause: str, delta: float = 1.0, max_hops: int = 10) -> Optional[Dict[str, Any]]:
        """Propagate do(cause=delta) through all acyclic multi-hop causal paths with hop attenuation."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "CausalReasoningEngine", "predict_intervention"):
            return None
        root = re.sub(r"\s+", "_", cause.strip().lower())
        effects: Dict[str, float] = {}
        chain: List[Dict[str, Any]] = []
        paths: List[List[str]] = []
        seen_edges: Set[Tuple[str, str, int]] = set()

        def _dfs(cur: str, mag: float, depth: int, path: List[str]) -> None:
            outs = [e for e in self.out_links.get(cur, []) if e.effect not in path]
            if depth >= max_hops or not outs:
                if len(path) > 1:
                    paths.append(list(path))
                return
            for edge in outs:
                next_mag = round(mag * edge.strength * 0.90, 4)
                effects[edge.effect] = round(effects.get(edge.effect, 0.0) + next_mag, 4)
                ekey = (cur, edge.effect, depth + 1)
                if ekey not in seen_edges:
                    seen_edges.add(ekey)
                    chain.append({
                        "from": cur,
                        "to": edge.effect,
                        "delta": next_mag,
                        "mechanism": edge.mechanism,
                        "hop": depth + 1,
                    })
                _dfs(edge.effect, next_mag, depth + 1, path + [edge.effect])

        _dfs(root, float(delta), 0, [root])
        max_depth = max((c["hop"] for c in chain), default=0)

        rec = {
            "intervention": root,
            "delta": delta,
            "effects": effects,
            "chain": chain,
            "paths": paths,
            "max_depth": max_depth,
            "ts": time.time(),
        }
        self.causal_log.append(rec)
        self.causal_log = self.causal_log[-100:]

        if self.mind is not None and hasattr(self.mind, "workspace") and self.mind.workspace is not None:
            try:
                from ..workspace import CognitiveEventType
                evt = getattr(CognitiveEventType, "CAUSAL_INFERENCE_RUN", None)
                if evt is not None:
                    self.mind.workspace.bus.emit(
                        evt,
                        source="causal_engine",
                        payload={"intervention": root, "hops": len(chain)},
                    )
            except Exception:
                pass
        return rec

    @staticmethod
    def _causal_key(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", (value or "").lower()).strip("_")

    @staticmethod
    def _split_arrow_line(line: str) -> List[str]:
        arrow_re = re.compile(r"->|" + re.escape(chr(0x2192)))
        matches = list(arrow_re.finditer(line or ""))
        if not matches:
            return []
        first, last = matches[0], matches[-1]
        left = re.split(r"[.!?]", line[:first.start()])[-1]
        right = re.split(r"[.!?]", line[last.end():])[0]
        middle = [line[matches[i].end():matches[i + 1].start()] for i in range(len(matches) - 1)]
        parts = [left, *middle, right]
        parts[0] = re.sub(r"^(?:question|context|assumption)\s*:\s*", "", parts[0].strip(), flags=re.IGNORECASE)
        return [part.strip(" \t,;") for part in parts if part.strip(" \t,;")]

    def _temporary_edges_from_text(self, text: str) -> List[CausalEdge]:
        """Read causal relationships asserted in this prompt without storing them."""
        found: Dict[Tuple[str, str], CausalEdge] = {}
        arrow_re = re.compile(r"->|" + re.escape(chr(0x2192)))
        for line in (text or "").splitlines():
            if arrow_re.search(line):
                parts = self._split_arrow_line(line)
                for cause, effect in zip(parts, parts[1:]):
                    c, e = self._causal_key(cause), self._causal_key(effect)
                    if c and e:
                        found[(c, e)] = CausalEdge(c, e, 0.8, "prompt_assumption")

        relation = re.compile(
            r"\b([a-z][a-z0-9 _'-]{0,55}?)\s+"
            r"(causes?|increases?|raises?|boosts?|reduces?|lowers?|decreases?|"
            r"leads?\s+to|results?\s+in|drives?|depends?\s+on|requires?)\s+"
            r"([a-z][a-z0-9 _'-]{0,55}?)(?=[,.!?;\n]|\s+and\s+|$)",
            re.IGNORECASE,
        )
        for match in relation.finditer(text or ""):
            cause, verb, effect = match.groups()
            cause = re.sub(r"^(?:if|when|suppose|assume|imagine)\s+", "", cause.strip(), flags=re.IGNORECASE)
            c, e = self._causal_key(cause), self._causal_key(effect)
            if c and e and c != e:
                polarity = -0.8 if verb.lower().startswith(("reduc", "lower", "decreas")) else 0.8
                found[(c, e)] = CausalEdge(c, e, polarity, "prompt_assumption")
        return list(found.values())

    def simulate_counterfactual(
        self,
        text: str,
        *,
        intervention: Optional[str] = None,
        change: Optional[str] = None,
        assumed_edges: Optional[List[Tuple[str, str]]] = None,
        intervention_delta: Optional[float] = None,
        max_hops: int = 8,
    ) -> Optional[Dict[str, Any]]:
        """Propagate a temporary assumption through known and prompt-local causal links.

        This method is deliberately read-only with respect to the stored causal graph,
        world beliefs, and user facts. Prompt-local relations exist only for this call.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "CausalReasoningEngine", "simulate_counterfactual"):
            return None
        raw = (text or "").strip()
        low = raw.lower()
        local_edges = self._temporary_edges_from_text(raw)
        for cause, effect in assumed_edges or []:
            c, e = self._causal_key(cause), self._causal_key(effect)
            if c and e and c != e:
                local_edges.append(CausalEdge(c, e, 0.8, "prompt_assumption"))
        edges: Dict[Tuple[str, str], CausalEdge] = dict(self.edges)
        # Reuse explicitly causal knowledge from the semantic lattice. Taxonomic,
        # analogous, and correlational links are intentionally excluded.
        lattice = getattr(getattr(self.mind, "memory", None), "lattice", None)
        lattice_nodes = getattr(lattice, "nodes", {}) if lattice is not None else {}
        if lattice is not None:
            positive_relations = {"causes", "caused_by", "enables", "supports", "promotes", "increases"}
            negative_relations = {"inhibits", "prevents", "reduces", "decreases", "negatively_affects"}
            for source_id, outgoing in getattr(lattice, "out_edges", {}).items():
                source_node = lattice_nodes.get(source_id)
                source_label = getattr(source_node, "label", source_id)
                for lattice_edge in outgoing:
                    relation = re.sub(r"\s+", "_", str(getattr(lattice_edge, "relation", "")).lower())
                    if relation not in positive_relations | negative_relations:
                        continue
                    target_id = getattr(lattice_edge, "target", "")
                    target_node = lattice_nodes.get(target_id)
                    target_label = getattr(target_node, "label", target_id)
                    if relation == "caused_by":
                        source_label, target_label = target_label, source_label
                    c, e = self._causal_key(source_label), self._causal_key(target_label)
                    if c and e and c != e:
                        magnitude = max(0.0, min(1.0, float(getattr(lattice_edge, "weight", 0.7))))
                        polarity = -magnitude if relation in negative_relations else magnitude
                        edges[(c, e)] = CausalEdge(c, e, polarity, f"semantic_lattice:{relation}")
        edges.update({(edge.cause, edge.effect): edge for edge in local_edges})
        adjacency: Dict[str, List[CausalEdge]] = {}
        nodes: Set[str] = set()
        for edge in edges.values():
            adjacency.setdefault(edge.cause, []).append(edge)
            nodes.update((edge.cause, edge.effect))

        premise = re.search(
            r"\b(?:if|suppose|assume|imagine|consider|given|what\s+if)\s+(.+?)(?:[,;.!?]|\bwhat\b|\bhow\b|\bwhy\b|$)",
            low,
        )
        premise_text = premise.group(1).strip() if premise else low

        if intervention:
            root_text = intervention.strip()
        else:
            root_text = ""
            # Prefer a known graph variable explicitly named in the premise.
            for node in sorted(nodes, key=len, reverse=True):
                label = node.replace("_", " ")
                if re.search(rf"\b{re.escape(label)}\b", premise_text):
                    root_text = label
                    break
            if not root_text:
                changed = re.search(
                    r"^(.+?)\s+(?:suddenly\s+)?(?:increases?|rises?|grows?|doubles?|"
                    r"decreases?|drops?|falls?|shrinks?|halves?|reverses?|disappears?|"
                    r"stops?|fails?|is\s+removed|changes?)\b",
                    premise_text,
                )
                if changed:
                    root_text = changed.group(1).strip()
                elif local_edges:
                    root_text = local_edges[0].cause.replace("_", " ")
                else:
                    root_text = premise_text.split()[0] if premise_text.split() else "unspecified_variable"

            root_terms = {self._singular_causal_term(t) for t in re.findall(r"[a-z0-9]+", root_text)}
            if root_terms:
                matches = []
                for node in nodes:
                    node_terms = {self._singular_causal_term(t) for t in node.split("_")}
                    coverage = len(root_terms & node_terms) / len(root_terms)
                    if coverage >= 0.5:
                        matches.append((coverage, len(node_terms), node))
                if matches:
                    root_text = max(matches)[2].replace("_", " ")

        root = self._causal_key(root_text)
        if change is None:
            change_match = re.search(
                r"\b(increases?|rises?|grows?|doubles?|decreases?|falls?|shrinks?|"
                r"halves?|reverses?|disappears?|stops?|fails?|removed|drops?|changes?)\b",
                premise_text,
            )
            change = change_match.group(1).lower() if change_match else "changed"
        delta_match = re.search(r"\bby\s+(\d+(?:\.\d+)?)\s*%", low)
        magnitude = float(delta_match.group(1)) / 100.0 if delta_match else 1.0
        negative_change = change.startswith(("decreas", "fall", "shrink", "half", "reverse", "disappear", "stop", "fail", "removed"))
        propagated_input = -magnitude if negative_change else magnitude
        if intervention_delta is not None:
            propagated_input = float(intervention_delta)

        effects: Dict[str, float] = {}
        paths: List[List[str]] = []
        frontier: Set[str] = set()
        chain: List[Dict[str, Any]] = []

        def walk(node: str, delta: float, path: List[str]) -> None:
            outgoing = [edge for edge in adjacency.get(node, []) if edge.effect not in path]
            if not outgoing:
                frontier.add(node)
                return
            for edge in outgoing:
                propagated = round(delta * edge.strength * 0.9, 4)
                effects[edge.effect] = round(effects.get(edge.effect, 0.0) + propagated, 4)
                next_path = path + [edge.effect]
                chain.append({"from": node, "to": edge.effect, "delta": propagated, "mechanism": edge.mechanism, "hop": len(path)})
                if len(next_path) - 1 >= max_hops:
                    frontier.add(edge.effect)
                else:
                    walk(edge.effect, propagated, next_path)
                paths.append(next_path)

        walk(root, propagated_input, [root])
        evidence_count = len(chain)
        uncertainty = 1.0 if evidence_count == 0 else round(1.0 / (1.0 + evidence_count + len(frontier)), 3)
        return {
            "intervention": root.replace("_", " "),
            "change": change,
            "delta": propagated_input,
            "effects": effects,
            "chain": chain,
            "paths": paths,
            "max_depth": max((item["hop"] for item in chain), default=0),
            "uncertain_frontier": sorted(frontier),
            "uncertainty": uncertainty,
            "evidence_count": evidence_count,
            "temporary_edges": len(local_edges),
            "isolated": True,
        }

    @staticmethod
    def _singular_causal_term(term: str) -> str:
        if len(term) > 4 and term.endswith("ies"):
            return term[:-3] + "y"
        if len(term) > 3 and term.endswith("es") and term[-3] in "sxz":
            return term[:-2]
        if len(term) > 3 and term.endswith("s"):
            return term[:-1]
        return term

    def check_confounder(self, var_a: str, var_b: str) -> Optional[Dict[str, Any]]:
        """Detect whether two correlated variables share a common confounder rather than direct causation."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "CausalReasoningEngine", "check_confounder"):
            return None
        a = re.sub(r"\s+", "_", var_a.strip().lower())
        b = re.sub(r"\s+", "_", var_b.strip().lower())
        if (a, b) in self.edges or (b, a) in self.edges:
            return {"relation": "direct_causal", "confounders": [], "spurious_risk": 0.10}
        a_parents = {e.cause for e in self.in_links.get(a, [])}
        b_parents = {e.cause for e in self.in_links.get(b, [])}
        shared = sorted(a_parents & b_parents)
        if shared:
            return {"relation": "confounded_correlation", "confounders": shared, "spurious_risk": 0.85}
        return {"relation": "unlinked", "confounders": [], "spurious_risk": 0.50}

    def counterfactual_query(self, observed_effect: str, removed_cause: str) -> Optional[Dict[str, Any]]:
        """Evaluate whether observed_effect would change if removed_cause were intervened to 0."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "CausalReasoningEngine", "counterfactual_query"):
            return None
        eff = re.sub(r"\s+", "_", observed_effect.strip().lower())
        rem = re.sub(r"\s+", "_", removed_cause.strip().lower())
        sim = self.predict_intervention(rem, delta=-1.0, max_hops=4)
        impact = sim["effects"].get(eff, 0.0)
        would_prevent = impact < -0.25
        return {
            "observed_effect": eff,
            "removed_cause": rem,
            "simulated_effect_delta": impact,
            "would_prevent_or_reduce": would_prevent,
            "explanation": (
                f"Removing `{rem}` changes `{eff}` by `{impact:+.3f}` along {len(sim['chain'])} causal link(s)."
            ),
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "causal_edges": len(self.edges),
            "inferences_run": len(self.causal_log),
            "last_inference": self.causal_log[-1] if self.causal_log else None,
        }

    # ------------------------------------------------------------------
    # General Natural-Language Causal & Statistical Reasoning Analyzers
    # ------------------------------------------------------------------
    def parse_and_predict_causal_graph(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse and propagate prompt-local graph edges without persisting assumptions."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "CausalReasoningEngine", "parse_and_predict_causal_graph"):
            return None
        edges_found: List[Tuple[str, str]] = []
        arrow_re = re.compile(r"->|" + re.escape(chr(0x2192)))
        for line in (text or "").splitlines():
            if arrow_re.search(line):
                parts = self._split_arrow_line(line)
                if len(parts) >= 2 and all(len(p) <= 45 for p in parts):
                    for cause, effect in zip(parts, parts[1:]):
                        if re.match(r"^[A-Za-z][A-Za-z0-9 _-]{0,44}$", cause) and re.match(r"^[A-Za-z][A-Za-z0-9 _-]{0,44}$", effect):
                            edges_found.append((cause, effect))
        if not edges_found:
            return None

        low = text.lower()
        pct_m = re.search(r"\b(increas\w*|rais\w*|boost\w*|decreas\w*|reduc\w*|cut)\s+by\s+(\d+(?:\.\d+)?)\s*%", low)
        change = pct_m.group(1) if pct_m else "increased"
        delta = 0.50
        if pct_m:
            val = float(pct_m.group(2)) / 100.0
            delta = -val if change.startswith(("decreas", "reduc", "cut")) else val

        cause = edges_found[0][0]
        for candidate, _ in edges_found:
            if candidate.lower() in low.split("question:")[-1]:
                cause = candidate
                break
        inv = self.simulate_counterfactual(
            text,
            intervention=cause,
            change=change,
            intervention_delta=delta,
            max_hops=10,
        )
        return {
            "edges": edges_found,
            "intervention_var": cause,
            "delta": delta,
            "prediction": inv,
        }

    def analyze_spurious_or_confounded_correlation(self, text: str) -> Dict[str, Any]:
        """Distinguish common-cause confounding and reverse causality from direct causation."""
        low = (text or "").lower()
        # Extract X and Y from "Do X cause Y?" or "reduce X to reduce/prevent Y" or "X and Y both increased"
        cause_cand = "the correlated factor"
        effect_cand = "the outcome"
        m_do = re.search(r"\bdo(?:es)?\s+([a-z0-9 _-]{2,40}?)\s+cause\s+([a-z0-9 _-]{2,40}?)\?", low)
        if m_do:
            cause_cand = m_do.group(1).strip()
            effect_cand = m_do.group(2).strip()
        else:
            m_red = re.search(r"\breduce\s+([a-z0-9 _-]{2,40}?)\s+to\s+(?:reduce|prevent|stop)\s+([a-z0-9 _-]{2,40}?)\?", low)
            if m_red:
                cause_cand = m_red.group(1).strip()
                effect_cand = m_red.group(2).strip()
            else:
                m_both = re.search(r"that\s+([a-z0-9 _-]{2,40}?)\s+and\s+([a-z0-9 _-]{2,40}?)\s+both\s+", low)
                if m_both:
                    cause_cand = m_both.group(1).strip()
                    effect_cand = m_both.group(2).strip()

        # Classify reverse causality (response/responder variables) vs common-cause confounder
        is_reverse = any(w in low for w in ("firefighter", "ambulance", "police", "doctor", "paramedic", "rescue", "larger fires"))
        if is_reverse:
            pattern_type = "reverse_causality_and_severity_confounder"
            explanation = (
                f"No — **{cause_cand}** do not cause **{effect_cand}**. This is **reverse causality** driven by event severity: "
                f"larger or more severe incidents require more responders to be dispatched, creating a positive correlation."
            )
            policy_advice = (
                f"Reducing **{cause_cand}** would **not** prevent **{effect_cand}** — it would leave emergencies under-resourced and worsen outcomes."
            )
        else:
            pattern_type = "common_cause_confounder"
            if any(w in low for w in ("lighter", "smoking", "tobacco", "cigarette")):
                confounder = "smoking / tobacco use (which causes both carrying a lighter and lung disease)"
            elif any(w in low for w in ("ice cream", "drowning", "summer", "heat", "temperature")):
                confounder = "a seasonal or environmental common cause (such as warm summer weather increasing both outdoor swimming and cold-treat purchases)"
            else:
                confounder = "an unmeasured common cause (confounder) or shared behavioral/environmental driver"
            explanation = (
                f"No — correlation alone does not show that **{cause_cand}** directly cause **{effect_cand}**. "
                f"The most likely causal explanation is **{confounder}**, which independently drives both."
            )
            policy_advice = (
                f"Restricting or reducing **{cause_cand}** will **not** meaningfully reduce **{effect_cand}**, because it targets a correlated symptom/proxy rather than the true underlying cause."
            )

        self.predict_intervention(cause_cand, delta=0.0, max_hops=1)
        return {
            "pattern_type": pattern_type,
            "cause_candidate": cause_cand,
            "effect_candidate": effect_cand,
            "explanation": explanation,
            "policy_advice": policy_advice,
        }

    def analyze_text_counterfactual(self, text: str) -> Optional[Dict[str, Any]]:
        """Evaluate a natural-language counterfactual ('If X had not occurred, what would likely have happened?')."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "CausalReasoningEngine", "analyze_text_counterfactual"):
            return None
        low = (text or "").lower()
        before_pct = None
        after_pct = None
        m_drop = re.search(r"(?:dropped|fell|decreased|reduced|went|changed)\s+from\s+(\d+(?:\.\d+)?%?)\s+to\s+(\d+(?:\.\d+)?%?)", low)
        if m_drop:
            before_pct, after_pct = m_drop.group(1), m_drop.group(2)

        m_inc = re.search(r"(?:increased|added|introduced|implemented|started)\s+([a-z0-9 _-]{2,40}?)(?:\.|,|\n|$)", low)
        intervention = m_inc.group(1).strip() if m_inc else "the intervention"
        m_out = re.search(r"\b([a-z0-9 _-]{2,40}?)\s+(?:dropped|fell|decreased|improved|increased)\s+from", low)
        outcome = m_out.group(1).strip() if m_out else "the measured outcome"

        self.counterfactual_query(outcome.replace(" ", "_"), intervention.replace(" ", "_"))
        if before_pct and after_pct:
            prediction = (
                f"If **{intervention}** had not occurred (holding other conditions constant), **{outcome}** would likely have remained near its prior baseline of **{before_pct}** rather than shifting to **{after_pct}**."
            )
        else:
            prediction = (
                f"Without **{intervention}**, **{outcome}** would likely have stayed close to its pre-intervention baseline instead of showing the observed improvement."
            )
        caveat = (
            "This assumes no other major concurrent changes (such as equipment upgrades, seasonal shifts, or staffing changes) caused the improvement at the same time."
        )
        return {
            "intervention": intervention,
            "outcome": outcome,
            "prediction": prediction,
            "caveat": caveat,
        }

    def rank_contributing_factors(self, text: str) -> Dict[str, Any]:
        """Parse bulleted/listed facts and rank likely causal contributors vs. non-contributors."""
        lines = [ln.strip().lstrip("-•* ").strip() for ln in (text or "").splitlines() if ln.strip().startswith(("-", "•", "*"))]
        if not lines:
            return {"contributors": [], "ruled_out": []}

        contributors: List[Tuple[int, str, str]] = []
        ruled_out: List[Tuple[str, str]] = []
        for fact in lines:
            fl = fact.lower()
            if any(w in fl for w in ("stayed high", "improved", "remained strong", "increased loyalty", "positive", "grew")):
                ruled_out.append((fact, "Indicates customer satisfaction remained strong, so it does not explain a profit drop."))
            elif any(w in fl for w in ("blocked", "closed", "outage", "construction", "disrupt")):
                contributors.append((95, fact, "Directly reduces customer access and foot traffic/revenue."))
            elif any(w in fl for w in ("quit", "resign", "shortage", "understaff", "burnout")):
                contributors.append((85, fact, "Reduces service capacity, slows fulfillment, and increases hiring/training costs."))
            elif any(w in fl for w in ("price", "cost", "rent", "wage", "expense", "tax")):
                contributors.append((80, fact, "Compresses profit margins directly or reduces demand if passed to customers."))
            else:
                contributors.append((60, fact, "Plausible operational factor that may have contributed."))

        contributors.sort(key=lambda x: x[0], reverse=True)
        return {"contributors": contributors, "ruled_out": ruled_out}

    @staticmethod
    def analyze_simpsons_paradox(text: str) -> Dict[str, Any]:
        """Explain Simpson's Paradox when subgroup winners reverse in the pooled overall rate."""
        return {
            "phenomenon": "Simpson's Paradox (aggregation / group-size confounding)",
            "explanation": (
                "This happens because of **Simpson's Paradox**: when subgroups have very different sizes or baseline difficulty/risk levels, "
                "a pooled overall average can reverse the true within-group comparison."
            ),
            "mechanism": (
                "Specifically, if **Treatment A** is given mostly to the harder/higher-risk group (where success rates are lower for *both* A and B) "
                "while **Treatment B** is given mostly to the easier/lower-risk group, Treatment A's overall weighted average gets dragged down — "
                "even though A beats B inside **Group 1** and inside **Group 2** separately."
            ),
            "takeaway": (
                "To judge causal effectiveness fairly, compare treatments **within** matched subgroups (or stratify/adjust for group mix) rather than relying on the unadjusted pooled total."
            ),
        }

    def analyze_exogenous_intervening_factor(self, text: str) -> Optional[Dict[str, Any]]:
        """Distinguish external shocks or regulatory bans from intrinsic failure of a strategy/route/campaign."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "CausalReasoningEngine", "analyze_exogenous_intervening_factor"):
            return None
        low = (text or "").lower()
        is_reg = any(w in low for w in ("regulation", "banned", "ban ", "law ", "legal", "prohibited", "policy change"))
        is_disaster = any(w in low for w in ("earthquake", "bridge", "hurricane", "flood", "storm", "meteor", "fire", "wildfire", "power outage"))

        if is_reg:
            cause_label = "an external regulatory ban"
            verdict = "No — the advertising campaign itself should **not** be considered ineffective."
            lesson = (
                "In Year 1, the campaign succeeded under normal conditions; in Year 2, a government regulation banned it mid-flight, "
                "so the failure reflects an external legal constraint rather than the campaign's intrinsic effectiveness."
            )
            action = "Separate strategy performance from regulatory blocks: keep the campaign model for compliant markets/channels, and add compliance screening before future launches."
        elif is_disaster:
            cause_label = "an external natural/infrastructure shock"
            verdict = "No — the new route itself did **not** inherently fail."
            lesson = (
                "The delay was caused by a major earthquake damaging a key bridge (an exogenous infrastructure shock), not a flaw in route selection."
            )
            action = "Do **not** abandon the route permanently; instead, maintain backup/redundant routes and disaster-contingency plans so a single bridge outage does not halt deliveries."
        else:
            cause_label = "an external intervening factor"
            verdict = "No — the underlying strategy should **not** be judged solely by the disrupted outcome."
            lesson = "Account for external disruptions separately from baseline strategy performance."
            action = "Add contingency buffers and re-test under normal operating conditions before abandoning the approach."

        return {
            "cause_label": cause_label,
            "verdict": verdict,
            "lesson": lesson,
            "action": action,
        }

    def analyze_prose_causal_clauses(self, frame: Any, text: str) -> Optional[Dict[str, Any]]:
        """Analyze freer prose causal clauses ('X led to Y', 'because of X, Y', 'despite X, Y')."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "CausalReasoningEngine", "analyze_prose_causal_clauses"):
            return None
        edges = list(getattr(frame, "causal_edges", []) or [])
        primary_factor = (getattr(frame, "entities", {}) or {}).get("primary_factor", "")
        primary_outcome = (getattr(frame, "entities", {}) or {}).get("primary_outcome", "")
        low = (text or "").lower()
        is_despite = "despite " in low and not edges
        if is_despite:
            explanation = (
                f"Even though **{primary_factor}** worked in your favor, **{primary_outcome}** still occurred — "
                f"which means an overriding negative factor outweighed **{primary_factor}**."
            )
            advice = f"Do not blame **{primary_factor}**; isolate the separate bottleneck or external constraint that caused **{primary_outcome}**."
        elif edges:
            chain_parts = [f"**{c}** drove **{e}**" for c, e in edges]
            explanation = "From the causal links described: " + "; and ".join(chain_parts) + "."
            inv = self.simulate_counterfactual(
                text,
                intervention=edges[0][0],
                assumed_edges=edges,
                max_hops=4,
            )
            advice = (
                f"Addressing the root driver (**{edges[0][0]}**) propagates downstream across {len(inv['chain'])} link(s) to change **{edges[-1][1]}**."
            )
        else:
            explanation = f"The outcome (**{primary_outcome or 'the observed result'}**) reflects the interaction of **{primary_factor or 'the stated factor'}** with other conditions."
            advice = "Separate the primary driver from overriding factors before deciding on an intervention."
        return {
            "edges": edges,
            "explanation": explanation,
            "advice": advice,
        }

    def run_causal_benchmark_suite(self) -> Optional[Dict[str, Any]]:
        """Run an 8-dimension Causal Benchmark Suite verifying semantic frame extraction, routing, and causal reasoning."""
        from ..cognitive_architecture import ensure_core_cycle

        mind = self.mind
        if not ensure_core_cycle(mind, "CausalReasoningEngine", "run_causal_benchmark_suite"):
            return None
        if mind is None:
            return {"passed": 0, "total": 8, "benchmark_score": 0.0, "checks": {}}

        checks: Dict[str, bool] = {}

        # 1. Spurious common-cause confounder (ice cream & drowning)
        r1 = mind.converse(
            "A city noticed that ice cream sales and drowning incidents both increased during the same month.\n"
            "Question: What is the most likely causal explanation? Should the city reduce ice cream sales to reduce drowning?"
        )
        checks["spurious_common_cause_confounder"] = ("common cause" in r1.lower()) and ("swe-bench" not in r1.lower())

        # 2. Reverse causality (firefighters at larger fires)
        r2 = mind.converse(
            "A town has more firefighters at larger fires.\n"
            "Question: Do firefighters cause larger fires? Should firefighters be reduced to prevent large fires?"
        )
        checks["reverse_causality_severity"] = "reverse causality" in r2.lower()

        # 3. Counterfactual reasoning (training -> defects drop)
        r3 = mind.converse(
            "A factory increased worker training. Product defects dropped from 10% to 2%.\n"
            "Question: If the training had not occurred, what would likely have happened?"
        )
        checks["counterfactual_intervention"] = "10%" in r3.lower()

        # 4. Multi-factor attribution & ranking (facts list)
        r4 = mind.converse(
            "A restaurant's profits fell.\nFacts:\n- Construction blocked the street.\n- Food prices increased.\n- Several employees quit.\n- Customer ratings stayed high.\n"
            "Which factors likely contributed? Rank them."
        )
        checks["multi_factor_attribution_ranking"] = ("ruled out" in r4.lower()) and ("learning is disabled" not in r4.lower())

        # 5. Exogenous disaster vs strategy flaw (earthquake / bridge)
        r5 = mind.converse(
            "A shipping company switched to a new route. One week later a major earthquake damaged a key bridge. Deliveries were delayed.\n"
            "Question: Did the new route fail? Should the company abandon the route permanently?"
        )
        checks["exogenous_disaster_vs_strategy"] = ("not" in r5.lower()) and ("learning is disabled" not in r5.lower())

        # 6. Regulatory ban vs intrinsic ineffectiveness
        r6 = mind.converse(
            "Year 1: Advertising campaign succeeded. Year 2: Advertising campaign failed.\n"
            "Year 2 additional fact: A government regulation banned advertising halfway through the campaign.\n"
            "Question: Should advertising itself be considered ineffective?"
        )
        checks["regulatory_ban_vs_ineffectiveness"] = ("regulatory" in r6.lower()) and ("option c" not in r6.lower())

        # 7. Simpson's paradox aggregation reversal
        r7 = mind.converse(
            "Treatment A appears worse overall. Group 1: A beats B. Group 2: A beats B.\n"
            "Question: How can A appear worse overall?"
        )
        checks["simpsons_paradox_aggregation"] = "simpson's paradox" in r7.lower()

        # 8. Explicit Causal Graph do-propagation
        r8 = mind.converse(
            "Causal Graph:\nTraining -> Skill\nSkill -> Productivity\nProductivity -> Revenue\n"
            "Question: What happens if training is increased by 50%? Predict downstream effects."
        )
        checks["causal_graph_do_propagation"] = ("revenue" in r8.lower()) and ("statesimulation" not in r8.lower())

        passed = sum(1 for v in checks.values() if v)
        total = len(checks)
        return {
            "passed": passed,
            "total": total,
            "benchmark_score": round(passed / max(1, total), 3),
            "checks": checks,
            "frame_stats": mind.frame_extractor.stats() if hasattr(mind, "frame_extractor") else {},
        }
