"""
Data-Driven Thought-to-Answer Pipeline.

Replaces static hardcoded replies with live cognitive synthesis:
1. Grounds input via Neuro -> Symbolic + Spreading Activation
2. Runs Tribrid Reasoning + FOL Unification + Causal Rule Chaining
3. Retrieves supporting evidence from OfflineDocumentRAG & Consolidated Memory
4. Synthesizes a dynamic human-readable answer grounded in live state & data.
"""

import re
from typing import TYPE_CHECKING, Any, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from ..core import NoeticMind


class ThoughtToAnswerPipeline:
    """Connects consolidated data, reasoning, and NLG into one live pipeline."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    def _graph_evidence(
        self,
        grounded_nodes: List[Any],
        allow_cross_domain: bool = False,
    ) -> List[Tuple[str, str, str, float]]:
        """Collect direct, confidence-weighted facts attached to grounded concepts."""
        relations = {
            "causes", "triggers", "produces", "inhibits", "prevents",
            "suppresses", "reinforces", "enables", "part_of", "is_a",
            "contradicts", "analogous_to",
        }
        facts: List[Tuple[str, str, str, float]] = []
        seen: Set[Tuple[str, str, str]] = set()
        for node in grounded_nodes[:4]:
            edges = (
                self.mind.memory.lattice.out_edges.get(node.id, [])
                + self.mind.memory.lattice.in_edges.get(node.id, [])
            )
            for edge in edges:
                if edge.relation not in relations:
                    continue
                source = self.mind.memory.lattice.nodes.get(edge.source)
                target = self.mind.memory.lattice.nodes.get(edge.target)
                if not source or not target:
                    continue
                if not allow_cross_domain and source.domain != target.domain:
                    continue
                if edge.relation == "analogous_to" and not allow_cross_domain:
                    continue
                key = (source.id, edge.relation, target.id)
                if key in seen:
                    continue
                seen.add(key)
                facts.append((source.label, edge.relation, target.label, edge.weight))
        facts.sort(key=lambda item: item[3], reverse=True)
        return facts[:8]

    def _fact_sentence(self, fact: Tuple[str, str, str, float]) -> str:
        source, relation, target, _ = fact
        verbs = {
            "causes": "is recorded as causing",
            "triggers": "is recorded as triggering",
            "produces": "is recorded as producing",
            "inhibits": "is recorded as inhibiting",
            "prevents": "is recorded as preventing",
            "suppresses": "is recorded as suppressing",
            "reinforces": "is recorded as reinforcing",
            "enables": "is recorded as enabling",
            "part_of": "is part of",
            "is_a": "is a",
            "contradicts": "is recorded as contradicting",
            "analogous_to": "is analogous to",
        }
        return f"**{source}** {verbs[relation]} **{target}**."

    def answer_from_data_and_reasoning(self, query: str, grounded_nodes: List[Any], tone: str = "neutral") -> Optional[str]:
        """
        Execute full Neuro-Symbolic pipeline over consolidated data and synthesize
        an answer grounded in live graph activations, FOL derivations, and RAG passages.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "ThoughtToAnswerPipeline", "answer_from_data_and_reasoning"):
            return None
        primary = grounded_nodes[0]
        if getattr(primary.abstraction_level, "name", "") == "ARCHETYPE" and len(grounded_nodes) > 1:
            primary = grounded_nodes[1]
        context_ids = [n.id for n in grounded_nodes[:3]] if len(grounded_nodes) >= 2 else None
        allow_cross_domain = any(
            phrase in query.lower()
            for phrase in ("analogy", "analogous", "compare", "comparison", "versus", " vs ", "across domains", "similar to")
        )

        # 1. Non-linear abstract thinking (Spreading Activation + Gist + Analogies + Tribrid + Blend)
        thought = self.mind.think_abstractly(
            primary.id,
            context_instances=context_ids,
            enable_conceptual_blend=allow_cross_domain,
        )
        if not allow_cross_domain:
            thought["3_cross_domain_analogies"] = []
            thought["1_associative_resonance"] = [
                item for item in thought.get("1_associative_resonance", [])
                if item.get("id") == primary.id
                or self.mind.memory.lattice.nodes.get(item.get("id"), primary).domain == primary.domain
            ]
            hypotheses = thought.get("4_tribrid_reasoning", {}).get("abduced_hypotheses", [])
            thought["4_tribrid_reasoning"]["abduced_hypotheses"] = [
                hypothesis for hypothesis in hypotheses
                if not any(
                    node.label == hypothesis.get("candidate_cause") and node.domain != primary.domain
                    for node in self.mind.memory.lattice.all_nodes()
                )
            ]
        if hasattr(self.mind, "neuro_symbolic"):
            self.mind.neuro_symbolic.symbolic_to_neuro_feedback(primary.id, query, validated=True)

        # 2. First-Order Logic indirect derivations
        fol_derivs = self.mind.fol_engine.query(arg1=primary.id, limit=2) if hasattr(self.mind, "fol_engine") else []
        if not allow_cross_domain:
            fol_derivs = [
                derivation for derivation in fol_derivs
                if all(
                    concept_id in self.mind.memory.lattice.nodes
                    and self.mind.memory.lattice.nodes[concept_id].domain == primary.domain
                    for concept_id in derivation.conclusion[1:]
                )
            ]

        # 3. Supporting RAG passages (exclude episodic_chat and require at least one query token match)
        rag_hits = self.mind.rag_index.search(
            query, top_k=3, min_score=0.45, exclude_collections=["episodic_chat"]
        ) if hasattr(self.mind, "rag_index") else []
        _syn_key_toks = [
            w for w in re.findall(r"[a-z0-9]{4,}", query.lower())
            if w not in {"what", "about", "who", "where", "when", "why", "how", "this", "that", "tell", "does", "with", "from"}
        ]
        if _syn_key_toks and rag_hits:
            from ..language.retrieval_filter import filter_relevant_passages
            rag_hits = filter_relevant_passages(query, rag_hits, min_relevance=0.25)
        graph_facts = self._graph_evidence(grounded_nodes, allow_cross_domain=allow_cross_domain)
        past_turns = (
            self.mind.language.context_window.recall_related_past_turns(query)
            if hasattr(self.mind.language, "context_window") else []
        )

        # 4. Compose natural human prose via NLG
        base_reply = self.mind.language.nlg.abstract_explanation(primary, thought, depth="normal", tone=tone)

        extra_parts: List[str] = []
        if past_turns:
            q_terms = {w for w in re.findall(r"[a-z]{4,}", query.lower()) if w not in {"what", "when", "where", "which", "about", "that", "this", "with", "from"}}
            for pt in past_turns:
                raw_u = pt.get("user", "").strip()
                if (
                    not raw_u
                    or "\n" in raw_u
                    or len(raw_u) > 120
                    or "conversation log" in raw_u.lower()
                    or raw_u.lower().startswith(("actually my ", "my favorite ", "i like ", "i love ", "i prefer "))
                    or any(pk in raw_u.lower() for pk in ("my favorite", "what is my", "where do i", "what do i"))
                ):
                    continue
                if q_terms and not any(re.search(rf"\b{re.escape(qt)}\b", raw_u.lower()) for qt in q_terms):
                    continue
                prev_a = pt.get("assistant", "").replace("\n", " ").strip()[:180]
                if prev_a:
                    extra_parts.append(
                        f"This connects to an earlier question: you asked *\"{raw_u}\"*. "
                        f"I answered: *\"{prev_a}\"*"
                    )
                    break
        if graph_facts:
            rendered = [self._fact_sentence(fact) for fact in graph_facts[:4]]
            extra_parts.insert(0, "From my saved knowledge:\n" + "\n".join(f"- {fact}" for fact in rendered))
        if fol_derivs:
            d = fol_derivs[0]
            extra_parts.append(
                f"Logically, this also means **{d.subj_label}** {d.conclusion[0].replace('_', ' ')} **{d.obj_label}** (about {int(d.probability * 100)}% likely)."
            )
        if rag_hits:
            _asks_pers = any(pk in query.lower() for pk in ("my ", "favorite", "prefer", "name", "live"))
            _profane_or_noisy = ("goemotions", "fuck", "shit", "bitch", "wankers", "asshole", "bayless")
            passages = [
                f"[{src.replace('_', ' ')}] *\"{passage[:240]}\"*"
                for src, passage, _ in rag_hits
                if (
                    (_asks_pers or not any(pk in passage.lower() for pk in ("your favorite ", "my favorite ", "your name is ", "your **location**", "from what you shared:")))
                    and not any(bad in f"{src} {passage}".lower() for bad in _profane_or_noisy)
                )
            ][:2]
            if passages:
                extra_parts.append("Supporting passages from local memory:\n" + "\n".join(f"- {p}" for p in passages))

        matching_eps = [
            ep for ep in reversed(self.mind.memory.episodes[-20:])
            if primary.id in ep.focal_concepts
        ]
        if matching_eps:
            extra_parts.append(f"From past experience, I remember: *{matching_eps[0].narrative[:140]}*")

        if extra_parts:
            return base_reply + "\n\n" + "\n".join(extra_parts)
        return base_reply

    def autonomous_recall_answer(self, query: str) -> Optional[str]:
        """Automatically recall relevant facts from OfflineDocumentRAG strictly under Core authority."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "ThoughtToAnswerPipeline", "autonomous_recall_answer"):
            return None
        low = query.lower()
        exclude = ["episodic_chat"]
        if not any(k in low for k in ("bug", "patch", "django", "astropy", "traceback", "swebench", "diff", "skill")):
            exclude.append("code_snippets")
        rag_hits = self.mind.rag_index.search(
            query, top_k=3, min_score=0.45, exclude_collections=exclude
        ) if hasattr(self.mind, "rag_index") else []
        rag_hits = [
            (src, txt, sc) for src, txt, sc in rag_hits
            if not src.startswith(("hi_hellaswag", "hi_go_emotions", "hi_fig_qa", "learned_qa_", "learned_interactions", "validated_answers"))
        ]
        # Require at least one key entity/content token from the query to appear in the passage
        key_toks = [
            w for w in re.findall(r"[a-z0-9]{3,}", low)
            if w not in {"what", "about", "who", "where", "when", "why", "how", "the", "this", "that", "tell", "check", "internet", "online"}
        ]
        if rag_hits:
            from ..language.retrieval_filter import filter_relevant_passages
            rag_hits = filter_relevant_passages(query, rag_hits, min_relevance=0.25)
        if rag_hits:
            import re as _re
            cleaned_parts = []
            for _, txt, _ in rag_hits[:2]:
                part = txt.strip()
                if "A:" in part and "Q:" in part:
                    part = part.split("A:", 1)[1].strip()
                # Strip internal epistemic log brackets like [FACT | Wikipedia (...) | 2026-12-03 | ...]
                part = _re.sub(r"\s*\[(?:FACT|INFERENCE|SPECULATION|OBSERVATION)\s*\|[^\]]*\]\s*", " ", part).strip()
                # Convert trailing "(Wikipedia (Title))" into a clean source citation
                src_m = _re.search(r"\((Wikipedia\s*\([^)]+\))\)\s*$", part)
                if src_m:
                    src_lbl = src_m.group(1)
                    part = part[:src_m.start()].strip()
                    if src_lbl not in part:
                        part = f"{part} *(source: {src_lbl})*"
                if part and not any(part[:40].lower() == prev[:40].lower() for prev in cleaned_parts):
                    cleaned_parts.append(part)
            passages = " ".join(cleaned_parts).strip()
            return passages[:420] if passages else None
        return None

    def dynamic_state_reply(self, kind: str) -> str:
        """Generate dynamic, data-grounded conversational replies for greetings & check-ins."""
        snap = self.mind.introspect()
        wm_labels = [
            self.mind.memory.lattice.nodes[cid].label
            for cid in snap.get("working_memory", [])
            if cid in self.mind.memory.lattice.nodes
        ]
        recent_ep = self.mind.memory.episodes[-1].context_cue if self.mind.memory.episodes else "exploring new ideas"
        dom = snap.get("dominant_thought") or (wm_labels[0] if wm_labels else "open curiosity")
        clean_dom = dom.split("[")[0].strip()

        if kind == "greeting":
            return (
                f"Hey! I'm {self.mind.name}. Good to see you — what's on your mind today? "
                f"We can chat, look something up, or build something together."
            )
        if kind == "how_are_you":
            return (
                f"I'm doing well and thinking clearly! How are you doing today, "
                f"and what would you like to talk about or work on?"
            )
        return f"I'm here and listening — what would you like to explore?"
