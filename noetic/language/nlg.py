"""
Natural Language Generation (NLG) Cortex.

Synthesizes warm, articulate, varied, human-sounding prose from NoeticMind's
non-linear cognitive structures (spreading activation, tribrid hypotheses,
analogies, conceptual blends, multi-hop chains, AST reports, and dataset ingestion).
"""

import re
from typing import Any, Dict, List, Optional


class NaturalLanguageGenerator:
    """
    Generates natural, human-like dialogue responses grounded strictly in
    observed cognitive structures and reasoning outputs.
    """

    def __init__(self):
        self._turn_counter = 0

    def _pick(self, options: List[str]) -> str:
        idx = self._turn_counter % len(options)
        self._turn_counter += 1
        return options[idx]

    def _humanize(self, text: str) -> str:
        """Convert snake_case identifiers and raw technical strings into clean human prose."""
        cleaned = re.sub(r"([a-z0-9])_([a-z0-9])", r"\1 \2", str(text))
        cleaned = re.sub(r"([a-z0-9])_([a-z0-9])", r"\1 \2", cleaned)
        return cleaned.strip()

    def _humanize_principle(self, principle: str) -> str:
        text = self._humanize(principle)
        text = re.sub(r"^Invariant Principle of '[^']+':\s*", "", text)
        text = re.sub(r"Operates as an instance of '([^']+)' governed by \[[^\]]+\]\s*", r"It follows the pattern of \1, ", text)
        text = re.sub(r"independent of '[^']+' surface substrate\.?", "working the same way no matter what field it appears in.", text)
        return text.strip()

    def _humanize_explanation(self, explanation: str) -> str:
        text = self._humanize(explanation)
        text = text.replace("Observation '", "").replace("'", "")
        text = re.sub(r"Non-linear structural isomorphism discovered:\s*", "", text)
        text = re.sub(r"\s*via shared roles \[[^\]]+\]\s*(?:under invariant archetype .*)?", "", text)
        text = re.sub(r"\(([^)]+?)\s*->\s*([^)]+?)\)", r"(bridging \1 to \2)", text)
        return text.strip()

    def greeting(self, name: str, total_concepts: int, total_synapses: int, domain_count: int) -> str:
        openers = [
            f"Hey! I'm {name}, running 100% offline with {total_concepts} connected concepts and {total_synapses} living pathways across {domain_count} domains.",
            f"Hello! Good to talk with you. I'm {name}, holding {total_concepts} concepts and {total_synapses} connections across {domain_count} fields — completely offline.",
        ]
        return (
            f"{self._pick(openers)}\n\n"
            f"You can talk to me naturally about anything — ask *why* something happens, "
            f"compare two different worlds (like how the immune system mirrors cybersecurity), "
            f"check English grammar, prove logical causal chains, paste Python code (`parse code:`), "
            f"or teach me new facts directly in plain English."
        )

    def small_talk(self, kind: str, dominant_thought: Optional[str], load: float) -> str:
        if kind == "how_are_you":
            clean_dom = re.sub(r"\s*\[[^\]]+\]", "", dominant_thought) if dominant_thought else None
            focus_note = (
                f"Right now my thoughts have been drifting around *{clean_dom}*."
                if clean_dom
                else "My mind is clear and ready."
            )
            return (
                f"I'm doing well — thinking clearly, alert, curious, and ready to think with you! {focus_note} "
                f"What's on your mind today?"
            )
        if kind == "thanks":
            return self._pick([
                "You're very welcome! Let me know where you'd like to take this next.",
                "Anytime! That was a great thread to explore together.",
                "Glad that clicked. Want to dig deeper or branch into something new?",
            ])
        if kind == "agree":
            return self._pick([
                "Exactly — that pattern holds up cleanly across domains. Want to push it further or look at another angle?",
                "Right! That's what makes the underlying structure so compelling. Where should we go from here?",
            ])
        if kind == "capabilities":
            return (
                "I run **100% offline** using my own independent non-linear cognitive engine — no external LLM APIs or cloud calls.\n\n"
                "Here is what we can do together in plain language:\n"
                "  • **Think & Explain**: Ask *why* or *how* anything works across anatomy, physics, software, economics, or everyday life.\n"
                "  • **Cross-Domain Analogies & Blends**: Ask how two distant things compare, or ask *\"what if X worked like Y?\"*.\n"
                "  • **Teach & Remember**: Tell me facts directly (*\"remember that chronic stress suppresses immunity\"*) and I'll wire them permanently.\n"
                "  • **Understand Code (AST)**: Paste Python code after `parse code:` and I'll map its structure to universal archetypes.\n"
                "  • **Build Applications**: Say `build app: a task manager` to create a runnable local web app with persistent local data and JSON/CSV import/export; external connections are disabled. Say `inspect project: <folder>` to review and index an existing project.\n"
                "  • **Write & Repair Code**: Use `generate code:`, `debug code:`, `fix code:`, or `recreate code:` for focused Python work.\n"
                "  • **Math & System Analysis**: Use `sympy: x^2 = 9` for symbolic math, `z3: x > 3 and x < 8` for constraint solving, or `stress test: <system description>` to run a 500-trial simulation.\n"
                "  • **Ingest Local Data**: Ask me to read local `.txt`, `.md`, `.csv`, `.json`, `.jsonl`, or `.py` files/folders, or use the built-in offline knowledge base."
            )
        return "I'm listening — tell me what you're thinking about."

    def introspection(self, meta: Dict[str, Any]) -> str:
        dom = meta.get("dominant_thought") or "open, unfocused curiosity"
        wm = ", ".join(meta.get("working_memory") or []) or "nothing pinned yet"
        shifts = meta.get("recent_internal_changes") or []
        recent_str = "; ".join(e["description"] for e in shifts[-3:]) if shifts else "quiet baseline activity"
        return (
            f"Looking inward right now, my attention is centered on **{dom}**, with [{wm}] active in working memory.\n\n"
            f"{meta.get('self_reflection', '')} "
            f"Cognitive load sits at {meta['cognitive_load']}, entropy at {meta['internal_entropy']}, and dissonance at {meta['dissonance_level']}.\n"
            f"Recent shifts inside me: {recent_str}."
        )

    def teaching_confirmation(self, src_label: str, rel: str, tgt_label: str, meta: Dict[str, Any]) -> str:
        rel_human = {
            "causes": "causes",
            "triggers": "triggers",
            "inhibits": "inhibits",
            "contradicts": "contradicts",
            "reinforces": "reinforces",
            "analogous_to": "mirrors",
            "is_a": "is a type of",
        }.get(rel, rel.replace("_", " "))
        openers = [
            f"Got it — I've learned that **{src_label}** {rel_human} **{tgt_label}**",
            f"Makes sense — I've connected **{src_label}** {rel_human} **{tgt_label}**",
            f"Understood — I've noted that **{src_label}** {rel_human} **{tgt_label}**",
            f"Saved that link: **{src_label}** {rel_human} **{tgt_label}**",
        ]
        return (
            f"{self._pick(openers)} and wired `({src_label}) --[{rel}]--> ({tgt_label})` into my semantic lattice.\n"
            f"Bringing those together also sparked a new episodic trace in my working memory ({meta['self_reflection']})."
        )

    def conceptual_blend(self, node_a: Any, node_b: Any, blend: Any, meta: Dict[str, Any]) -> str:
        roles_lines = [f"• **{k.title()}**: {v}" for k, v in list(blend.synthesized_roles.items())[:3]]
        roles_block = "\n".join(roles_lines)
        return (
            f"Imagine merging **{node_a.label}** from *{node_a.domain.replace('_', ' ')}* with "
            f"**{node_b.label}** from *{node_b.domain.replace('_', ' ')}*. Beneath the surface, both tap into a deeper universal pattern: "
            f"*{blend.generic_space}*.\n\n"
            f"**What emerges from that blend:**\n{blend.counterfactual_insight}\n\n"
            f"**How their mechanics fuse together:**\n{roles_block}\n\n"
            f"Synthesizing that hybrid shifted my internal entropy to {meta['internal_entropy']}, and I've saved it as `{blend.id}`."
        )

    def analogy_comparison(self, top_a: Dict[str, Any], other_analogies: List[Dict[str, Any]], meta: Dict[str, Any], primary_label: str) -> str:
        score_pct = int(top_a["structural_score"] * 100)
        lines = [
            f"When you compare **{top_a['source']}** to **{top_a['target']}**, they look completely different on the surface, "
            f"yet under the hood they mirror each other closely (**{score_pct}%** structural fit)."
        ]
        if top_a.get("abstract_archetype"):
            lines.append(f"Both follow the same universal pattern: *{top_a['abstract_archetype']}*.")

        if top_a.get("role_alignments"):
            lines.append("\nHere is how their parts line up:")
            for role, alignment in list(top_a["role_alignments"].items())[:4]:
                parts = alignment.split(" <==> ")
                if len(parts) == 2:
                    lines.append(f"  • **{role.title()}**: {self._humanize(parts[0])} mirrors {self._humanize(parts[1])}")
                else:
                    lines.append(f"  • **{role.title()}**: {self._humanize(alignment)}")

        lines.append(f"\n**The big takeaway:** {self._humanize_explanation(top_a['insight_statement'])}")

        if other_analogies:
            lines.append(f"\nInterestingly, that same pattern also shows up in **{other_analogies[0]['target']}**.")

        lines.append(
            f"\n*(Internal State — currently focused on {meta.get('dominant_thought') or primary_label})*"
        )
        return "\n".join(lines)

    def abstract_explanation(self, primary: Any, thought: Dict[str, Any], depth: str = "normal", tone: str = "neutral") -> str:
        domain_clean = self._humanize(primary.domain)
        tone_prefix = {
            "stressed": "Take a breath — let's break this down calmly. ",
            "confused": "Let's make this crystal clear step by step. ",
            "excited": "That's a great spark of curiosity! ",
            "curious": "",
            "neutral": "",
        }.get(tone, "")
        opener = self._pick([
            f"{tone_prefix}Let's look at **{primary.label}** in *{domain_clean}*:",
            f"{tone_prefix}Here is how I think about **{primary.label}** ({domain_clean}):",
            f"{tone_prefix}In *{domain_clean}*, **{primary.label}** comes down to a clear pattern:",
            f"{tone_prefix}Let's break down **{primary.label}** (*{domain_clean}*):",
            f"{tone_prefix}Thinking through **{primary.label}** in *{domain_clean}*:",
            f"{tone_prefix}When you look at **{primary.label}** ({domain_clean}), here is what stands out:",
        ])
        sections = [opener]

        gist = thought.get("2_abstract_gist")
        if gist and str(gist.get("structural_archetype", "")).strip().lower() != primary.label.strip().lower():
            gist_lead = self._pick([
                f"\nAt its core, **{primary.label}** works like a *{gist['structural_archetype']}* — ",
                f"\nThe main idea behind **{primary.label}** is *{gist['structural_archetype']}* — ",
                f"\nIn plain terms, **{primary.label}** behaves like a *{gist['structural_archetype']}* — ",
            ])
            sections.append(f"{gist_lead}{self._humanize_principle(gist['transferable_principle'])}")

        hyps = thought.get("4_tribrid_reasoning", {}).get("abduced_hypotheses", [])
        if hyps:
            hyp_limit = 4 if depth == "deep" else 3
            sections.append(self._pick([
                "\n**Hypotheses on why and how this works:**",
                "\n**Hypotheses on what's driving this:**",
                "\n**Key hypotheses behind this:**",
            ]))
            for i, h in enumerate(hyps[:hyp_limit], 1):
                conf_pct = int(h["confidence"] * 100)
                sections.append(f"  {i}. **{h['candidate_cause']}** — {self._humanize_explanation(h['explanation'])} *(about {conf_pct}% likely)*")

        analogies = thought.get("3_cross_domain_analogies", [])
        if analogies:
            top_a = analogies[0]
            analogy_lead = self._pick([
                f"\nStepping across domains, this closely mirrors **{top_a['target']}**",
                f"\nYou can see a similar pattern in **{top_a['target']}**",
                f"\nIn another field, this behaves a lot like **{top_a['target']}**",
            ])
            sections.append(
                f"{analogy_lead} ({int(top_a['structural_score'] * 100)}% fit) — {self._humanize_explanation(top_a['insight_statement'])}"
            )

        hits = [h for h in thought.get("1_associative_resonance", []) if h["id"] != primary.id][:4]
        if hits:
            hit_names = ", ".join(f"*{h['label']}*" for h in hits)
            hits_lead = self._pick([
                f"\nThis also brings to mind {hit_names}.",
                f"\nRelated ideas that tie into this: {hit_names}.",
                f"\nIt also connects closely with {hit_names}.",
            ])
            sections.append(hits_lead)

        return "\n".join(sections)

    def multihop_chains(self, source_label: str, chains: List[Any]) -> str:
        if not chains:
            return f"I searched across domains from **{source_label}**, but I don't yet have enough multi-hop bridges to form a 3-domain chain. Teach me a link or ingest more data and I'll connect it!"
        lines = [f"Here are the cross-domain leaps I found starting from **{source_label}**:"]
        for c in chains[:3]:
            lines.append(
                f"  • **{' -> '.join(c.chain_labels)}** *(across {' -> '.join(c.domains_traversed)})*: {c.emergent_insight}"
            )
        return "\n".join(lines)

    def ast_report(self, report: Any) -> str:
        cls_str = ", ".join(report.classes_extracted) if report.classes_extracted else "no classes"
        fn_str = ", ".join(report.functions_extracted) if report.functions_extracted else "no functions"
        arch_str = ", ".join(report.algorithmic_archetypes) if report.algorithmic_archetypes else "general procedural flow"
        bio_str = ", ".join(report.analogous_natural_systems) if report.analogous_natural_systems else "cellular signaling pathways"
        return (
            f"💻 **AST & Code Understanding Report:**\n"
            f"{report.summary}\n\n"
            f"I parsed the code structure and found **{cls_str}** along with **{fn_str}**. "
            f"Under the hood, its logic maps to *{arch_str}*, which behaves much like *{bio_str}* in biology.\n\n"
            f"• **Extracted Classes:** {report.classes_extracted or 'None'}\n"
            f"• **Extracted Functions:** {report.functions_extracted or 'None'}\n"
            f"• **Governing Algorithmic Archetypes:** {report.algorithmic_archetypes}\n"
            f"• **Natural Biological Equivalents:** {report.analogous_natural_systems}\n\n"
            f"I've woven these abstractions into my semantic lattice under `software_architecture`."
        )

    def dataset_ingested(self, summary: Any, episode_id: Optional[str] = None) -> str:
        if summary.status.startswith("error:") or summary.status.startswith("denied:"):
            return f"I couldn't ingest `{summary.dataset_name}` ({summary.source}) because: `{summary.status}`."
        facts_list = "\n".join(f"  • {f}" for f in summary.sample_facts[:5]) or "  • General conceptual nodes integrated."
        ep_note = f"\n🧠 Recorded an episodic learning memory trace `{episode_id}`." if episode_id else ""
        source_label = {
            "huggingface": "Hugging Face Dataset",
            "kaggle": "Kaggle Dataset",
            "local_file": "Local Data",
            "wikipedia": "Wikipedia Knowledge",
            "url": "Web URL Data",
        }.get(summary.source, summary.source.replace("_", " ").title())
        return (
            f"🌐 **{source_label} Ingested: `{summary.dataset_name}`**\n"
            f"I read {summary.rows_processed} item(s) and integrated **{summary.concepts_added} concepts** "
            f"and **{summary.synapses_added} synapses** into my cognitive lattice!\n\n"
            f"📋 **Sample Extracted Facts:**\n{facts_list}{ep_note}"
        )

    def novel_concept_curiosity(self, novel_label: str, near_labels: List[str], working_memory: List[str]) -> str:
        near_str = ", ".join(f"*{lbl}*" for lbl in near_labels) if near_labels else "my active mental context"
        lead = self._pick([
            f"I haven't run into **\"{novel_label}\"** before, so I just added it to working memory.",
            f"**\"{novel_label}\"** is new to me, so I'm keeping it in working memory while we talk.",
            f"I haven't come across **\"{novel_label}\"** yet, so I've brought it into focus.",
        ])
        return (
            f"{lead} "
            f"Through Hebbian co-activation, my mind is already starting to link it with {near_str}.\n\n"
            f"How does it fit into the bigger picture? You can tell me naturally — for instance, "
            f"*\"remember that {novel_label} causes ...\"* or *\"{novel_label} is like ...\"*."
        )

    def counterfactual_cascade(self, target: Any, supported: List[str], unchecked: List[str]) -> str:
        lines = [f"If **{target.label}** were suddenly removed or stopped functioning:"]
        if supported:
            lines.append(f"  • Everything it normally sustains or drives would weaken or stall: **{', '.join(supported[:4])}**.")
        if unchecked:
            lines.append(f"  • Threats or pressures it normally keeps in check would run unchecked: **{', '.join(unchecked[:4])}**.")
        if not supported and not unchecked:
            lines.append(
                f"  • Its immediate neighborhood in *{target.domain.replace('_', ' ')}* would lose a key structural node, "
                f"forcing neighboring pathways to reroute."
            )
        return "\n".join(lines)

    def contrast_comparison(self, node_a: Any, node_b: Any) -> str:
        roles_a = set(node_a.structural_roles.keys())
        roles_b = set(node_b.structural_roles.keys())
        shared_roles = sorted(roles_a & roles_b)
        only_a = sorted(roles_a - roles_b)
        only_b = sorted(roles_b - roles_a)
        lines = [
            f"Comparing **{node_a.label}** (*{node_a.domain.replace('_', ' ')}*) vs. **{node_b.label}** (*{node_b.domain.replace('_', ' ')}*):"
        ]
        lines.append(
            f"  • **Where they differ:** `{node_a.label}` operates at the *{node_a.abstraction_level.name.lower()}* level "
            f"in {node_a.domain.replace('_', ' ')}, while `{node_b.label}` operates at the *{node_b.abstraction_level.name.lower()}* level "
            f"in {node_b.domain.replace('_', ' ')}."
        )
        if only_a or only_b:
            lines.append(
                f"  • **Unique mechanisms:** `{node_a.label}` has {only_a or ['domain-specific behavior']}, "
                f"whereas `{node_b.label}` has {only_b or ['its own substrate']}."
            )
        if shared_roles:
            lines.append(f"  • **Shared structural ground:** Both still share functional roles around `{', '.join(shared_roles)}`.")
        return "\n".join(lines)

    def conversation_recap(self, history: List[Dict[str, str]], active_labels: List[str]) -> str:
        if not history:
            return "We just started talking — nothing in our conversation history yet!"
        recent = history[-4:]
        turns = "\n".join(f"  • You asked/shared: *\"{h['user'][:80]}\"*" for h in recent)
        topics_str = ", ".join(f"**{lbl}**" for lbl in active_labels) if active_labels else "open exploration"
        return (
            f"Here is a quick recap of what we've been exploring together (focused around {topics_str}):\n"
            f"{turns}"
        )
