"""
Cognitive Ingestion Engine.

Parses raw, unstructured text (articles, textbooks, notes, reports)
into concepts, taxonomic tree links, causal graph edges, and episodic memories.
"""

from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple
from ..memory.models import AbstractionLevel, ConceptNode
from ..metacognition.state_events import CognitiveEventType

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class IngestionResult:
    document_title: str
    concepts_discovered: List[str]
    synapses_formed: List[Dict[str, Any]]
    governing_themes: List[str]
    episodic_trace_id: str
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.document_title,
            "concepts_count": len(self.concepts_discovered),
            "synapses_count": len(self.synapses_formed),
            "concepts": self.concepts_discovered,
            "synapses": self.synapses_formed,
            "themes": self.governing_themes,
            "episode_id": self.episodic_trace_id,
            "summary": self.summary,
        }


class CognitiveIngestionEngine:
    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    def _slugify(self, text: str) -> str:
        clean = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
        return f"ingest_{clean[:26]}" if clean else "ingest_node"

    def ingest_text(
        self,
        title: str,
        raw_text: str,
        default_domain: str = "general_knowledge",
        source: Optional[str] = None,
        source_confidence: float = 0.68,
    ) -> IngestionResult:
        """
        Parses raw text, extracts concepts and relational patterns,
        wires the semantic lattice, and commits an episodic memory trace.
        """
        if not self.mind.permissions.allow_learning:
            return IngestionResult(
                document_title=title,
                concepts_discovered=[],
                synapses_formed=[],
                governing_themes=[default_domain],
                episodic_trace_id="",
                summary="Learning is disabled by the current permissions; no document data was stored.",
            )

        paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [raw_text.strip()]

        discovered_concept_nodes: Dict[str, ConceptNode] = {}
        formed_synapses: List[Dict[str, Any]] = []
        evidence_source = source or f"User-provided document: {title}"

        # Patterns for relation extraction
        relation_patterns = [
            (re.compile(r"([^,.;\n]+?)\s+(?:causes?|leads?\s+to|triggers?|drives?|generates?)\s+([^,.;\n]+)", re.IGNORECASE), "causes"),
            (re.compile(r"([^,.;\n]+?)\s+(?:inhibits?|prevents?|suppresses?|blocks?|damps?)\s+([^,.;\n]+)", re.IGNORECASE), "inhibits"),
            (re.compile(r"([^,.;\n]+?)\s+(?:is\s+a|is\s+an|acts?\s+as\s+a|classified\s+as\s+a)\s+([^,.;\n]+)", re.IGNORECASE), "is_a"),
            (re.compile(r"([^,.;\n]+?)\s+(?:mirrors?|resembles?|is\s+analogous\s+to|parallels?)\s+([^,.;\n]+)", re.IGNORECASE), "analogous_to"),
            (re.compile(r"([^,.;\n]+?)\s+(?:correlates?\s+with|associated\s+with)\s+([^,.;\n]+)", re.IGNORECASE), "associated_with"),
        ]

        for para in paragraphs:
            para_concepts: List[ConceptNode] = []
            sentences = re.split(r"[.!?]\s+", para)

            for sentence in sentences:
                for pattern, rel in relation_patterns:
                    for match in pattern.finditer(sentence):
                        src_raw = match.group(1).strip()
                        tgt_raw = match.group(2).strip()

                        # Filter out invalid sentence fragments
                        if len(src_raw.split()) > 5 or len(tgt_raw.split()) > 5:
                            continue
                        if len(src_raw) < 3 or len(tgt_raw) < 3:
                            continue

                        # Ground or create nodes
                        src_node = self._resolve_node(src_raw, default_domain)
                        tgt_node = self._resolve_node(tgt_raw, default_domain)

                        discovered_concept_nodes[src_node.id] = src_node
                        discovered_concept_nodes[tgt_node.id] = tgt_node
                        para_concepts.extend([src_node, tgt_node])

                        is_hierarchical = (rel == "is_a")
                        self.mind.link(
                            source_id=src_node.id,
                            target_id=tgt_node.id,
                            relation=rel,
                            weight=0.82,
                            is_hierarchical=is_hierarchical,
                        )
                        self.mind.world_state.record_claim(
                            f"{src_node.label} {rel.replace('_', ' ')} {tgt_node.label}",
                            "INFERENCE",
                            evidence_source,
                            confidence=max(0.05, min(0.99, source_confidence * 0.72)),
                            domain=default_domain,
                            belief_key=f"{src_node.label.lower()}|{rel}|{tgt_node.label.lower()}",
                        )
                        formed_synapses.append({
                            "source": src_node.label,
                            "target": tgt_node.label,
                            "relation": rel,
                        })

            # Hebbian co-activation for concepts appearing in the same paragraph
            unique_para = list({n.id: n for n in para_concepts}.values())
            for i in range(len(unique_para)):
                for j in range(i + 1, len(unique_para)):
                    self.mind.memory.connect(
                        source_id=unique_para[i].id,
                        target_id=unique_para[j].id,
                        relation="co_occurs_with",
                        weight=0.45,
                        is_hierarchical=False,
                    )

        # Commit episodic memory trace
        focal_ids = list(discovered_concept_nodes.keys())[:6]
        ep = self.mind.experience_episode(
            context_cue=f"Ingested document: '{title}'",
            narrative=raw_text[:350] + ("..." if len(raw_text) > 350 else ""),
            focal_concepts=focal_ids,
            emotional_valence=0.5,
            outcomes={
                "concepts_extracted": len(discovered_concept_nodes),
                "synapses_formed": len(formed_synapses),
            },
        )
        if hasattr(self.mind, "rag_index"):
            self.mind.rag_index.index_document(title, raw_text)

        summary = (
            f"Ingested '{title}': Extracted {len(discovered_concept_nodes)} concepts "
            f"and {len(formed_synapses)} synaptic connections across {len(paragraphs)} paragraph(s)."
        )

        return IngestionResult(
            document_title=title,
            concepts_discovered=[n.label for n in discovered_concept_nodes.values()],
            synapses_formed=formed_synapses,
            governing_themes=[default_domain],
            episodic_trace_id=ep.id,
            summary=summary,
        )

    def _resolve_node(self, phrase: str, domain: str) -> ConceptNode:
        clean = re.sub(r"^(?:the|a|an)\s+", "", phrase.strip(), flags=re.IGNORECASE).strip()
        hits = self.mind.language.ground_concepts(clean, max_hits=1)
        if hits and hits[0][1] >= 1.6:
            return hits[0][0]

        cid = self._slugify(clean)
        node = self.mind.perceive_concept(
            concept_id=cid,
            label=clean.title(),
            domain=domain,
            level=AbstractionLevel.CATEGORICAL,
            properties={"aliases": [clean.lower()]},
            focus=False,
        )
        return node
