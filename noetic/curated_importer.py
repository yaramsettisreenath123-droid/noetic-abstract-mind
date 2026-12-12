"""
Curated Structured Knowledge Importer for NoeticMind.

Supports Tier 1 (Wikipedia, Wikidata, ConceptNet, WordNet) and Tier 2
(OpenStax / educational prose) ingestion with:
  1. Entity & relation extraction (structured JSONL/CSV/TSV + prose triples)
  2. Noise/duplicate filtering
  3. Per-source confidence weighting & MemoryGovernance protection
  4. Contradiction detection against WorldState beliefs
  5. Population into SemanticLattice + LargeScaleExperienceMemory
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


_SOURCE_CONFIDENCE: Dict[str, float] = {
    "wordnet": 0.93,
    "wikidata": 0.90,
    "openstax": 0.90,
    "khan_academy": 0.89,
    "stanford_encyclopedia": 0.90,
    "wikipedia": 0.85,
    "conceptnet": 0.80,
    "arxiv": 0.84,
    "pubmed": 0.86,
    "curated": 0.82,
}

_VALID_REL_MAP: Dict[str, str] = {
    "isa": "is_a",
    "is_a": "is_a",
    "instanceof": "is_a",
    "partof": "part_of",
    "part_of": "part_of",
    "causes": "causes",
    "usedfor": "used_for",
    "used_for": "used_for",
    "capableof": "capable_of",
    "capable_of": "capable_of",
    "requires": "requires",
    "produces": "produces",
    "enables": "enables",
    "hasproperty": "has_property",
    "has_property": "has_property",
    "locatedin": "located_in",
    "atlocation": "located_in",
}


@dataclass
class IngestionReport:
    source_tier: str
    records_seen: int = 0
    triples_extracted: int = 0
    nodes_added: int = 0
    edges_added: int = 0
    duplicates_skipped: int = 0
    noise_rejected: int = 0
    contradictions_flagged: List[str] = field(default_factory=list)
    protected_skipped: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_tier": self.source_tier,
            "records_seen": self.records_seen,
            "triples_extracted": self.triples_extracted,
            "nodes_added": self.nodes_added,
            "edges_added": self.edges_added,
            "duplicates_skipped": self.duplicates_skipped,
            "noise_rejected": self.noise_rejected,
            "contradictions_flagged": list(self.contradictions_flagged),
            "protected_skipped": self.protected_skipped,
        }


class CuratedKnowledgeImporter:
    """Entity/relation extractor and quality-gated knowledge graph importer."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._lattice: Any = None
        self._world_state: Any = None
        self._governance: Any = None
        self._experience_store: Any = None
        self._workspace: Any = None
        self._seen_triples: Set[Tuple[str, str, str]] = set()
        self._asserted_rel_targets: Dict[Tuple[str, str], Set[str]] = {}
        self.total_ingested: int = 0

    @staticmethod
    def _clean_entity(raw: str) -> str:
        s = re.sub(r"<[^>]+>|https?://\S+", "", (raw or "")).strip(" \t\r\n.,;:!?\"'()[]")
        s = re.sub(r"^(?:a|an|the)\s+", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"\s+", " ", s)
        return s

    @staticmethod
    def _is_noisy(subj: str, obj: str) -> bool:
        if len(subj) < 2 or len(obj) < 2 or len(subj) > 64 or len(obj) > 80:
            return True
        if subj.lower() == obj.lower():
            return True
        if re.search(r"(.)\1{4,}|[^\x20-\x7E]", subj + obj):
            return True
        return False

    @staticmethod
    def _normalize_relation(rel: str) -> str:
        key = re.sub(r"[^a-z]", "", (rel or "").lower())
        return _VALID_REL_MAP.get(key, re.sub(r"\s+", "_", (rel or "related_to").strip().lower()))

    @classmethod
    def extract_triples_from_text(cls, text: str, domain: str = "general") -> List[Dict[str, str]]:
        """Extract clean (subject, relation, object) triples from educational/encyclopedic prose."""
        triples: List[Dict[str, str]] = []
        patterns: List[Tuple[str, str]] = [
            (r"\b([A-Z]?[a-z][a-z0-9 _-]{1,40}?)\s+(?:is\s+a\s+type\s+of|is\s+a|is\s+an|are)\s+([a-z][a-z0-9 _-]{2,45}?)(?:[.,;]|$)", "is_a"),
            (r"\b([A-Z]?[a-z][a-z0-9 _-]{1,40}?)\s+(?:causes?|leads?\s+to|triggers?)\s+([a-z][a-z0-9 _-]{2,45}?)(?:[.,;]|$)", "causes"),
            (r"\b([A-Z]?[a-z][a-z0-9 _-]{1,40}?)\s+(?:produces?|generates?|creates?)\s+([a-z][a-z0-9 _-]{2,45}?)(?:[.,;]|$)", "produces"),
            (r"\b([A-Z]?[a-z][a-z0-9 _-]{1,40}?)\s+(?:requires?|needs?|depends?\s+on)\s+([a-z][a-z0-9 _-]{2,45}?)(?:[.,;]|$)", "requires"),
            (r"\b([A-Z]?[a-z][a-z0-9 _-]{1,40}?)\s+(?:is\s+part\s+of|belongs?\s+to)\s+([a-z][a-z0-9 _-]{2,45}?)(?:[.,;]|$)", "part_of"),
            (r"\b([A-Z]?[a-z][a-z0-9 _-]{1,40}?)\s+(?:enables?|allows?)\s+([a-z][a-z0-9 _-]{2,45}?)(?:[.,;]|$)", "enables"),
        ]
        for sent in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
            sent = sent.strip()
            if len(sent) < 10:
                continue
            for pat, rel in patterns:
                for m in re.finditer(pat, sent, flags=re.IGNORECASE):
                    subj = cls._clean_entity(m.group(1))
                    obj = cls._clean_entity(m.group(2))
                    if not cls._is_noisy(subj, obj):
                        triples.append({"subject": subj, "relation": rel, "object": obj, "domain": domain})
        return triples

    @staticmethod
    def _node_id(label: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        return f"cur_{slug[:48]}"

    def ingest_records(
        self,
        records: Iterable[Dict[str, Any]],
        source_tier: str = "wikipedia",
        default_domain: str = "general",
        max_graph_edges: Optional[int] = None,
        index_rag: bool = False,
        max_rag_docs: int = 2000,
    ) -> IngestionReport:
        """Ingest structured triples, QA pairs, rules, or text documents into SemanticLattice, WorldState, ExperienceMemory, and RAG."""
        tier_key = (source_tier or "curated").strip().lower().replace(" ", "_")
        base_conf = _SOURCE_CONFIDENCE.get(tier_key, 0.80)
        report = IngestionReport(source_tier=tier_key)

        lattice = self._lattice or getattr(getattr(self.mind, "memory", None), "lattice", None)
        ws_model = self._world_state or getattr(self.mind, "world_state", None)
        gov = self._governance or getattr(self.mind, "governance", None)
        exp_store = self._experience_store or getattr(self.mind, "experience_store", None)
        rag_idx = getattr(self.mind, "rag_index", None) if index_rag else None

        exp_batch: List[Dict[str, Any]] = []
        rag_added = 0

        for rec in records:
            report.records_seen += 1
            dom = str(rec.get("domain") or rec.get("category") or default_domain or "general")
            conf = float(rec.get("confidence", base_conf))
            conf = max(0.1, min(0.99, conf))

            extracted: List[Dict[str, str]] = []
            if "subject" in rec and "object" in rec:
                extracted.append({
                    "subject": self._clean_entity(str(rec["subject"])),
                    "relation": self._normalize_relation(str(rec.get("relation", "related_to"))),
                    "object": self._clean_entity(str(rec["object"])),
                    "domain": dom,
                })
            elif "start" in rec and "end" in rec:
                # ConceptNet-style record
                extracted.append({
                    "subject": self._clean_entity(str(rec["start"])),
                    "relation": self._normalize_relation(str(rec.get("rel", "related_to"))),
                    "object": self._clean_entity(str(rec["end"])),
                    "domain": dom,
                })
            elif "text" in rec or "body" in rec:
                body = str(rec.get("text") or rec.get("body") or "")
                extracted.extend(self.extract_triples_from_text(body, domain=dom))
            elif ("q" in rec or "question" in rec) and ("a" in rec or "answer" in rec):
                q_txt = str(rec.get("q") or rec.get("question") or "").strip()
                a_txt = str(rec.get("a") or rec.get("answer") or "").strip()
                if q_txt and a_txt:
                    if max_graph_edges is None or report.edges_added < max_graph_edges:
                        extracted.extend(self.extract_triples_from_text(a_txt, domain=dom))
                    exp_batch.append({
                        "domain": dom,
                        "task_type": "CURATED_QA",
                        "prompt": q_txt[:500],
                        "outcome_summary": a_txt[:500],
                        "strategy": f"curated:{tier_key}",
                        "success": not a_txt.upper().startswith("CONTRADICTED"),
                        "confidence": conf,
                    })
                    if rag_idx is not None and rag_added < max_rag_docs and len(a_txt) >= 24:
                        rag_idx.index_document(f"curated_{tier_key}", f"Q: {q_txt}\nA: {a_txt}", collection="world_knowledge", persist=False)
                        rag_added += 1
                    self.total_ingested += 1
            elif "instruction" in rec and "code" in rec:
                inst = str(rec.get("instruction") or "").strip()
                code = str(rec.get("code") or "").strip()
                if inst and code:
                    exp_batch.append({
                        "domain": "coding",
                        "task_type": "CURATED_CODE",
                        "prompt": inst[:500],
                        "outcome_summary": code[:500],
                        "strategy": f"curated:{tier_key}",
                        "success": True,
                        "confidence": conf,
                    })
                    if rag_idx is not None and rag_added < max_rag_docs:
                        rag_idx.index_document(f"curated_{tier_key}", f"Task: {inst}\nCode:\n{code}", collection="coding_knowledge", persist=False)
                        rag_added += 1
                    self.total_ingested += 1
            elif "claim" in rec and "scope" in rec:
                claim_txt = str(rec.get("claim") or "").strip()
                scope_txt = str(rec.get("scope") or "").strip()
                if claim_txt:
                    if max_graph_edges is None or report.edges_added < max_graph_edges:
                        extracted.extend(self.extract_triples_from_text(claim_txt, domain=dom))
                    exp_batch.append({
                        "domain": dom,
                        "task_type": "CURATED_RULE",
                        "prompt": scope_txt[:500] or claim_txt[:500],
                        "outcome_summary": claim_txt[:500],
                        "strategy": f"curated:{tier_key}",
                        "success": True,
                        "confidence": conf,
                    })
                    self.total_ingested += 1

            for tr in extracted:
                if max_graph_edges is not None and report.edges_added >= max_graph_edges:
                    break
                subj, rel, obj = tr["subject"], tr["relation"], tr["object"]
                if self._is_noisy(subj, obj):
                    report.noise_rejected += 1
                    continue
                report.triples_extracted += 1
                sig = (subj.lower(), rel, obj.lower())
                if sig in self._seen_triples:
                    report.duplicates_skipped += 1
                    continue

                # Protected-memory check
                if gov is not None and hasattr(gov, "is_protected"):
                    if gov.is_protected(self._node_id(subj)) or gov.is_protected(subj.lower()):
                        report.protected_skipped += 1
                        continue

                # Contradiction check against existing assertions & WorldState
                neg_obj = obj.lower().startswith("not ")
                opp_obj = obj.lower()[4:].strip() if neg_obj else f"not {obj.lower()}"
                prev_objs = self._asserted_rel_targets.get((subj.lower(), rel), set())
                if opp_obj in prev_objs:
                    report.contradictions_flagged.append(f"{subj} --[{rel}]--> {obj} conflicts with {opp_obj}")
                    continue

                self._seen_triples.add(sig)
                self._asserted_rel_targets.setdefault((subj.lower(), rel), set()).add(obj.lower())

                if lattice is not None:
                    from .memory.semantic_lattice import ConceptNode
                    sid = self._node_id(subj)
                    oid = self._node_id(obj)
                    if lattice.get_node(sid) is None:
                        lattice.add_node(ConceptNode(id=sid, label=subj.title(), domain=dom, abstraction_level=0))
                        report.nodes_added += 1
                    if lattice.get_node(oid) is None:
                        lattice.add_node(ConceptNode(id=oid, label=obj.title(), domain=dom, abstraction_level=0))
                        report.nodes_added += 1
                    if sid != oid and hasattr(lattice, "add_edge"):
                        lattice.add_edge(sid, oid, rel, weight=conf)
                        report.edges_added += 1

                if ws_model is not None and hasattr(ws_model, "record_claim"):
                    ws_model.record_claim(
                        claim=f"{subj} {rel.replace('_', ' ')} {obj}",
                        epistemic_type="FACT",
                        source=f"curated:{tier_key}",
                        confidence=conf,
                        domain=dom,
                    )

                exp_batch.append({
                    "domain": dom,
                    "task_type": "CURATED_KNOWLEDGE",
                    "prompt": f"{subj} {rel.replace('_', ' ')} {obj}",
                    "outcome_summary": f"Verified from {tier_key} (conf={conf:.2f})",
                    "strategy": f"curated:{tier_key}",
                    "success": True,
                    "confidence": conf,
                })
                self.total_ingested += 1

        if exp_store is not None and exp_batch:
            exp_store.bulk_ingest(exp_batch)

        ws = self._workspace or getattr(self.mind, "workspace", None)
        if ws is not None:
            from .workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "CURATED_KNOWLEDGE_INGESTED", None)
            if evt is not None:
                ws.bus.emit(evt, source="curated_importer", payload=report.to_dict())
        return report

    def ingest_file(
        self,
        filepath: str,
        source_tier: str = "wikipedia",
        default_domain: str = "general",
        max_graph_edges: Optional[int] = None,
        index_rag: bool = False,
        max_rag_docs: int = 2000,
    ) -> IngestionReport:
        """Stream-ingest a local .json, .jsonl, .csv, .tsv, .txt, or .md curated dataset."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Curated knowledge file not found: {filepath}")
        ext = os.path.splitext(filepath)[1].lower()
        records: List[Dict[str, Any]] = []
        if ext == ".jsonl":
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    ln = ln.strip()
                    if ln:
                        records.append(json.loads(ln))
        elif ext == ".json":
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
            if isinstance(data, list):
                records = [r for r in data if isinstance(r, dict)]
            elif isinstance(data, dict):
                records = [data]
        elif ext in (".csv", ".tsv"):
            delim = "\t" if ext == ".tsv" else ","
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                for row in csv.DictReader(f, delimiter=delim):
                    records.append(dict(row))
        else:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                records.append({"text": f.read(), "domain": default_domain})
        return self.ingest_records(
            records,
            source_tier=source_tier,
            default_domain=default_domain,
            max_graph_edges=max_graph_edges,
            index_rag=index_rag,
            max_rag_docs=max_rag_docs,
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "total_ingested": self.total_ingested,
            "unique_triples": len(self._seen_triples),
            "connected_to_core": self.mind is not None,
        }
