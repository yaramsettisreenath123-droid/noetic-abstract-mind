"""
Data Permissions & Universal Data Ingestion Hub.

Provides configurable (and full-access) data permissions along with
multi-source ingestion from:
- Local files, including previously downloaded datasets
- Kaggle structured CSV / JSON / JSONL files
- Local files and directories (.txt, .md, .csv, .json, .jsonl, .py via AST)
- offline local text, data, and source code files
"""

import csv
import html
import json
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from ..understanding.semantic_parser import DeepSemanticParser

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class DataPermissions:
    """Controls what data sources and persistence actions NoeticMind is authorized to use."""
    allow_local_files: bool = True
    allow_network: bool = False      # Permanently disabled: Noetic runs offline
    allow_huggingface: bool = False  # Remote datasets are disabled; ingest downloaded local files
    allow_kaggle: bool = True
    allow_wikipedia: bool = False
    allow_code_ast: bool = True
    allow_learning: bool = True
    allow_hypothesis_generation: bool = True
    allow_opinion_formation: bool = True
    allow_auto_persist: bool = True
    allow_self_understanding: bool = True

    def offline_only(self) -> "DataPermissions":
        """Enforce 100% offline local operation with full local file, AST, and memory permissions."""
        self.allow_local_files = True
        self.allow_network = False
        self.allow_huggingface = False
        self.allow_kaggle = True
        self.allow_wikipedia = False
        self.allow_code_ast = True
        self.allow_learning = True
        self.allow_hypothesis_generation = True
        self.allow_opinion_formation = True
        self.allow_auto_persist = True
        self.allow_self_understanding = True
        return self

    def grant_all(self, include_network: bool = False) -> "DataPermissions":
        self.allow_local_files = True
        self.allow_network = bool(include_network)
        self.allow_huggingface = bool(include_network)
        self.allow_kaggle = True
        self.allow_wikipedia = bool(include_network)
        self.allow_code_ast = True
        self.allow_learning = True
        self.allow_hypothesis_generation = True
        self.allow_opinion_formation = True
        self.allow_auto_persist = True
        self.allow_self_understanding = True
        return self

    def to_dict(self) -> Dict[str, bool]:
        return {
            "allow_local_files": self.allow_local_files,
            "allow_network": self.allow_network,
            "allow_huggingface": self.allow_huggingface,
            "allow_kaggle": self.allow_kaggle,
            "allow_wikipedia": self.allow_wikipedia,
            "allow_code_ast": self.allow_code_ast,
            "allow_learning": self.allow_learning,
            "allow_hypothesis_generation": self.allow_hypothesis_generation,
            "allow_opinion_formation": self.allow_opinion_formation,
            "allow_auto_persist": self.allow_auto_persist,
            "allow_self_understanding": self.allow_self_understanding,
        }


@dataclass
class DatasetIngestionSummary:
    dataset_name: str
    source: str                     # 'huggingface', 'kaggle', 'local_file', 'wikipedia', 'url'
    rows_processed: int
    concepts_added: int
    synapses_added: int
    sample_facts: List[str]
    status: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "source": self.source,
            "rows_processed": self.rows_processed,
            "concepts_added": self.concepts_added,
            "synapses_added": self.synapses_added,
            "sample_facts": self.sample_facts[:6],
            "status": self.status,
        }


class HuggingFaceKaggleHub:
    """
    Universal data ingestion hub with full-permission support for Hugging Face,
    Kaggle, Wikipedia, local files/directories, and web URLs.
    """

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        self.semantic_parser = DeepSemanticParser(mind)

    def _learning_denied(self, name: str, source: str) -> DatasetIngestionSummary:
        return DatasetIngestionSummary(
            name, source, 0, 0, 0, [],
            "denied: learning is disabled by the current permissions",
        )

    def _commit_source_propositions(self, propositions, domain: str, source: str, reliability: float = 0.80) -> int:
        return self.semantic_parser.ground_and_commit(
            propositions,
            default_domain=domain,
            source=source,
            source_confidence=reliability,
        )

    def fetch_hf_rows(self, *args, **kwargs) -> List[Dict[str, Any]]:
        """Remote dataset access is disabled; ingest a locally downloaded file instead."""
        return []

    def _extract_text_from_row(self, row: Dict[str, Any]) -> str:
        """Flexibly extract prose from any HF/JSON row schema."""
        preferred_keys = (
            "support", "explanation", "context", "passage", "fact1", "fact",
            "text", "abstract", "summary", "question", "correct_answer", "answer", "content"
        )
        parts = []
        for k in preferred_keys:
            val = row.get(k)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        if not parts:
            for v in row.values():
                if isinstance(v, str) and len(v.strip()) > 15:
                    parts.append(v.strip())
        return ". ".join(parts)

    def ingest_huggingface_dataset(
        self,
        dataset_id: str = "sciq",
        limit: int = 30,
        domain: str = "huggingface_science",
    ) -> DatasetIngestionSummary:
        """Reject remote dataset access; users may ingest a local dataset file."""
        return DatasetIngestionSummary(
            dataset_id, "huggingface", 0, 0, 0, [],
            "offline-only: remote datasets are disabled; download the file separately and use local-file ingestion",
        )

    def ingest_kaggle_file(
        self,
        filepath: str,
        subject_col: str = "subject",
        relation_col: str = "relation",
        object_col: str = "object",
        domain: str = "kaggle_data",
        limit: int = 100,
    ) -> DatasetIngestionSummary:
        """Ingests a Kaggle CSV, JSON, or JSONL dataset into the cognitive architecture."""
        if not self.mind.permissions.allow_learning:
            return self._learning_denied(filepath, "kaggle")
        if not self.mind.permissions.allow_local_files or not self.mind.permissions.allow_kaggle:
            return DatasetIngestionSummary(filepath, "kaggle", 0, 0, 0, [], "denied: local/kaggle permission disabled")

        facts_extracted: List[str] = []
        concepts_before = len(self.mind.memory.lattice.nodes)
        synapses_before = len(self.mind.memory.lattice.all_edges())

        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                if filepath.endswith(".csv"):
                    reader = csv.DictReader(f)
                    for i, row in enumerate(reader):
                        if i >= limit:
                            break
                        subj = (row.get(subject_col) or "").strip()
                        rel = (row.get(relation_col) or "associated_with").strip()
                        obj = (row.get(object_col) or "").strip()
                        if subj and obj:
                            s_node = self.mind.perceive_concept(
                                f"kag_{abs(hash(subj)) % 100000}", subj.title(), domain=domain, focus=False
                            )
                            o_node = self.mind.perceive_concept(
                                f"kag_{abs(hash(obj)) % 100000}", obj.title(), domain=domain, focus=False
                            )
                            self.mind.link(s_node.id, o_node.id, rel, weight=0.82)
                            self.mind.world_state.record_claim(
                                f"{subj.title()} {rel.replace('_', ' ')} {obj.title()}",
                                "FACT",
                                f"Kaggle file: {filepath}",
                                confidence=0.72,
                                domain=domain,
                                belief_key=f"{subj.lower()}|{rel}|{obj.lower()}",
                            )
                            facts_extracted.append(f"{subj} {rel} {obj}")
                        else:
                            prose = self._extract_text_from_row(row)
                            if prose:
                                props = self.semantic_parser.parse_propositions(prose)
                                self._commit_source_propositions(props, domain, f"Kaggle file: {filepath}", reliability=0.72)
                                facts_extracted.extend(f"{p.subject} {p.relation_type} {p.object}" for p in props)
                elif filepath.endswith(".jsonl"):
                    for i, line in enumerate(f):
                        if i >= limit or not line.strip():
                            break
                        row = json.loads(line)
                        prose = self._extract_text_from_row(row)
                        if prose:
                            props = self.semantic_parser.parse_propositions(prose)
                            self._commit_source_propositions(props, domain, f"Kaggle file: {filepath}", reliability=0.72)
                            facts_extracted.extend(f"{p.subject} {p.relation_type} {p.object}" for p in props)
                elif filepath.endswith(".json"):
                    data = json.load(f)
                    rows = data if isinstance(data, list) else data.get("rows", [])
                    for row in rows[:limit]:
                        subj = (row.get(subject_col) or "").strip() if isinstance(row, dict) else ""
                        rel = (row.get(relation_col) or "associated_with").strip() if isinstance(row, dict) else "associated_with"
                        obj = (row.get(object_col) or "").strip() if isinstance(row, dict) else ""
                        if subj and obj:
                            s_node = self.mind.perceive_concept(
                                f"kag_{abs(hash(subj)) % 100000}", subj.title(), domain=domain, focus=False
                            )
                            o_node = self.mind.perceive_concept(
                                f"kag_{abs(hash(obj)) % 100000}", obj.title(), domain=domain, focus=False
                            )
                            self.mind.link(s_node.id, o_node.id, rel, weight=0.82)
                            facts_extracted.append(f"{subj} {rel} {obj}")
                        elif isinstance(row, dict):
                            prose = self._extract_text_from_row(row)
                            if prose:
                                props = self.semantic_parser.parse_propositions(prose)
                                self._commit_source_propositions(props, domain, f"Kaggle file: {filepath}", reliability=0.72)
                                facts_extracted.extend(f"{p.subject} {p.relation_type} {p.object}" for p in props)
        except Exception as e:
            return DatasetIngestionSummary(filepath, "kaggle", 0, 0, 0, [], f"error: {e}")

        concepts_after = len(self.mind.memory.lattice.nodes)
        synapses_after = len(self.mind.memory.lattice.all_edges())
        if facts_extracted and hasattr(self.mind, "rag_index"):
            self.mind.rag_index.index_document(os.path.basename(filepath), "\n".join(facts_extracted))

        return DatasetIngestionSummary(
            dataset_name=filepath,
            source="kaggle",
            rows_processed=len(facts_extracted),
            concepts_added=concepts_after - concepts_before,
            synapses_added=synapses_after - synapses_before,
            sample_facts=facts_extracted,
            status="success",
        )

    def ingest_local_path(self, path: str, domain: str = "local_knowledge", limit_files: int = 25) -> DatasetIngestionSummary:
        """
        Ingests any local file (.txt, .md, .csv, .json, .jsonl, .py) or directory
        into the semantic lattice using semantic parsing, ingestion, or AST.
        """
        if not self.mind.permissions.allow_learning:
            return self._learning_denied(path, "local_file")
        if not self.mind.permissions.allow_local_files:
            return DatasetIngestionSummary(path, "local_file", 0, 0, 0, [], "denied: allow_local_files=False")
        if not os.path.exists(path):
            return DatasetIngestionSummary(path, "local_file", 0, 0, 0, [], f"error: path not found: {path}")

        concepts_before = len(self.mind.memory.lattice.nodes)
        synapses_before = len(self.mind.memory.lattice.all_edges())
        sample_facts: List[str] = []
        files_processed = 0

        targets: List[str] = []
        if os.path.isdir(path):
            for root, _, filenames in os.walk(path):
                for fn in filenames:
                    if fn.endswith((".txt", ".md", ".csv", ".json", ".jsonl", ".py")):
                        targets.append(os.path.join(root, fn))
                        if len(targets) >= limit_files:
                            break
                if len(targets) >= limit_files:
                    break
        else:
            supported = (".txt", ".md", ".csv", ".json", ".jsonl", ".py")
            if not path.lower().endswith(supported):
                return DatasetIngestionSummary(
                    path, "local_file", 0, 0, 0, [],
                    f"error: unsupported file type: {os.path.splitext(path)[1] or '(no extension)'}",
                )
            targets = [path]

        file_errors: List[str] = []
        for fp in targets:
            ext = os.path.splitext(fp)[1].lower()
            try:
                if ext in (".csv", ".json", ".jsonl"):
                    res = self.ingest_kaggle_file(fp, domain=domain)
                    if not res.status.startswith("success") or res.rows_processed == 0:
                        file_errors.append(f"{os.path.basename(fp)}: {res.status if not res.status.startswith('success') else 'no usable rows found'}")
                        continue
                    sample_facts.extend(res.sample_facts[:4])
                    files_processed += 1
                elif ext == ".py" and self.mind.permissions.allow_code_ast:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        code = f.read()
                    mod_name = os.path.splitext(os.path.basename(fp))[0]
                    report = self.mind.parse_ast(code, module_name=mod_name)
                    sample_facts.append(f"AST {mod_name}: {len(report.classes_extracted)} classes, {len(report.functions_extracted)} funcs")
                    files_processed += 1
                elif ext in (".txt", ".md"):
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    props = self.semantic_parser.parse_propositions(text)
                    if props:
                        self._commit_source_propositions(props, domain, f"Local file: {fp}", reliability=0.72)
                        sample_facts.extend(f"{p.subject} {p.relation_type} {p.object}" for p in props[:4])
                    self.mind.ingest_document(
                        os.path.basename(fp), text[:4000], domain=domain,
                        source=f"Local file: {fp}", source_confidence=0.72,
                    )
                    files_processed += 1
            except Exception as exc:
                file_errors.append(f"{os.path.basename(fp)}: {exc}")
                continue

        concepts_after = len(self.mind.memory.lattice.nodes)
        synapses_after = len(self.mind.memory.lattice.all_edges())
        return DatasetIngestionSummary(
            dataset_name=path,
            source="local_file",
            rows_processed=files_processed,
            concepts_added=concepts_after - concepts_before,
            synapses_added=synapses_after - synapses_before,
            sample_facts=sample_facts,
            status=(
                "success" if files_processed and not file_errors
                else ("partial: " + "; ".join(file_errors[:3]) if files_processed
                      else "error: no supported files could be ingested"
                           + (": " + "; ".join(file_errors[:3]) if file_errors else ""))
            ),
        )

    def ingest_wikipedia(self, topic: str, domain: str = "wikipedia_knowledge") -> DatasetIngestionSummary:
        """Remote retrieval is disabled; import a locally saved text file instead."""
        return DatasetIngestionSummary(
            topic, "wikipedia", 0, 0, 0, [],
            "offline-only: internet retrieval is disabled; ingest a local text file instead",
        )

    def ingest_url(self, url: str, domain: str = "web_knowledge") -> DatasetIngestionSummary:
        """Remote retrieval is disabled; import a locally saved file instead."""
        return DatasetIngestionSummary(
            url, "url", 0, 0, 0, [],
            "offline-only: URL retrieval is disabled; ingest a local file instead",
        )

    def _ingest_curated_scientific_commonsense(self, domain: str = "scientific_commonsense") -> List[str]:
        """Curated facts from ConceptNet and AI2-ARC scientific reasoning benchmarks."""
        assertions = [
            ("Mitochondria", "is_a", "Cellular Power Generator"),
            ("Cellular Respiration", "produces", "Adenosine Triphosphate Energy"),
            ("Gravitational Collapse", "triggers", "Stellar Supernova"),
            ("Supernova Nucleosynthesis", "produces", "Heavy Chemical Elements"),
            ("Enzymatic Catalysis", "reduces", "Activation Energy Barrier"),
            ("Extreme Temperature", "inhibits", "Enzymatic Catalysis"),
            ("Quantum Tunneling", "enables", "Nuclear Fusion In Stars"),
            ("Atmospheric Ozone Layer", "inhibits", "Ultraviolet Radiation Damage"),
            ("Ocean Acidification", "inhibits", "Coral Calcification"),
            ("Antibiotic Overuse", "causes", "Bacterial Drug Resistance"),
            ("Neural Myelination", "increases", "Action Potential Conduction Velocity"),
            ("Dopamine Signaling", "reinforces", "Operant Habit Formation"),
            ("Photosynthetic Chlorophyll", "absorbs", "Solar Photon Energy"),
            ("Plate Tectonics Subduction", "triggers", "Volcanic Arc Eruptions"),
        ]
        facts = []
        for subj, rel, obj in assertions:
            s_node = self.mind.perceive_concept(
                f"cur_{abs(hash(subj)) % 100000}", subj, domain=domain, focus=False
            )
            o_node = self.mind.perceive_concept(
                f"cur_{abs(hash(obj)) % 100000}", obj, domain=domain, focus=False
            )
            self.mind.link(s_node.id, o_node.id, rel, weight=0.88, is_hierarchical=(rel == "is_a"))
            self.mind.world_state.record_claim(
                f"{subj} {rel.replace('_', ' ')} {obj}.",
                "FACT",
                "Noetic offline curated commonsense seed",
                confidence=0.88,
                domain=domain,
                belief_key=f"{subj.lower()}|{rel}|{obj.lower()}",
            )
            facts.append(f"{subj} {rel} {obj}")
        return facts
