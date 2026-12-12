"""Mind construction, persistence startup, and seed migration orchestration."""

from dataclasses import dataclass, field
import importlib
from typing import Dict, List, Optional

from .storage.persistence import SQLiteCognitiveStore


@dataclass
class StartupReport:
    """Observable summary of the startup and migration pipeline."""
    database_loaded: bool = False
    database_created: bool = False
    seeds_added: List[str] = field(default_factory=list)
    rag_documents_loaded: int = 0
    cleanup: Dict[str, int] = field(default_factory=lambda: {
        "concepts_removed": 0,
        "edges_removed": 0,
    })

    def to_dict(self) -> Dict[str, object]:
        return {
            "database_loaded": self.database_loaded,
            "database_created": self.database_created,
            "seeds_added": list(self.seeds_added),
            "rag_documents_loaded": self.rag_documents_loaded,
            "cleanup": dict(self.cleanup),
        }


class StartupService:
    """Owns startup persistence and missing-seed migration decisions."""

    def __init__(self, mind):
        self.mind = mind

    def initialize(
        self,
        db_path: Optional[str],
        auto_seed: bool,
        auto_persist: bool,
    ) -> StartupReport:
        report = StartupReport()
        mind = self.mind

        if not db_path:
            if auto_seed:
                seed_full_knowledge(mind)
                report.seeds_added.append("complete_preloaded_core")
            return report

        mind.store = SQLiteCognitiveStore(db_path)
        report.cleanup = mind.store.purge_daily_dialog_graph_artifacts()
        mind.startup_cleanup_report = dict(report.cleanup)

        loaded = mind.store.load_mind(mind)
        mind.store.sanitize_graph_rows()
        report.database_loaded = loaded
        report.database_created = not loaded

        if hasattr(mind, "decision_engine"):
            mind.decision_engine.restore_last_decision(
                mind.store.load_latest_decision()
            )

        if not loaded and auto_seed:
            seed_full_knowledge(mind)
            report.seeds_added.append("complete_preloaded_core")
            mind.store.save_mind(mind)
        elif loaded and auto_seed:
            missing = migrate_missing_seeds(mind)
            report.seeds_added.extend(missing)
            if missing:
                mind.store.save_mind(mind)

        mind.memory.lattice.sanitize()

        if mind.store:
            for source, text, collection in mind.store.load_rag_documents():
                mind.rag_index.index_document(
                    source,
                    text,
                    collection=collection,
                    persist=False,
                )
                report.rag_documents_loaded += 1

        return report

    def seed_full(self) -> None:
        seed_full_knowledge(self.mind)


def seed_full_knowledge(mind) -> None:
    """Seed the complete built-in core once through one reproducible entry point."""
    from .data.knowledge_seed import seed_rich_knowledge
    seed_rich_knowledge(mind)

    from .data.jarvis_large_seed import seed_jarvis_large_data
    seed_jarvis_large_data(mind)

    from .data.human_understanding_large_seed import seed_human_understanding_large_data
    seed_human_understanding_large_data(mind)

    from .data.all_subjects_seed import seed_all_subjects_and_anatomy
    seed_all_subjects_and_anatomy(mind)

    from .data.datascience_of_the_mind_seed import seed_datascience_of_the_mind
    seed_datascience_of_the_mind(mind)

    from .data.swebench_seed import seed_swebench_data
    seed_swebench_data(mind)

    from .data.human_intuition_seed import seed_human_intuition_data
    seed_human_intuition_data(mind)

    from .data.app_architecture_seed import seed_app_architecture_data
    seed_app_architecture_data(mind)

    from .data.large_qa_software_seed import seed_large_qa_and_software
    seed_large_qa_and_software(mind)

    from .data.general_knowledge_seed import seed_general_knowledge
    seed_general_knowledge(mind)

    from .data.nani_curated_seed import seed_nani_curated_dataset
    seed_nani_curated_dataset(mind)


def migrate_missing_seeds(mind) -> List[str]:
    """Add only seed modules or RAG data that are absent from an existing mind."""
    missing: List[str] = []
    nodes = mind.memory.lattice.nodes

    if "anat_hippocampus" not in nodes:
        from .data.anatomy_seed import seed_brain_anatomy
        seed_brain_anatomy(mind)
        missing.append("brain_anatomy")

    from .data.anatomy_seed import index_brain_memory_document
    index_brain_memory_document(mind)

    if "math_formal_logic" not in nodes:
        from .data.math_logic_seed import seed_math_logic_knowledge
        seed_math_logic_knowledge(mind)
        missing.append("math_logic")

    if not mind.rag_index.chunks:
        from .data.curated_knowledge_seed import seed_curated_knowledge_as_text
        seed_curated_knowledge_as_text(mind)
        missing.append("curated_knowledge_rag")

    seed_specs = (
        ("jrv_sensor_fusion", ".data.jarvis_large_seed", "seed_jarvis_large_data", "jarvis_large"),
        ("hu_empathy", ".data.human_understanding_large_seed", "seed_human_understanding_large_data", "human_understanding"),
        ("anat_respiratory_lungs", ".data.all_subjects_seed", "seed_all_subjects_and_anatomy", "all_subjects"),
        ("code_unit_testing", ".data.coding_seed", "seed_coding_knowledge", "coding"),
        ("dsom_choices13k", ".data.datascience_of_the_mind_seed", "seed_datascience_of_the_mind", "datascience"),
        ("swe_bench_lite", ".data.swebench_seed", "seed_swebench_data", "swebench"),
        ("hi_empathetic_dialogues", ".data.human_intuition_seed", "seed_human_intuition_data", "human_intuition"),
        ("arch_python_alpaca_18k", ".data.app_architecture_seed", "seed_app_architecture_data", "app_architecture"),
        ("qa_15k_human_knowledge", ".data.large_qa_software_seed", "seed_large_qa_and_software", "large_qa"),
        ("gk_general_knowledge", ".data.general_knowledge_seed", "seed_general_knowledge", "general_knowledge"),
        ("nani_50k_curated_reasoning", ".data.nani_curated_seed", "seed_nani_curated_dataset", "nani_50k_curated"),
    )

    for marker, module_name, function_name, report_name in seed_specs:
        if marker not in mind.memory.lattice.nodes:
            module = importlib.import_module(module_name, package=__package__)
            getattr(module, function_name)(mind)
            missing.append(report_name)

    return missing
