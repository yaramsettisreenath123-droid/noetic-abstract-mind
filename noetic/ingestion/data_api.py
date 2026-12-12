"""Offline-only compatibility facade for legacy data-collection commands."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class APICollectionReport:
    source: str
    records_collected: int = 0
    concepts_adopted: int = 0
    rag_docs_added: int = 0
    decision_summary: str = "No remote data was collected."
    core_evolution_summary: str = "No changes were made."

    def format_english(self) -> str:
        return (
            "Noetic is offline-only; external APIs and internet collection are disabled. "
            "Download data separately and ingest a local file or folder."
        )


class DataCollectionAPI:
    """Preserve the old interface without opening network connections."""

    def collect_and_adopt(
        self,
        mind: "NoeticMind",
        query_or_dataset: str = "artificial intelligence",
        mode: str = "auto",
        limit: int = 20,
    ) -> APICollectionReport:
        return APICollectionReport(source=query_or_dataset)
