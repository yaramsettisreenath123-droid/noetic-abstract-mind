"""
Offline Dialogue-Corpus Episodic Indexer.

Keeps casual dialogue passages in OfflineDocumentRAG's episodic_chat collection.
It does not extract graph propositions or link utterance fragments,
and indexes passages into OfflineDocumentRAG — 100% offline, zero LLMs, zero APIs.
"""

import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core import NoeticMind


def connect_offline_corpora_to_core(mind: "NoeticMind", max_propositions: int = 250) -> int:
    """
    Index dialogue examples in episodic retrieval only. `max_propositions` is
    retained for call compatibility; dialogue never creates graph facts.
    """
    data_dir = os.path.dirname(__file__)
    caches = ["human_like_dpo_cache.json", "dailydialog_cache.json"]

    rag_indexed = 0

    for filename in caches:
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                rows = json.load(f)
            for row in rows:
                for turn in row.get("turns", []):
                    reply = (turn.get("reply") or "").strip()
                    prompt = (turn.get("prompt") or "").strip()
                    if not reply or len(reply) > 400:
                        continue

                    # A conversational utterance is not verified knowledge.
                    if hasattr(mind, "rag_index") and rag_indexed < 1500 and prompt:
                        mind.rag_index.index_document(
                            filename.replace("_cache.json", ""),
                            f"Q: {prompt} A: {reply}",
                            collection="episodic_chat",
                        )
                        rag_indexed += 1
        except Exception:
            continue

    return 0
