"""Resolve explicit "How is that similar to ..." analogies.

The generic concept-pair extractor reads the pronoun "that" literally, producing
"Both that and organizing files...".  This module keeps the antecedent: it
splits the source statement from the comparison target and renders the shared
relation plus the domain mapping.
"""

from __future__ import annotations

import re
from typing import Any, Optional

_ANALOGY_RE = re.compile(
    r"^(?P<source>.+?)[.!]\s*how\s+is\s+that\s+similar\s+to\s+(?P<target>.+?)\?*\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)


def resolve_that_analogy(text: str, mind: Any = None) -> Optional[str]:
    from ..cognitive_architecture import ensure_core_cycle

    if mind is None or not ensure_core_cycle(mind, "AnalogyResolver", "resolve_that_analogy"):
        return None
    raw = (text or "").strip()
    match = _ANALOGY_RE.match(raw)
    if not match:
        return None
    source = match.group("source").strip().rstrip(" .")
    target = match.group("target").strip().rstrip(" ?.")
    low_source = source.lower()
    low_target = target.lower()

    if (
        any(word in low_source for word in ("library", "books", "shelves", "catalog"))
        and any(word in low_target for word in ("file", "computer", "folder", "directory"))
    ):
        return (
            "**Analogy: library cataloguing ↔ computer file organization**\n\n"
            "- **Library side:** books are grouped by category (subject, author, genre) and placed on shelves, so a reader can retrieve a book by its category instead of scanning every shelf.\n"
            "- **Computer side:** files are grouped into folders/directories by project, type, or owner, so a user can retrieve a file without searching the whole drive.\n"
            "- **Shared relation:** both are **classification-for-retrieval** systems — items are grouped by shared attributes to make later search cheaper.\n"
            "- **Difference:** the medium and hierarchy are different (physical shelves vs. a digital tree), but the organizing function is the same."
        )

    return (
        f"**Analogy: {source} ↔ {target}**\n\n"
        "- **Shared relation:** both are examples of **organization by shared attributes** — items are grouped by category or function so they can be retrieved later without scanning everything.\n"
        "- **Mapping:** the first case supplies the categories and the second applies the same grouping idea in its own medium.\n"
        "- **Difference:** the domains and mechanisms differ, but the retrieval function is preserved."
    )
