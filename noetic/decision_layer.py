"""Unified Decision Layer for NoeticMind (Next Action, Clarification, Strategy Selection)."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional


class DecisionLayer:
    """Decides what to do next, asks clarifying questions when info is missing, and routes between reasoning, retrieval, memory, and tools."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.decisions_made: int = 0

    def decide_next_action(self, user_text: str, *, security_decision: Any = None) -> Dict[str, Any]:
        self.decisions_made += 1
        raw = str(user_text or "").strip()
        low = raw.lower()

        if re.match(r"^(?:read\s+file|open\s+file|search\s+web|web\s+search|query\s+database|call\s+api)\b", low) or re.match(
            r"^(?:calculate|compute|eval)\s+", low
        ):
            route = "tools"
            reason = "explicit tool invocation"
        elif self.is_missing_information(raw):
            route = "clarify"
            reason = "required entity or target is missing or ambiguous"
        elif re.match(r"^(?:my\s+name\s+is|i\s+am|remember\s+that|correction:|what\s+is\s+my\s+name|where\s+does\s+\w+\s+live)\b", low):
            route = "memory"
            reason = "user profile or structured memory operation"
        elif re.search(r"\b(?:why|than|fastest|slowest|oldest|youngest|tallest|shortest|if\s+there|suppose|plan|decide)\b", low):
            route = "reasoning"
            reason = "multi-step logic, causal, or planning query"
        else:
            route = "retrieval"
            reason = "general knowledge or document lookup"

        return {"route": route, "reason": reason, "decisions_made": self.decisions_made}

    def is_missing_information(self, user_text: str) -> bool:
        low = str(user_text or "").strip().lower()
        if re.match(r"^(?:read\s+file|search\s+web|query\s+database|call\s+api)\s*[?!.]*$", low):
            return True
        if re.match(r"^(?:tell\s+me\s+about|explain|what\s+about|check)\s*(?:it|that|this)?\s*[?!.]*$", low):
            lang = getattr(self.mind, "language", None)
            has_topic = bool(getattr(lang, "active_topics", None)) if lang else False
            return not has_topic
        return False

    def ask_clarifying_question(self, user_text: str) -> Optional[str]:
        from .cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "DecisionLayer", "ask_clarifying_question"):
            return None
        low = str(user_text or "").strip().lower()
        if low.startswith("read file"):
            return "Which file path would you like me to read?"
        if low.startswith("search web"):
            return "What topic would you like me to search for?"
        if low.startswith("query database"):
            return "What keyword or table would you like me to query in the local database?"
        if low.startswith("call api"):
            return "Which API endpoint URL would you like me to call?"
        return "Could you clarify which specific subject or item you are referring to?"

    def stats(self) -> Dict[str, Any]:
        return {"decisions_made": self.decisions_made}
