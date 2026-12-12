"""
Persistent Context Window & Continuity Manager.

Maintains a sliding short-term dialogue window alongside a rolling compressed
long-term context summary (topics discussed, user statements, open threads),
persisted to disk so conversation continuity survives across sessions —
100% offline.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_FOLLOWUP_PRONOUNS = {"it", "its", "this", "that", "they", "them", "their", "these", "those", "there", "one"}
_QUERY_STOP = {
    "what", "is", "are", "the", "a", "an", "do", "does", "you", "think",
    "why", "how", "about", "tell", "me", "my", "in", "of", "to", "and",
    "did", "we", "i", "it", "that", "this", "for", "with", "on", "can",
    "could", "would", "should", "add", "make", "give", "show", "explain",
}


class ContextWindowManager:
    """Manages short-term turns, rolling summary, and unified accumulating situation state."""

    def __init__(self, window_size: int = 50, context_path: Optional[str] = None):
        self.window_size = window_size
        self.context_path = context_path
        self.recent_turns: List[Dict[str, str]] = []
        self.archived_turns: List[Dict[str, str]] = []
        self.rolling_summary: List[str] = []
        self.active_topic_ids: List[str] = []
        self.salient_concepts: Dict[str, Dict[str, Any]] = {}
        self.active_goal: Optional[str] = None
        self.constraints: List[str] = []
        self.session_facts: List[str] = []
        self.ephemeral_state: Dict[str, Any] = {}
        self.total_turns_seen: int = 0
        self.max_archived_turns = 500

        if self.context_path and os.path.exists(self.context_path):
            self.load()

    def update_situation(
        self,
        grounded_concepts: Optional[List[Tuple[str, str, str, float]]] = None,
        goal: Optional[str] = None,
        constraints: Optional[List[str]] = None,
        facts: Optional[List[str]] = None,
        decay: float = 0.78,
    ) -> List[str]:
        """Decay prior concept salience and accumulate newly grounded concepts, goals, constraints, and facts."""
        for key in list(self.ephemeral_state.keys()):
            entry = self.ephemeral_state[key]
            if isinstance(entry, dict) and "ttl" in entry:
                entry["ttl"] -= 1
                if entry["ttl"] <= 0:
                    del self.ephemeral_state[key]

        for cid, entry in list(self.salient_concepts.items()):
            entry["salience"] = round(float(entry.get("salience", 0.5)) * decay, 4)
            if entry["salience"] < 0.08:
                del self.salient_concepts[cid]

        for cid, label, domain, score in grounded_concepts or []:
            prev = self.salient_concepts.get(cid)
            boosted = min(5.0, (prev["salience"] * 0.65 if prev else 0.0) + max(0.5, float(score)))
            self.salient_concepts[cid] = {
                "label": label,
                "domain": domain,
                "salience": round(boosted, 4),
                "last_turn": self.total_turns_seen + 1,
            }

        ranked = sorted(
            self.salient_concepts.items(),
            key=lambda kv: (kv[1]["salience"], kv[1]["last_turn"]),
            reverse=True,
        )[:12]
        self.salient_concepts = dict(ranked)
        self.active_topic_ids = [cid for cid, _ in ranked[:5]]

        if goal:
            self.active_goal = goal.strip()[:160]

        for c in constraints or []:
            clean = re.sub(r"\s+", " ", c.strip())
            if clean and clean.lower() not in {x.lower() for x in self.constraints}:
                self.constraints.append(clean[:100])
        self.constraints = self.constraints[-8:]

        for fact in facts or []:
            clean = re.sub(r"\s+", " ", fact.strip())
            if clean and clean.lower() not in {x.lower() for x in self.session_facts}:
                self.session_facts.append(clean[:180])
        self.session_facts = self.session_facts[-12:]

        return list(self.active_topic_ids)

    def get_salient_labels(self, limit: int = 3) -> List[str]:
        ranked = sorted(
            self.salient_concepts.values(),
            key=lambda e: (e.get("salience", 0.0), e.get("last_turn", 0)),
            reverse=True,
        )
        return [e["label"] for e in ranked[:limit] if e.get("label")]

    def enrich_query(self, query: str) -> str:
        """Enrich underspecified or anaphoric follow-ups with accumulated salient context."""
        clean = (query or "").strip()
        if not clean:
            return clean
        words = re.findall(r"[a-z0-9']+", clean.lower())
        content_words = [w for w in words if w not in _QUERY_STOP and len(w) > 2]
        has_pronoun = any(w in _FOLLOWUP_PRONOUNS for w in words)
        is_short_followup = len(content_words) <= 2 or clean.lower().startswith(
            ("and ", "also ", "what about ", "how about ", "why?", "why ", "add ", "expand ", "now ")
        )
        if not has_pronoun and not is_short_followup:
            return clean

        additions: List[str] = []
        for lbl in self.get_salient_labels(limit=2):
            if lbl.lower() not in clean.lower():
                additions.append(lbl)
        if self.active_goal and len(content_words) <= 2 and self.active_goal.lower() not in clean.lower():
            additions.append(self.active_goal)
        for c in self.constraints[-2:]:
            if c.lower() not in clean.lower():
                additions.append(c)

        if not additions:
            return clean
        return f"{clean} ({'; '.join(additions)})"

    def record_turn(self, user_text: str, assistant_reply: str, topic_ids: Optional[List[str]] = None) -> None:
        self.total_turns_seen += 1
        self.recent_turns.append({
            "user": user_text,
            "assistant": assistant_reply,
            "ts": str(int(time.time())),
        })
        if topic_ids and not self.salient_concepts:
            self.active_topic_ids = list(dict.fromkeys(topic_ids))[:5]

        # Compress oldest turns into rolling summary when exceeding window_size
        if len(self.recent_turns) > self.window_size:
            evicted = self.recent_turns.pop(0)
            self.archived_turns.append(evicted)
            self.archived_turns = self.archived_turns[-self.max_archived_turns:]
            snippet = evicted["user"].strip().replace("\n", " ")[:75]
            self.rolling_summary.append(snippet)
            if len(self.rolling_summary) > 200:
                self.rolling_summary = self.rolling_summary[-200:]

        if self.context_path:
            self.save()

    def get_continuity_brief(self, topic_labels: List[str]) -> str:
        if self.total_turns_seen == 0 and not self.rolling_summary and not self.salient_concepts:
            return "We're starting fresh — no prior conversation history yet. What would you like to explore?"

        lines = [
            f"I've tracked **{self.total_turns_seen} turn(s)** in our continuity window "
            f"(**{len(self.recent_turns)}** in active short-term memory, **{len(self.rolling_summary)}** compressed into long-term context)."
        ]
        salient = topic_labels or self.get_salient_labels(limit=4)
        if salient:
            lines.append(f"  • **Current Focus:** {', '.join(f'**{t}**' for t in salient)}")
        if self.active_goal:
            lines.append(f"  • **Active Goal:** {self.active_goal}")
        if self.constraints:
            lines.append(f"  • **Accumulated Constraints:** {', '.join(self.constraints)}")
        if self.session_facts:
            lines.append(f"  • **Session Facts:** {'; '.join(self.session_facts[-3:])}")
        if self.rolling_summary:
            lines.append(f"  • **Earlier Thread Summary:** {'; '.join(self.rolling_summary[-4:])}")
        if self.recent_turns:
            last = self.recent_turns[-1]
            lines.append(f"  • **Where We Left Off:** You said *\"{last['user'][:90]}\"*")
        return "\n".join(lines)

    def recall_related_past_turns(self, query: str, min_overlap: float = 0.45) -> List[Dict[str, str]]:
        """Find relevant Q&A from both the active window and archived local history."""
        stop = {
            "what", "is", "are", "the", "a", "an", "do", "does", "you", "think",
            "why", "how", "about", "tell", "me", "my", "in", "of", "to", "and",
            "did", "we", "i", "it", "that", "this",
        }
        q_toks = {w for w in re.findall(r"[a-z0-9']+", query.lower()) if w not in stop and len(w) > 2}
        if not q_toks:
            return []
        ranked_matches = []
        history = list(reversed(self.recent_turns)) + list(reversed(self.archived_turns))
        for turn in history:
            user_toks = {
                w for w in re.findall(r"[a-z0-9']+", turn.get("user", "").lower())
                if w not in stop and len(w) > 2
            }
            assistant_toks = {
                w for w in re.findall(r"[a-z0-9']+", turn.get("assistant", "").lower())
                if w not in stop and len(w) > 2
            }
            if not user_toks and not assistant_toks:
                continue
            user_overlap = len(q_toks & user_toks) / len(q_toks)
            assistant_overlap = len(q_toks & assistant_toks) / len(q_toks)
            if max(user_overlap, assistant_overlap) >= min_overlap:
                ranked_matches.append((user_overlap, assistant_overlap, turn))
        ranked_matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ranked_matches[:2]]

    def save(self) -> None:
        if not self.context_path:
            return
        try:
            with open(self.context_path, "w", encoding="utf-8") as f:
                json.dump({
                    "recent_turns": self.recent_turns,
                    "archived_turns": self.archived_turns,
                    "rolling_summary": self.rolling_summary,
                    "active_topic_ids": self.active_topic_ids,
                    "salient_concepts": self.salient_concepts,
                    "active_goal": self.active_goal,
                    "constraints": self.constraints,
                    "session_facts": self.session_facts,
                    "total_turns_seen": self.total_turns_seen,
                }, f, ensure_ascii=False)
        except (OSError, TypeError, ValueError):
            logger.exception("Could not save conversation context to %s", self.context_path)

    def load(self) -> bool:
        if not self.context_path or not os.path.exists(self.context_path):
            return False
        try:
            with open(self.context_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.recent_turns = data.get("recent_turns", [])[-self.window_size:]
            self.archived_turns = data.get("archived_turns", [])[-self.max_archived_turns:]
            self.rolling_summary = data.get("rolling_summary", [])[-30:]
            self.active_topic_ids = data.get("active_topic_ids", [])[:5]
            self.salient_concepts = data.get("salient_concepts", {}) or {}
            raw_goal = data.get("active_goal")
            if isinstance(raw_goal, str) and any(
                raw_goal.lower().startswith(p) for p in ("know ", "konow ", "understand ", "what is ")
            ):
                raw_goal = None
            self.active_goal = raw_goal
            junk_constraints = {
                "on next", "on it", "in my", "for that", "for it",
                "for many", "with goals", "on outcomes", "in a cricket",
            }
            self.constraints = [
                c for c in list(data.get("constraints", []))
                if str(c).strip().lower() not in junk_constraints
            ][-8:]
            self.session_facts = [
                f for f in list(data.get("session_facts", []))
                if not any(
                    bad in str(f).lower()
                    for bad in ("stressed", "overwhelmed", "anxious", "i need to know", "i need to konow", "what is ")
                )
            ][-12:]
            self.total_turns_seen = int(data.get("total_turns_seen", len(self.recent_turns)))
            return True
        except (OSError, TypeError, ValueError):
            logger.exception("Could not load conversation context from %s", self.context_path)
            return False
