"""Unified working context shared by executive control, memory, and reasoning.

Every subsystem used to keep its own slice of the current situation.  This
module keeps one bounded, inspectable record of the active goal, trusted
beliefs, retrieved knowledge, active memories, planned actions, and recent
decisions for the current turn and the turns immediately before it.
"""

from __future__ import annotations

import copy
import ast
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _encode_dialogue_state(value: Any) -> Any:
    if isinstance(value, dict):
        encoded: Dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, tuple):
                key = "__tuple_key__" + repr(key)
            encoded[str(key)] = _encode_dialogue_state(item)
        return encoded
    if isinstance(value, set):
        return {"__set_values__": [_encode_dialogue_state(item) for item in value]}
    if isinstance(value, tuple):
        return {"__tuple_values__": [_encode_dialogue_state(item) for item in value]}
    if isinstance(value, list):
        return [_encode_dialogue_state(item) for item in value]
    return value


def _decode_dialogue_state(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"__set_values__"}:
            return {_decode_dialogue_state(item) for item in value["__set_values__"]}
        if set(value) == {"__tuple_values__"}:
            return tuple(_decode_dialogue_state(item) for item in value["__tuple_values__"])
        decoded: Dict[Any, Any] = {}
        for key, item in value.items():
            if key.startswith("__tuple_key__"):
                key = ast.literal_eval(key[len("__tuple_key__"):])
            decoded[key] = _decode_dialogue_state(item)
        return decoded
    if isinstance(value, list):
        return [_decode_dialogue_state(item) for item in value]
    return value


@dataclass
class Subgoal:
    title: str
    status: str = "pending"  # pending | in_progress | completed | blocked
    created_turn: int = 0
    completed_turn: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "status": self.status,
            "created_turn": self.created_turn,
            "completed_turn": self.completed_turn,
        }


@dataclass
class ResponseCandidate:
    """A module's proposed answer before the central critic selects the final reply."""

    text: str
    source: str
    confidence: float = 0.65
    evidence: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "confidence": round(float(self.confidence), 3),
            "evidence": [dict(item) for item in self.evidence],
        }


@dataclass
class Goal:
    title: str
    goal_id: str
    status: str = "active"  # active | completed | abandoned
    source: str = "user"
    subgoals: List[Subgoal] = field(default_factory=list)
    created_turn: int = 0
    completed_turn: Optional[int] = None

    def add_subgoal(self, title: str, turn: int) -> Optional[Subgoal]:
        clean = " ".join((title or "").split()).strip(" .!?")
        if not clean:
            return None
        for existing in self.subgoals:
            if existing.title.lower() == clean.lower():
                return existing
        sub = Subgoal(title=clean, created_turn=turn)
        self.subgoals.append(sub)
        return sub

    def complete_subgoal(self, title: str, turn: int) -> bool:
        needle = " ".join((title or "").lower().split())
        for sub in self.subgoals:
            if needle and needle in sub.title.lower() and sub.status != "completed":
                sub.status = "completed"
                sub.completed_turn = turn
                return True
        return False

    def progress(self) -> Dict[str, int]:
        done = sum(1 for s in self.subgoals if s.status == "completed")
        return {"completed": done, "total": len(self.subgoals)}

    def to_dict(self) -> Dict[str, Any]:
        progress = self.progress()
        return {
            "goal_id": self.goal_id,
            "title": self.title,
            "status": self.status,
            "source": self.source,
            "subgoals": [s.to_dict() for s in self.subgoals],
            "progress": progress,
            "created_turn": self.created_turn,
            "completed_turn": self.completed_turn,
        }


class WorkingContext:
    """One bounded workspace for the current cognitive situation."""

    def __init__(self, mind: Any = None, max_recent: int = 12) -> None:
        self.mind = mind
        self.max_recent = max_recent
        self.turn_index: int = 0
        self.current_input: str = ""
        self.current_goal: Optional[str] = None
        self.goal_stack: List[Dict[str, Any]] = []
        self.active_beliefs: List[Dict[str, Any]] = []
        self.retrieved_knowledge: List[Dict[str, Any]] = []
        self.active_memories: List[str] = []
        self.planned_actions: List[Dict[str, Any]] = []
        self.recent_decisions: List[Dict[str, Any]] = []
        self.open_questions: List[str] = []
        self.active_entities: List[str] = []
        self.facts: List[Dict[str, Any]] = []
        self.constraints: List[str] = []
        self.dialogue_state: Dict[str, Any] = {}
        self.response_candidate: Optional[ResponseCandidate] = None
        self.previous_response_candidate: Optional[ResponseCandidate] = None
        self.selected_response_source: Optional[str] = None
        self.last_reply: str = ""
        self.last_critic_verdict: str = "ACCEPT"
        self.last_confidence: float = 0.0
        self.design: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Turn lifecycle
    # ------------------------------------------------------------------
    def begin_turn(self, user_text: str) -> int:
        self.turn_index += 1
        self.current_input = user_text or ""
        if self.response_candidate is not None:
            self.previous_response_candidate = copy.deepcopy(self.response_candidate)
        self.retrieved_knowledge = []
        self.active_memories = []
        self.planned_actions = []
        self.open_questions = []
        self.response_candidate = None
        self.selected_response_source = None
        return self.turn_index

    def finish_turn(
        self,
        reply: str,
        *,
        critic_verdict: str = "ACCEPT",
        confidence: float = 0.0,
    ) -> None:
        self.last_reply = reply or ""
        self.last_critic_verdict = critic_verdict or "ACCEPT"
        self.last_confidence = round(float(confidence or 0.0), 3)
        self._trim()

    def propose_response(
        self,
        text: str,
        source: str,
        *,
        confidence: float = 0.65,
        evidence: Optional[List[Dict[str, Any]]] = None,
    ) -> ResponseCandidate:
        """Store the current subsystem's response proposal for central review."""
        self.response_candidate = ResponseCandidate(
            text=text or "",
            source=source or "unknown",
            confidence=max(0.0, min(1.0, float(confidence))),
            evidence=list(evidence or []),
        )
        return self.response_candidate

    def select_response(self, text: str, *, source: Optional[str] = None) -> None:
        """Record the final answer selected by the pipeline after critic review."""
        self.last_reply = text or ""
        self.selected_response_source = source or (
            self.response_candidate.source if self.response_candidate else None
        )
        self._trim()

    # ------------------------------------------------------------------
    # Goal + belief state
    # ------------------------------------------------------------------
    def sync_goals(self, goals: List[Dict[str, Any]], active_title: Optional[str]) -> None:
        self.goal_stack = list(goals[-12:])
        self.current_goal = active_title

    def sync_beliefs(self, beliefs: List[Dict[str, Any]]) -> None:
        self.active_beliefs = [dict(b) for b in beliefs[: self.max_recent]]

    # ------------------------------------------------------------------
    # Evidence gathered during the turn
    # ------------------------------------------------------------------
    def record_decision(
        self,
        module: str,
        choice: str,
        *,
        reason: str = "",
        confidence: Optional[float] = None,
    ) -> None:
        entry = {
            "turn": self.turn_index,
            "module": module,
            "choice": choice,
            "reason": reason,
        }
        if confidence is not None:
            entry["confidence"] = round(float(confidence), 3)
        self.recent_decisions.append(entry)
        self._trim()

    def record_retrieval(self, source: str, text: str, score: float = 0.0) -> None:
        if not text:
            return
        self.retrieved_knowledge.append({
            "source": source,
            "text": text[:300],
            "score": round(float(score), 3),
        })
        self._trim()

    def record_active_memories(self, labels: List[str]) -> None:
        self.active_memories = [str(label) for label in labels if label][: self.max_recent]
        self._trim()

    def record_planned_action(self, action: str, *, status: str = "pending") -> None:
        if not action:
            return
        self.planned_actions.append({"action": action, "status": status})
        self._trim()

    def record_open_question(self, question: str) -> None:
        if question and question not in self.open_questions:
            self.open_questions.append(question)
            self.open_questions = self.open_questions[-6:]

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "current_input": self.current_input[:300],
            "current_goal": self.current_goal,
            "goal_stack": list(self.goal_stack),
            "active_beliefs": list(self.active_beliefs),
            "retrieved_knowledge": list(self.retrieved_knowledge),
            "active_memories": list(self.active_memories),
            "planned_actions": list(self.planned_actions),
            "recent_decisions": list(self.recent_decisions[-self.max_recent:]),
            "open_questions": list(self.open_questions),
            "active_entities": list(self.active_entities),
            "facts": [dict(item) for item in self.facts],
            "constraints": list(self.constraints),
            "dialogue_state": _encode_dialogue_state(self.dialogue_state),
            "response_candidate": self.response_candidate.to_dict() if self.response_candidate else None,
            "previous_response_candidate": (
                self.previous_response_candidate.to_dict()
                if self.previous_response_candidate else None
            ),
            "selected_response_source": self.selected_response_source,
            "last_reply": self.last_reply[:300],
            "last_critic_verdict": self.last_critic_verdict,
            "last_confidence": self.last_confidence,
            "design": copy.deepcopy(self.design),
        }

    def summary(self) -> Dict[str, Any]:
        active_goal = self.goal_stack[-1] if self.goal_stack else None
        return {
            "turn_index": self.turn_index,
            "current_goal": self.current_goal,
            "goal_count": len(self.goal_stack),
            "active_belief_count": len(self.active_beliefs),
            "retrieved_count": len(self.retrieved_knowledge),
            "decision_count": len(self.recent_decisions),
            "last_critic_verdict": self.last_critic_verdict,
            "active_goal_progress": (active_goal or {}).get("progress"),
            "design_subject": (self.design or {}).get("subject"),
            "design_feature_count": len((self.design or {}).get("features") or []),
        }

    def to_dict(self) -> Dict[str, Any]:
        return self.snapshot()

    def load_dict(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.turn_index = int(data.get("turn_index", 0) or 0)
        self.current_goal = data.get("current_goal")
        self.goal_stack = list(data.get("goal_stack", []) or [])
        self.active_beliefs = list(data.get("active_beliefs", []) or [])
        self.active_entities = list(data.get("active_entities", []) or [])[-self.max_recent:]
        self.facts = [dict(item) for item in (data.get("facts", []) or []) if isinstance(item, dict)][-self.max_recent:]
        self.constraints = [str(item) for item in (data.get("constraints", []) or [])][-self.max_recent:]
        dialogue_state = data.get("dialogue_state")
        self.dialogue_state = _decode_dialogue_state(dialogue_state) if isinstance(dialogue_state, dict) else {}
        candidate = data.get("response_candidate")
        self.response_candidate = (
            ResponseCandidate(
                text=str(candidate.get("text", "")),
                source=str(candidate.get("source", "unknown")),
                confidence=float(candidate.get("confidence", 0.65) or 0.0),
                evidence=[dict(item) for item in candidate.get("evidence", []) if isinstance(item, dict)],
            )
            if isinstance(candidate, dict) else None
        )
        previous_candidate = data.get("previous_response_candidate")
        self.previous_response_candidate = (
            ResponseCandidate(
                text=str(previous_candidate.get("text", "")),
                source=str(previous_candidate.get("source", "unknown")),
                confidence=float(previous_candidate.get("confidence", 0.65) or 0.0),
                evidence=[
                    dict(item) for item in previous_candidate.get("evidence", [])
                    if isinstance(item, dict)
                ],
            )
            if isinstance(previous_candidate, dict) else None
        )
        self.selected_response_source = data.get("selected_response_source")
        self.recent_decisions = list(data.get("recent_decisions", []) or [])[-self.max_recent:]
        self.last_reply = data.get("last_reply", "")
        self.last_critic_verdict = data.get("last_critic_verdict", "ACCEPT")
        self.last_confidence = float(data.get("last_confidence", 0.0) or 0.0)
        design = data.get("design")
        self.design = copy.deepcopy(design) if isinstance(design, dict) else None
        if not self.constraints and self.design:
            self.constraints = [str(item) for item in self.design.get("requirements", [])][-self.max_recent:]

    def _trim(self) -> None:
        self.retrieved_knowledge = self.retrieved_knowledge[-self.max_recent:]
        self.recent_decisions = self.recent_decisions[-self.max_recent:]
        self.planned_actions = self.planned_actions[-self.max_recent:]
        self.goal_stack = self.goal_stack[-12:]
        self.active_entities = self.active_entities[-self.max_recent:]
        self.facts = self.facts[-self.max_recent:]
        self.constraints = self.constraints[-self.max_recent:]
