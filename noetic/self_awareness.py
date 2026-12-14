"""Self-Awareness & Central Core Reporting Engine for NoeticMind.

Tracks live self-state, subsystem reports, important core changes, and
turn-level self-reflections so NoeticMind (Core) acts as the single
thinking and decision-making authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional


@dataclass
class ImportantChangeRecord:
    timestamp: float
    component: str
    change_type: str
    summary: str
    impact: str = "medium"
    core_approved: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "component": self.component,
            "change_type": self.change_type,
            "summary": self.summary,
            "impact": self.impact,
            "core_approved": self.core_approved,
        }


class SelfAwarenessEngine:
    """Live self-awareness, change tracking, and central-core reflection."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.important_changes: List[ImportantChangeRecord] = []
        self.subsystem_reports: List[Dict[str, Any]] = []
        self.self_reflections: List[Dict[str, Any]] = []
        self._executive = getattr(mind, "executive", None) if mind else None
        self._governance = getattr(mind, "governance", None) if mind else None
        self._workspace = getattr(mind, "workspace", None) if mind else None

    def record_important_change(
        self,
        component: str,
        change_type: str,
        summary: str,
        impact: str = "medium",
        approved: bool = True,
    ) -> Dict[str, Any]:
        """Record an important architectural, belief, goal, or state change to Core."""
        rec = ImportantChangeRecord(
            timestamp=time.time(),
            component=str(component or "core"),
            change_type=str(change_type or "state_update"),
            summary=str(summary or "")[:240],
            impact=str(impact or "medium"),
            core_approved=bool(approved),
        )
        self.important_changes.append(rec)
        if len(self.important_changes) > 200:
            self.important_changes = self.important_changes[-200:]
        return rec.to_dict()

    def record_subsystem_report(
        self,
        subsystem: str,
        report_type: str,
        payload: Any,
        confidence: float = 0.5,
    ) -> Dict[str, Any]:
        """Log a structured report submitted by a subsystem to Core."""
        entry = {
            "timestamp": time.time(),
            "subsystem": str(subsystem),
            "report_type": str(report_type),
            "confidence": round(float(confidence), 3),
            "payload": payload if isinstance(payload, (dict, list, str, int, float, bool)) else str(payload)[:200],
        }
        self.subsystem_reports.append(entry)
        if len(self.subsystem_reports) > 200:
            self.subsystem_reports = self.subsystem_reports[-200:]
        return entry

    def reflect_on_turn(
        self,
        query: str,
        response: str,
        confidence: float,
        contradictions: int = 0,
    ) -> Dict[str, Any]:
        """Generate a live self-reflection from actual turn outcome and Core state."""
        low = (response or "").lower()
        epistemic_stance = (
            "honest_refusal"
            if ("i don't know" in low or "not enough verified" in low)
            else ("conflict_detected" if "conflicting" in low else "grounded_answer")
        )
        reflection = {
            "timestamp": time.time(),
            "query_preview": (query or "")[:120],
            "epistemic_stance": epistemic_stance,
            "confidence": round(float(confidence), 3),
            "contradictions": int(contradictions),
            "subsystems_reported": len({r["subsystem"] for r in self.subsystem_reports[-8:]}),
            "important_changes_total": len(self.important_changes),
        }
        self.self_reflections.append(reflection)
        if len(self.self_reflections) > 100:
            self.self_reflections = self.self_reflections[-100:]
        return reflection

    def inspect_self(self) -> Dict[str, Any]:
        """Return a live snapshot of NoeticMind's self-awareness and Core authority state."""
        mind = self.mind
        belief_count = len(getattr(getattr(mind, "beliefs", None), "beliefs", {}) or {}) if mind else 0
        exp_stats = mind.experience_store.stats() if mind and hasattr(mind, "experience_store") else {}
        integ = mind.cognitive_integration_report() if mind and hasattr(mind, "cognitive_integration_report") else {}
        return {
            "identity": getattr(mind, "name", "Noetic-Alpha"),
            "core_is_central_authority": True,
            "connected_subsystems": integ.get("connected_subsystems", 0),
            "total_subsystems": integ.get("total_subsystems", 0),
            "all_connected": integ.get("all_connected", False),
            "all_peer_linked": integ.get("all_peer_linked", False),
            "tracked_beliefs": belief_count,
            "experience_count": exp_stats.get("total_experiences", 0),
            "important_changes_count": len(self.important_changes),
            "recent_important_changes": [c.to_dict() for c in self.important_changes[-5:]],
            "recent_subsystem_reports": list(self.subsystem_reports[-6:]),
            "last_reflection": self.self_reflections[-1] if self.self_reflections else None,
            "connected_to_core": mind is not None,
        }

    def format_self_awareness_report(self) -> str:
        """Render a human-readable self-awareness report from live Core state."""
        snap = self.inspect_self()
        lines = [
            f"**Self-Awareness & Core Authority Report (`{snap['identity']}`):**",
            f"  • **Central Authority:** Core (`NoeticMind`) — all subsystems report to Core (`all_connected={snap['all_connected']}`, `all_peer_linked={snap['all_peer_linked']}`).",
            f"  • **Connected Subsystems:** {snap['connected_subsystems']} / {snap['total_subsystems']}",
            f"  • **Tracked Beliefs / Experiences:** {snap['tracked_beliefs']} belief(s), {snap['experience_count']} experience(s)",
            f"  • **Important Core Changes Logged:** {snap['important_changes_count']}",
        ]
        if snap["recent_important_changes"]:
            latest = snap["recent_important_changes"][-1]
            lines.append(
                f"  • **Latest Core Change:** `{latest['component']}` ({latest['change_type']}): {latest['summary']}"
            )
        if snap["last_reflection"]:
            ref = snap["last_reflection"]
            lines.append(
                f"  • **Last Self-Reflection:** stance=`{ref['epistemic_stance']}`, confidence=`{ref['confidence']}`, contradictions=`{ref['contradictions']}`"
            )
        return "\n".join(lines)

    def stats(self) -> Dict[str, Any]:
        return {
            "important_changes": len(self.important_changes),
            "subsystem_reports": len(self.subsystem_reports),
            "self_reflections": len(self.self_reflections),
            "connected_to_core": self.mind is not None,
        }
