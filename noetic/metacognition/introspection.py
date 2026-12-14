"""
Metacognitive Monitor & Introspection Engine.
Enables the AI to perceive what is happening inside its own mind:
- Observes working memory shifts and activation flux.
- Detects cognitive dissonance, entropy, and conceptual drift.
- Self-explains internal state transitions in real time.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional
from .state_events import CognitiveEvent, CognitiveEventType
from ..memory.associative_network import AssociativeMemoryNetwork


@dataclass
class IntrospectiveState:
    timestamp: float
    working_memory_snapshot: List[str]
    active_nodes_count: int
    cognitive_load: float            # 0.0 (idle) to 1.0 (saturated)
    internal_entropy: float          # Disorganization / divergence index
    dissonance_level: float          # Conflicting beliefs / uncertainty index
    dominant_thought: Optional[str]
    recent_events_count: int
    self_reflection_summary: str


class MetacognitiveMonitor:
    def __init__(self, memory_network: AssociativeMemoryNetwork):
        self.memory = memory_network
        self.event_stream: List[CognitiveEvent] = []
        self.state_history: List[IntrospectiveState] = []
        self._last_entropy: float = 0.5
        self._event_counter: int = 0

    def record_event(
        self,
        event_type: CognitiveEventType,
        description: str,
        details: Optional[Dict[str, Any]] = None,
        entropy_impact: float = 0.0,
        salience: float = 0.5,
    ) -> CognitiveEvent:
        """Log an internal mental change with telemetry."""
        self._event_counter += 1
        event = CognitiveEvent(
            event_id=f"cog_evt_{self._event_counter}",
            event_type=event_type,
            timestamp=time.time(),
            description=description,
            details=details or {},
            entropy_impact=entropy_impact,
            salience=salience,
        )
        self.event_stream.append(event)
        return event

    def compute_cognitive_metrics(self) -> Dict[str, float]:
        """Calculates instantaneous load, entropy, and dissonance."""
        all_nodes = self.memory.lattice.all_nodes()
        if not all_nodes:
            return {"load": 0.0, "entropy": 0.0, "dissonance": 0.0, "active_nodes_count": 0}

        # 1. Cognitive Load: working memory fullness + active node proportion
        wm_ratio = len(self.memory.working_memory) / max(1, self.memory.working_memory_capacity)
        active_nodes = [n for n in all_nodes if n.activation > 0.15]
        active_ratio = min(1.0, len(active_nodes) / max(1, len(all_nodes)))
        cognitive_load = min(1.0, (wm_ratio * 0.6) + (active_ratio * 0.4))

        # 2. Shannon Entropy of Activation Distribution across nodes
        total_act = sum(n.activation for n in all_nodes)
        if total_act > 0.001:
            probs = [n.activation / total_act for n in all_nodes if n.activation > 0.001]
            entropy = -sum(p * math.log2(p) for p in probs)
            # Normalize by log2(N)
            max_entropy = math.log2(max(2, len(all_nodes)))
            normalized_entropy = min(1.0, entropy / max_entropy)
        else:
            normalized_entropy = 0.1

        # 3. Dissonance Level: opposing relations or unresolved hypothesis tension in active focus
        wm_set = set(self.memory.working_memory)
        raw_diss = 0.0
        inhibit_edges = [
            e for e in self.memory.lattice.all_edges()
            if e.relation in ("inhibits", "contradicts", "conflicts_with")
        ]
        for e in inhibit_edges:
            src = self.memory.lattice.get_node(e.source)
            tgt = self.memory.lattice.get_node(e.target)
            if not (src and tgt):
                continue
            in_focus = (src.id in wm_set or tgt.id in wm_set)
            if (in_focus and src.activation > 0.35 and tgt.activation > 0.35) or (src.activation > 0.60 and tgt.activation > 0.60):
                raw_diss += (src.activation * tgt.activation * e.weight)
        dissonance = 1.0 - math.exp(-raw_diss * 0.65) if raw_diss > 0.0 else 0.0

        return {
            "load": round(cognitive_load, 3),
            "entropy": round(normalized_entropy, 3),
            "dissonance": round(dissonance, 3),
            "active_nodes_count": len(active_nodes),
        }

    def inspect_internal_state(self) -> IntrospectiveState:
        """
        Generates a human-like self-awareness snapshot:
        'What changes are happening inside me right now?'
        """
        metrics = self.compute_cognitive_metrics()
        wm_snapshot = list(self.memory.working_memory)

        # Determine dominant conceptual focus
        dominant_label = None
        if wm_snapshot:
            dominant_id = wm_snapshot[-1]
            dominant_node = self.memory.lattice.get_node(dominant_id)
            if dominant_node:
                dominant_label = f"{dominant_node.label} [{dominant_node.domain}]"

        # Generate introspective reflection narrative
        narrative_parts = []
        if metrics["load"] > 0.7:
            narrative_parts.append("High mental load; multiple concept clusters firing simultaneously.")
        elif metrics["load"] < 0.25:
            narrative_parts.append("Cognitive resting state; low baseline mental chatter.")
        else:
            narrative_parts.append("Moderate cognitive focus.")

        if metrics["entropy"] > 0.7:
            narrative_parts.append("Divergent exploratory mode: activation is widely dispersed across latent branches.")
        elif metrics["entropy"] < 0.3:
            narrative_parts.append("Convergent locked focus: activation tightly concentrated around focal anchors.")

        if metrics["dissonance"] > 0.3:
            narrative_parts.append(f"Cognitive dissonance detected ({metrics['dissonance']}): conflicting concepts or evidence tension.")

        recent_events = self.event_stream[-5:]
        if recent_events:
            last_evt = recent_events[-1]
            narrative_parts.append(f"Most recent mental shift: {last_evt.description}")

        summary = " | ".join(narrative_parts)

        state = IntrospectiveState(
            timestamp=time.time(),
            working_memory_snapshot=wm_snapshot,
            active_nodes_count=int(metrics["active_nodes_count"]),
            cognitive_load=metrics["load"],
            internal_entropy=metrics["entropy"],
            dissonance_level=metrics["dissonance"],
            dominant_thought=dominant_label,
            recent_events_count=len(self.event_stream),
            self_reflection_summary=summary,
        )
        self.state_history.append(state)
        return state

    def explain_internal_shifts(self, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Provides introspective audit of recent cognitive events:
        'What specifically changed inside me and why?'
        """
        recent = self.event_stream[-limit:]
        return [
            {
                "time_offset_sec": round(time.time() - evt.timestamp, 2),
                "type": evt.event_type.value,
                "description": evt.description,
                "salience": evt.salience,
                "details": evt.details,
            }
            for evt in recent
        ]
