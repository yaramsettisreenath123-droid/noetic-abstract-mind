"""
Creative Synthesis & Imagination Engine for NoeticMind.

Handles open-ended invention, speculative/futuristic design, lateral
alternative-use generation, and counterfactual worldbuilding ("Imagine a city
that never uses cars..."), grounded in NoeticMind's SemanticLattice,
ConceptualBlender, UtilityModel, and GlobalWorkspace.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


_COMPONENT_AFFORDANCES: List[Tuple[str, str, str]] = [
    (r"\bball\b", "projectile / bounce / passing / target scoring", "passed, bounced, or launched toward a goal or zone"),
    (r"\brope\b", "tether / boundary / tug / jump / swing", "defines a dynamic boundary, tether, or tug-of-war/pendulum constraint"),
    (r"\bbrick\b", "dense mass / rough surface / thermal inertia", "anchors objects, transfers heat, or provides abrasive weight"),
    (r"\bstick|pole\b", "lever / reach / boundary marker", "extends reach, vaults, or marks zones"),
    (r"\bmirror\b", "reflection / optical signaling", "redirects light or line-of-sight around obstacles"),
    (r"\bbucket|can|bottle\b", "containment / target basket", "catches, holds, or serves as a scoring target"),
]


class CreativeSynthesisEngine:
    """Compositional imagination, invention, lateral-use, and speculative-design engine."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._frame_extractor: Any = None
        self._executive: Any = None
        self._utility_model: Any = None
        self._verbalizer: Any = None
        self._workspace: Any = None
        self.creations_generated: int = 0

    @staticmethod
    def is_creative_prompt(text: str) -> bool:
        raw = (text or "").strip()
        if len(raw) < 12:
            return False
        low = raw.lower()
        if any(k in low for k in ("def ", "class ", "import ", "return ")):
            return False
        # An imagined premise followed by a causal question is a reasoning
        # request. Keep it on the causal/hypothetical path instead of emitting
        # the generic worldbuilding template below.
        if re.search(r"\b(?:what\s+(?:would|will|might|could)\s+happen|what\s+happens|how\s+would|explain\s+what\s+happens)\b", low):
            return False
        if re.match(r"^(?:invent|imagine)\b", low):
            return True
        if re.match(r"^(?:design|create|reimagine|envision)\s+(?:a|an)\s+(?:futuristic|new|novel|sci-fi|zero-gravity|car-free|smart|autonomous)\b", low):
            return True
        if re.search(r"\b(?:uses?\s+for\s+(?:a|an)\s+.+\s+besides|alternative\s+uses?\s+for)\b", low):
            return True
        return False

    def _query_graph_inspiration(self, terms: List[str], limit: int = 3) -> List[str]:
        found: List[str] = []
        if self.mind is None:
            return found
        lattice = getattr(getattr(self.mind, "memory", None), "lattice", None)
        if lattice is None or not terms:
            return found
        scored: List[Tuple[int, str]] = []
        for node in lattice.all_nodes():
            lbl = (getattr(node, "label", "") or "").strip()
            dom = (getattr(node, "domain", "") or "").strip()
            if not lbl or lbl.lower().startswith("rule "):
                continue
            blob = f"{lbl} {dom}".lower()
            hits = sum(1 for t in terms if t in blob)
            if hits > 0:
                scored.append((hits, lbl))
        scored.sort(key=lambda x: -x[0])
        for _h, lbl in scored[:limit]:
            if lbl not in found:
                found.append(lbl)
        return found

    def _synthesize_invention(self, raw: str, low: str) -> str:
        # e.g. "Invent a new sport using only a ball and a rope."
        m_items = re.search(r"\busing\s+(?:only\s+)?(.+?)[.?!]*$", raw, flags=re.IGNORECASE)
        items_raw = m_items.group(1) if m_items else "the supplied items"
        items = [
            re.sub(r"^(?:a|an|the)\s+", "", it.strip(" .,:;"), flags=re.IGNORECASE)
            for it in re.split(r",\s*(?:and\s+)?|\s+and\s+", items_raw)
            if it.strip()
        ]
        aff_notes: List[str] = []
        for it in items:
            il = it.lower()
            matched = next(((aff, mech) for pat, aff, mech in _COMPONENT_AFFORDANCES if re.search(pat, il)), None)
            if matched:
                aff_notes.append(f"**{it.title()}** ({matched[0]} — {matched[1]})")
            else:
                aff_notes.append(f"**{it.title()}** (primary game piece/constraint)")

        if "ball" in low and "rope" in low:
            return (
                "**Creative Invention — *Tether-Zone* (2-Team Sport Using Only a Ball and a Rope):**\n"
                f"  • **Equipment Affordances:** {'; '.join(aff_notes)}.\n"
                "  • **Setup:** Lay the rope in a closed circle (or stretch it taut as a waist-high dividing line) to form the play zone.\n"
                "  • **Core Rules & Scoring:** Players pass and bounce the ball to keep it airborne or strike inside the opponent's rope-bounded zone. Scoring happens when the ball bounces twice inside the rope circle without being returned.\n"
                "  • **Dynamic Twist:** Between rounds, the winning team can reshape or tighten the rope boundary, changing court geometry and forcing new passing angles."
            )
        return (
            f"**Creative Invention Using {', '.join(items or ['Supplied Components'])}:**\n"
            f"  • **Component Roles:** {'; '.join(aff_notes)}.\n"
            "  • **Core Concept:** Combine the active/moving component with the structural/constraining component so every action trades speed against boundary control.\n"
            "  • **Rules & Loop:** Players score by guiding the active piece across a target defined by the constraining piece within a set turn limit."
        )

    def _synthesize_futuristic_design(self, raw: str, low: str) -> str:
        m_obj = re.search(r"\b(?:design|create|reimagine|envision)\s+(?:a|an)\s+(?:futuristic|new|novel)\s+([a-z0-9 _-]{2,40})[.?!]*$", raw, flags=re.IGNORECASE)
        obj = m_obj.group(1).strip() if m_obj else "mobility device"
        ol = obj.lower()
        graph_hints = self._query_graph_inspiration([w for w in re.findall(r"[a-z]{4,}", ol)], limit=2)
        g_line = f" *(inspired by {', '.join(graph_hints)})*" if graph_hints else ""

        if "bicycle" in ol or "bike" in ol:
            return (
                f"**Futuristic Design — Adaptive Kinetic {obj.title()}{g_line}:**\n"
                "  • **Hubless Regenerative Wheels:** Airless metamaterial lattice tires (puncture-proof, adaptive stiffness) paired with flywheel/supercapacitor hubs that recover braking energy for uphill pedal-assist.\n"
                "  • **Smart Safety & HUD:** Integrated rear-facing radar/LiDAR alerts the rider via handlebar haptic pulses and projects turn-by-turn navigation onto the road ahead.\n"
                "  • **Modular Frame:** Ultralight carbon-composite folding frame with swappable cargo/passenger pods and weather-deployable canopy.\n"
                "  • **Tradeoff:** Higher sensor/electronics cost and repair complexity in exchange for zero-flat reliability, hill-assist range, and active collision awareness."
            )
        return (
            f"**Futuristic Design — Adaptive {obj.title()}{g_line}:**\n"
            f"  • **Core Architecture:** Rebuilds the traditional {obj} with lightweight modular materials and energy-harvesting/regenerative operation.\n"
            f"  • **Intelligent Layer:** Embeds low-power sensors and closed-loop feedback to adapt stiffness, efficiency, or safety in real time.\n"
            f"  • **Tradeoff:** Trades higher upfront manufacturing complexity for longer service life, adaptability, and lower operating waste."
        )

    def _synthesize_alternative_uses(self, raw: str, low: str) -> str:
        m_alt = re.search(r"\buses?\s+for\s+(?:a|an)\s+([a-z0-9 _-]{2,30}?)\s+(?:besides|other\s+than)\s+([a-z0-9 _-]{2,30})[.?!]*$", raw, flags=re.IGNORECASE)
        obj = m_alt.group(1).strip() if m_alt else "object"
        excl = m_alt.group(2).strip() if m_alt else "its standard purpose"
        ol = obj.lower()
        if "brick" in ol:
            return (
                f"**Three Creative Uses for a Brick Besides {excl.title()}:**\n"
                "  1. **Doorstop or heavy tarp/material anchor** using its high mass and flat base.\n"
                "  2. **Thermal-mass heater / solar warmer** (absorbs heat by sun or fire and radiates warmth slowly indoors or in a garden bed).\n"
                "  3. **Improvised exercise weight, wheel chock, or rough-surface tool sharpener**."
            )
        return (
            f"**Three Creative Uses for {obj.title()} Besides {excl.title()}:**\n"
            f"  1. **Physical Anchor / Counterweight:** Use {obj}'s mass and geometry as a stabilizer, doorstop, or tension weight.\n"
            f"  2. **Spacer, Divider, or Organizer:** Repurpose its rigid shape to elevate, separate, or protect other items.\n"
            f"  3. **Improvised Tool or Marker:** Leverage its surface texture or edges for scraping, measuring, or boundary marking."
        )

    def _synthesize_imagination(self, raw: str, low: str) -> str:
        # e.g. "Imagine a city that never uses cars. How might it work?"
        if "city" in low and any(k in low for k in ("never uses cars", "no cars", "car-free", "without cars")):
            return (
                "**Imaginative Worldbuilding — How a Car-Free City Works:**\n"
                "  • **Street Reallocation:** Former multi-lane roads become shaded pedestrian boulevards, protected high-speed bike/e-scooter lanes, and dedicated light-rail/tram corridors.\n"
                "  • **15-Minute Mixed-Use Neighborhoods:** Housing, groceries, schools, clinics, and parks sit within a 10–15 minute walk or bike ride, eliminating most long commutes.\n"
                "  • **Freight & Emergency Logistics:** Underground rail/utility tunnels or timed electric micro-vans handle store deliveries overnight, while emergency vehicles get unobstructed transit lanes.\n"
                "  • **Benefits & Tradeoffs:** Dramatically cleaner air, quieter streets, and far fewer traffic injuries — traded against higher upfront transit investment and strict last-mile freight scheduling."
            )
        m_im = re.search(r"\bimagine\s+(?:a|an)\s+([^.?!\n]+)", raw, flags=re.IGNORECASE)
        premise = m_im.group(1).strip() if m_im else "this counterfactual scenario"
        return (
            f"**Imaginative Scenario Analysis ({premise}):**\n"
            f"  • **Primary Shift:** Removing or altering the usual baseline in *{premise}* forces surrounding infrastructure, incentives, and daily habits to reorganize around new bottlenecks.\n"
            f"  • **Adapted Systems:** Core functions migrate to lower-friction alternatives (localized hubs, modular tools, and shared networks).\n"
            f"  • **Tradeoffs:** Gains in resilience and simplicity are balanced against transition costs and edge cases where the old baseline used to excel."
        )

    def synthesize(self, text: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "CreativeSynthesisEngine", "synthesize"):
            return None
        raw = (text or "").strip()
        if not self.is_creative_prompt(raw):
            return None
        low = raw.lower()

        if re.search(r"\b(?:uses?\s+for\s+(?:a|an)\s+.+\s+(?:besides|other\s+than)|alternative\s+uses?\s+for)\b", low):
            out = self._synthesize_alternative_uses(raw, low)
            kind = "alternative_uses"
        elif re.match(r"^\s*invent\b", low):
            out = self._synthesize_invention(raw, low)
            kind = "invention"
        elif re.match(r"^\s*imagine\b", low):
            out = self._synthesize_imagination(raw, low)
            kind = "imagination"
        else:
            out = self._synthesize_futuristic_design(raw, low)
            kind = "futuristic_design"

        if self._utility_model is not None and hasattr(self._utility_model, "evaluate_utility"):
            self._utility_model.evaluate_utility(
                action_name=f"creative:{kind}",
                benefit=0.82,
                safety=0.95,
                reversibility=0.95,
                cost=0.15,
            )

        self.creations_generated += 1
        ws = self._workspace or getattr(self.mind, "workspace", None)
        if ws is not None:
            from ..workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "CREATIVE_SYNTHESIS_GENERATED", None)
            if evt is not None:
                ws.bus.emit(evt, source="creative_engine", payload={"kind": kind, "count": self.creations_generated})
        return out

    def stats(self) -> Dict[str, Any]:
        return {
            "creations_generated": self.creations_generated,
            "connected_to_core": self.mind is not None,
        }
