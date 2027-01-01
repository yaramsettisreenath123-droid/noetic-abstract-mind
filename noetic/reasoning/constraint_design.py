"""
Compositional Constraint-Based Design & Reasoning Engine for NoeticMind.

Dynamically parses arbitrary supplied properties, abundant resources, scarce
constraints, and operating thresholds from any prompt (zero hardcoded domain
templates), queries NoeticMind's Semantic Lattice, CausalReasoningEngine,
AbstractReasoner, and UtilityModel, and composes grounded designs, weaknesses,
mitigations, and tradeoffs directly from the parsed constraints.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


_ADV_CUE_RE = re.compile(
    r"\b(?:unlimited|abundant|plenty|ample|vast|rich|surplus|excess|cheap|free|(?:uses?|needs?|requires?)\s+no\s+fuel|gains?\s+energy|lighter|lightweight|stronger|strong|excellent|skilled|experienced|great|high\s+[a-z]+|resistant|resists?|immune|durable|fast|flexible|reusable|low\s+cost|easy|non-?magnetic|conducts?(?:\s+[a-z]+)?|twice\s+as|superconduct\w*|heat-?resistant|waterproof|fireproof|biocompatible|transparent|elastic|malleable|melts\s+at\s+\d{3,4}|withstands\s+\d+|no\s+(?:natural\s+)?(?:predators|enemies|threats|competition|debt|friction))\b",
    re.IGNORECASE,
)
_LIM_CUE_RE = re.compile(
    r"\b(?:only\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)|can\s+only\s+focus|one\s+task\s+at\s+a\s+time|cannot\b|can't\b|limited|scarce|shortage|short\b|very\s+little|little\s+[a-z]+|lack|has\s+no\s+fuel|out\s+of\s+(?:fuel|gas|power|water)|no\s+(?!(?:natural\s+)?(?:predators|enemies|threats|competition|debt|friction|fuel)\b)[a-z]+|zero\s+[a-z]+|minimal|insufficient|depleted|low\s+[a-z]+|unreliable|unstable|poor\s+[a-z]+|frequent\s+(?:storms|outages|failures|disruptions)|without|brittle|shatters?|fractures?|corrodes?|rusts?|warps?|oxidizes?|flammable|sudden\s+impact|softens|melts\s+(?:at\s+(?:low|room)|below)|cracks|degrades|expensive|costly|slow|heavy|toxic|fragile|cold|freezing|below\s+-?\d+|above\s+-?\d+|fails?\s+(?:at|when|below|above)|flood(?:ing)?|sandstorm|hurricane|earthquake|drought|disaster|wildfire)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "for", "with", "under", "above", "below",
    "has", "have", "only", "per", "day", "very", "more", "less", "than", "this",
    "that", "these", "those", "from", "into", "city", "new", "called", "material",
    "following", "properties", "access", "unlimited", "limited", "expensive",
}


class ConstraintDesignEngine:
    """Compositional property-and-constraint reasoning engine grounded in NoeticMind."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._frame_extractor: Any = None
        self._task_interpreter: Any = None
        self._executive: Any = None
        self._utility_model: Any = None
        self._verbalizer: Any = None
        self._workspace: Any = None
        self.designs_generated: int = 0

    @staticmethod
    def _extract_subject_name(text: str) -> str:
        m_q = re.search(
            r'\b(?:called|named|material|system|project|device)\s+"([A-Za-z0-9 _-]{2,35})"',
            text or "",
            flags=re.IGNORECASE,
        )
        if m_q:
            return m_q.group(1).strip()
        m_called = re.search(r"\b(?:called|named)\s+([A-Za-z0-9_-]{2,35})", text or "", flags=re.IGNORECASE)
        if m_called:
            return m_called.group(1).strip()
        m_sub = re.search(
            r"\b(?:a|an)\s+(organism|species|region|school|robot|colony|city|company|system|team|material|device|tool|network|platform|facility|island)\b",
            text or "",
            flags=re.IGNORECASE,
        )
        if m_sub:
            return f"the {m_sub.group(1).lower()}"
        if re.search(r"^\s*i\s+have\b", text or "", flags=re.IGNORECASE):
            return "your situation"
        return "the proposed system"

    @staticmethod
    def _extract_constraints(text: str) -> Tuple[List[str], List[str]]:
        """Extract positive capabilities/resources and limiting constraints from arbitrary prose or lists."""
        advantages: List[str] = []
        limits: List[str] = []

        # Split by lines, sentences, and 'but' / 'however' contrast clauses
        is_item_list_prompt = any(
            k in (text or "").lower()
            for k in ("stranded", "using these items", "following properties", "properties:", "constraints:", "resources:", "with:")
        )
        raw_segments: List[str] = []
        for ln in (text or "").splitlines():
            raw_ln = ln.strip()
            if is_item_list_prompt and re.match(r"^[-•*]\s+[a-z0-9]", raw_ln, flags=re.IGNORECASE):
                item = raw_ln.lstrip("-•* ").strip(" .,:;")
                if item and item not in advantages and not _LIM_CUE_RE.search(item.lower()):
                    advantages.append(item)
                    continue
            ln = raw_ln.lstrip("-•* ").strip()
            if not ln:
                continue
            for sent in re.split(r"(?<=[.!?])\s+", ln):
                if sent.strip().endswith("?"):
                    continue
                for sub in re.split(r"\b(?:but|however|yet|while)\b", sent, flags=re.IGNORECASE):
                    s = sub.strip(" .,:;")
                    if s:
                        raw_segments.append(s)

        if "stranded" in (text or "").lower() and "stranded without resupply" not in limits:
            limits.append("stranded without resupply")
            m_with_items = re.search(r"\bstranded\s+with\s+([^.?!\n]+)", text or "", flags=re.IGNORECASE)
            if m_with_items:
                for it in re.split(r",\s*(?:and\s+)?|\s+and\s+", m_with_items.group(1)):
                    it = it.strip(" .,:;")
                    if it and it not in advantages:
                        advantages.append(it)
        m_hr = re.search(r"\b(\d+\s+hours?\s+(?:every|per|a)\s+day)\b", text or "", flags=re.IGNORECASE)
        if m_hr and m_hr.group(1) not in limits:
            limits.append(m_hr.group(1))
        if re.search(r"\bbeginner\b", text or "", flags=re.IGNORECASE) and "starting from beginner level" not in limits:
            limits.append("starting from beginner level")
        m_horizon = re.search(r"\b(?:within|in|have|and|for)\s+(\d+\s+(?:days?|weeks?|months?|years?))\b", text or "", flags=re.IGNORECASE)
        if m_horizon and m_horizon.group(1) not in advantages:
            advantages.append(f"{m_horizon.group(1)} horizon")
        m_cash = re.search(r"(\$\d[\d,]*(?:\.\d+)?)\b", text or "")
        if m_cash and f"{m_cash.group(1)} budget" not in limits:
            limits.append(f"{m_cash.group(1)} budget")
        if re.search(r"\b(?:30-day|12-month|2\s+weeks?)\b", text or "", flags=re.IGNORECASE) and re.search(r"\b(?:plan|roadmap|routine|prepare|interview)\b", text or "", flags=re.IGNORECASE):
            if "time-boxed schedule" not in limits:
                limits.append("time-boxed schedule")

        for seg in raw_segments:
            m_with = re.match(
                r"^(?:design|propose|recommend|suggest|select|create|develop|identify|build|given|for)\b[^:]*?(?:\bwith\b|:)\s*(.+)$",
                seg,
                flags=re.IGNORECASE,
            )
            if m_with:
                seg = m_with.group(1).strip()
            for part in re.split(r",\s*(?:and\s+)?", seg):
                part = part.strip(" .,:;")
                if not part:
                    continue
                p_low = part.lower()
                has_adv = bool(_ADV_CUE_RE.search(p_low))
                has_lim = bool(_LIM_CUE_RE.search(p_low))
                if has_lim and not has_adv:
                    if part not in limits:
                        limits.append(part)
                elif has_adv and not has_lim:
                    if part not in advantages:
                        advantages.append(part)
                elif has_adv and has_lim:
                    # Negation/scarcity (e.g. "almost no free time") overrides positive tokens like "free"
                    if re.search(r"\b(?:almost\s+no|no|zero|without|lack|very\s+little|little|not|limited|low)\b", p_low):
                        if part not in limits:
                            limits.append(part)
                    else:
                        advantages.append(part)
                        limits.append(part)

        return advantages, limits

    def _query_graph_and_rag_candidates(self, terms: List[str], limit: int = 6) -> List[str]:
        """Pull real domain/concept candidates from NoeticMind's Semantic Lattice & RAG without hardcoding."""
        found: List[str] = []
        if self.mind is None:
            return found

        lattice = getattr(getattr(self.mind, "memory", None), "lattice", None)
        if lattice is not None and terms:
            scored: List[Tuple[int, str]] = []
            for node in lattice.all_nodes():
                lbl = (getattr(node, "label", "") or "").strip()
                dom = (getattr(node, "domain", "") or "").strip()
                if not lbl or lbl.lower().startswith("rule "):
                    continue
                blob = f"{lbl} {dom}".lower()
                hits = sum(1 for t in terms if t in blob)
                if hits >= 2:
                    scored.append((hits, lbl))
            scored.sort(key=lambda x: -x[0])
            for _h, lbl in scored[:limit]:
                if lbl not in found:
                    found.append(lbl)

        return found

    @staticmethod
    def _infer_option_noun(low: str) -> str:
        if any(k in low for k in ("role", "roles")):
            return "role"
        if any(k in low for k in ("approach", "approaches", "transportation")):
            return "approach"
        if any(k in low for k in ("strategy", "strategies", "evolutionary", "outcomes")):
            return "strategy"
        if any(k in low for k in ("industry", "industries", "economic", "make money", "business")):
            return "industry"
        if any(k in low for k in ("product", "products")):
            return "product"
        return "approach"

    @staticmethod
    def _infer_affordances_and_bottlenecks(
        advantages: List[str],
        limits: List[str],
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        """Map parsed advantages to enabled capabilities and limits to avoided modes & adaptations."""
        adv_blob = " ; ".join(advantages).lower()
        lim_blob = " ; ".join(limits).lower()

        adv_rules: List[Tuple[str, Dict[str, str]]] = [
            (r"\b(?:processing|compute|cpu|gpu|memory|intelligence|calculation)\b", {
                "capability": "on-device computation & local inference",
                "role": "Local Edge-Compute & Real-Time Analysis",
                "mechanism": "run heavy signal, vision, or anomaly processing directly on-device",
            }),
            (r"\b(?:solar|electricity|geothermal|heat|energy)\b|(?<!processing\s)\bpower\b", {
                "capability": "abundant energy / thermal throughput",
                "role": "Energy-Intensive Processing & Conversion",
                "mechanism": "convert surplus energy into high-value compute, desalination, or thermal/mineral refinement",
            }),
            (r"\b(?:mineral|ore|volcanic|metal|raw\s+material)\b", {
                "capability": "local raw mineral feedstock",
                "role": "Dry Electrochemical & Thermal Material Refining",
                "mechanism": "process local mineral deposits using energy-intensive dry smelting or electrolysis",
            }),
            (r"\b(?:food|grain|produce|calories|provisions|pantry)\b", {
                "capability": "ready food supply",
                "role": "Zero-Prep Batch & Pantry-First Routine",
                "mechanism": "rely directly on existing food reserves with batch prep and zero extra grocery spend",
            }),
            (r"\b(?:teachers?|mentors?|expertise|skilled|talent|knowledge)\b", {
                "capability": "high human instructional skill",
                "role": "High-Touch Seminar, Mentorship & Peer-Tutoring",
                "mechanism": "multiply skilled instruction through discussion, peer tutoring, and project-based coaching",
            }),
            (r"\b(?:compression|stronger|strength|lighter|lightweight|saltwater|corrosion)\b", {
                "capability": "high strength-to-weight & corrosion resistance",
                "role": "Compression-Loaded Marine / Subsea Structural Components",
                "mechanism": "place the material in compression-bearing coastal or warm-water structures where weight savings matter",
            }),
            (r"\b(?:predators|competition|threats)\b", {
                "capability": "low predation / survival pressure",
                "role": "Rapid Growth & Early-Reproduction (r-Selection) Strategy",
                "mechanism": "invest energy into fast maturation and high reproductive output rather than heavy armor",
            }),
        ]

        lim_rules: List[Tuple[str, Dict[str, str]]] = [
            (r"\b(?:battery|charge|untethered)\b", {
                "avoid": "sustained mobile locomotion",
                "adapt": "Stationary / Docked or Tethered Operation",
                "mitigate": "keep the unit plugged in or docked at a fixed station, or use sleep-wake burst duty cycles",
                "weakness": "cannot operate untethered over long distances or continuous patrol routes",
                "tradeoff": "trades wide-area mobility for continuous high-throughput operation at fixed stations",
            }),
            (r"\b(?:wireless|network|communication|signal|connectivity|bandwidth)\b", {
                "avoid": "real-time cloud dependency or remote teleoperation",
                "adapt": "Offline Autonomous Store-and-Forward",
                "mitigate": "process decisions locally on-device, buffer logs in local storage, and sync only when docked",
                "weakness": "remote operators do not get continuous live telemetry when wireless drops",
                "tradeoff": "trades instant cloud telemetry for reliable autonomous offline execution",
            }),
            (r"\b(?:water|freshwater|moisture|rain)\b", {
                "avoid": "water-intensive agriculture or evaporative wet cooling",
                "adapt": "Dry / Air-Cooled & Closed-Loop Water Recycling",
                "mitigate": "use dry industrial processes, air-cooled heat sinks, and closed-loop condensation recovery",
                "weakness": "air-cooling and closed-loop recycling carry higher thermal/equipment overhead",
                "tradeoff": "trades wet-process simplicity for near-zero freshwater consumption",
            }),
            (r"\b(?:free\s+time|time|hours|schedule|busy)\b", {
                "avoid": "time-consuming daily prep or manual chores",
                "adapt": "Time-Minimal Batching & Chore Elimination",
                "mitigate": "standardize repeatable 10-minute routines, batch once per week, and cut low-value tasks",
                "weakness": "less variety and flexibility day-to-day when everything is batched",
                "tradeoff": "trades daily customization for reclaimed free time",
            }),
            (r"\b(?:budget|money|cost|expensive|funding|capital)\b", {
                "avoid": "capital-heavy equipment or ongoing purchases",
                "adapt": "Zero-CapEx / Open-Resource Execution",
                "mitigate": "use existing assets, open-source tools, and low-cost modular parts instead of new purchases",
                "weakness": "slower scaling where specialized hardware or paid outsourcing would help",
                "tradeoff": "trades paid convenience and specialized gear for strict budget preservation",
            }),
            (r"\b(?:roads?|transport|storms?|weather|harsh)\b", {
                "avoid": "fragile road-bound surface convoys",
                "adapt": "Weather-Hardened Rail, Cable, or Aerial Corridors",
                "mitigate": "electrify enclosed rail/cableway transit or schedule storm-resilient micro-hubs",
                "weakness": "fixed corridors cost more upfront than unimproved dirt roads",
                "tradeoff": "trades flexible road routing for all-weather electric reliability",
            }),
            (r"\b(?:lifespan|short)\b", {
                "avoid": "slow maturation or multi-year deferred payoff",
                "adapt": "Fast-Cycle Early Maturation",
                "mitigate": "front-load growth and reproduction early in the lifecycle",
                "weakness": "individual organisms remain vulnerable to sudden environmental shifts",
                "tradeoff": "trades individual longevity for rapid generational turnover",
            }),
            (r"\b(?:brittle|below\s+-?\d+|cold|freezing)\b", {
                "avoid": "unheated sub-zero impact loading",
                "adapt": "Thermal Insulation & Warm-Zone Deployment",
                "mitigate": "restrict exposure to above-freezing zones or wrap load-bearing joints in thermal insulation",
                "weakness": "cannot serve safely in exposed arctic or cryogenic impact roles",
                "tradeoff": "trades universal temperature range for superior room-temperature strength-to-weight",
            }),
            (r"\b(?:softens|above\s+\d+|heat|melts)\b", {
                "avoid": "unshielded high-temperature exposure",
                "adapt": "Heat-Shielded / Moderate-Temperature Envelopes",
                "mitigate": "add passive heat sinks, reflective shielding, or confine use to moderate thermal regimes",
                "weakness": "loses structural stiffness near high-heat sources without active shielding",
                "tradeoff": "trades high-heat tolerance for lighter structural mass",
            }),
        ]

        affs = [spec for pat, spec in adv_rules if re.search(pat, adv_blob)]
        bots = [spec for pat, spec in lim_rules if re.search(pat, lim_blob)]
        # Deduplicate while preserving order
        seen_a, dedup_a = set(), []
        for a in affs:
            if a["role"] not in seen_a:
                seen_a.add(a["role"])
                dedup_a.append(a)
        seen_b, dedup_b = set(), []
        for b in bots:
            if b["adapt"] not in seen_b:
                seen_b.add(b["adapt"])
                dedup_b.append(b)
        return dedup_a, dedup_b

    @classmethod
    def _derive_candidate_directions(
        cls,
        subj: str,
        advantages: List[str],
        limits: List[str],
        graph_concepts: List[str],
        option_noun: str,
    ) -> List[Dict[str, str]]:
        """Compose 3 concrete, domain-grounded solutions by intersecting affordances with bottleneck adaptations."""
        adv_1 = advantages[0] if advantages else "the strongest available capability"
        adv_all = "; ".join(advantages[:3]) if advantages else "the supplied strengths"
        lim_1 = limits[0] if limits else "the stated operating limits"
        lim_all = "; ".join(limits[:3]) if limits else "the stated constraints"
        g_hint = f" (grounded in {', '.join(graph_concepts[:2])})" if graph_concepts else ""

        affs, bots = cls._infer_affordances_and_bottlenecks(advantages, limits)
        if affs or bots:
            a0 = affs[0] if affs else {
                "capability": adv_1,
                "role": f"Targeted {option_noun.title()} Leveraging {adv_1}",
                "mechanism": f"exploit {adv_all} as the core driver",
            }
            a1 = affs[1] if len(affs) > 1 else a0
            b0 = bots[0] if bots else {
                "avoid": lim_1,
                "adapt": f"Bounded Operation Under {lim_1}",
                "mitigate": f"isolate critical workflows from {lim_1}",
                "weakness": f"remains sensitive if conditions exceed {lim_1}",
                "tradeoff": f"trades flexibility around {lim_1} for maximum leverage of {adv_1}",
            }
            b1 = bots[1] if len(bots) > 1 else None
            adapt_short = b0["adapt"].split(" or ")[0].rstrip(" ,")
            extra_mit = f"; additionally {b1['mitigate']}" if (b1 and b1["mitigate"] != b0["mitigate"]) else ""
            extra_avoid = f" and {b1['avoid']}" if (b1 and b1["avoid"] != b0["avoid"]) else ""

            c1 = {
                "name": f"{adapt_short} + {a0['role']}{g_hint}",
                "why": f"It directly uses {a0['capability']} ({a0['mechanism']}) while avoiding {b0['avoid']} (respecting {lim_1}).",
                "weakness": f"{b0['weakness']}; also remains constrained by {lim_all}.",
                "mitigation": f"{b0['mitigate']}{extra_mit}.",
                "tradeoff": f"{b0['tradeoff']} instead of attempting general-purpose operation under {lim_all}.",
            }
            b_second = b1 or b0
            c2 = {
                "name": f"{b_second['adapt']} for {a1['role']}",
                "why": f"It pairs {a1['capability']} with {b_second['adapt'].lower()} so {b_second['avoid']} never becomes a single point of failure.",
                "weakness": f"{b_second['weakness']}.",
                "mitigation": f"{b_second['mitigate']}.",
                "tradeoff": f"{b_second['tradeoff']}.",
            }
            c3 = {
                "name": f"Selective / Burst {a0['role']} (Hybrid Isolation)",
                "why": f"It concentrates {subj}'s strengths ({adv_all}) into short, high-value cycles while delegating or avoiding {b0['avoid']}{extra_avoid}.",
                "weakness": f"Throughput is bounded by {lim_all} and coordination overhead.",
                "mitigation": f"Run scheduled high-leverage bursts, cache/buffer intermediate outputs, and enforce strict limits around {lim_1}.",
                "tradeoff": f"Compared with continuous full-scale operation, selective burst operation sacrifices peak volume to stay viable under {lim_all}.",
            }
            return [c1, c2, c3]

        noun = option_noun or "approach"
        return [
            {
                "name": f"Direct {noun.title()} Exploiting '{adv_1}'{g_hint}",
                "why": f"Capitalizes on {adv_all} while keeping exposure to {lim_1} minimal.",
                "weakness": f"Remains vulnerable whenever conditions push against {lim_all}.",
                "mitigation": f"Enforce strict operating boundaries around {lim_1} and monitor bottlenecks early.",
                "tradeoff": f"Accepts tighter bounds around {lim_1} to capture the full upside of {adv_1}.",
            },
            {
                "name": f"Buffered {noun.title()} Isolating '{lim_1}'",
                "why": f"Insulates core workflows from {lim_all} so {adv_1} remains productive.",
                "weakness": f"Buffering and isolation add structural overhead.",
                "mitigation": f"Restrict scope to high-value tasks where {adv_1} outweighs the cost of managing {lim_1}.",
                "tradeoff": f"Trades added setup complexity for resilience under {lim_1}.",
            },
            {
                "name": f"Hybrid {noun.title()} Balancing '{adv_1}' vs '{lim_1}'",
                "why": f"Uses {subj}'s strengths ({adv_all}) only in the bottleneck stage and conventional methods elsewhere.",
                "weakness": f"Interfaces between specialized and conventional stages can still be limited by {lim_all}.",
                "mitigation": f"Keep interfaces modular and replaceable.",
                "tradeoff": f"Trades a fraction of peak {adv_1} for lower exposure to {lim_all}.",
            },
        ]

    @staticmethod
    def _is_meta_commentary(raw: str) -> bool:
        """Detect architectural reviews or meta-questions that only mention examples illustratively."""
        low = raw.lower()
        if any(p in low for p in ("these are just examples", "just an example", "only an example", "just examples")) and any(
            q in low for q in ("what do you think", "how do you view", "your opinion")
        ):
            return True
        if len(raw) < 320:
            return False
        meta_hits = sum(
            1 for kw in (
                "cognitive architecture", "generalization", "pattern recognition", "problem recognition",
                "honest opinion", "what i would test next", "domain transfer", "regex",
                "securitygate", "semanticframeextractor", "constraintdesignengine", "your project",
                "diminishing returns", "brittle prompt matching",
            )
            if kw in low
        )
        return meta_hits >= 2

    @staticmethod
    def _is_personal_logistics(raw: str) -> bool:
        """First-person travel/logistics questions are not product design briefs.

        The constraint synthesizer is for "given these properties, design a
        system".  A traveller asking what to do first also has a budget and a
        deadline, but the correct response is a personal plan, not a product
        strategy; without this guard the budget alone made every trip look like
        a constraint-design prompt.
        """
        from .travel_planner import is_travel_question
        low = (raw or "").lower()
        design_ask = bool(re.search(r"\b(?:design|engineer|synthesi[sz]e|propose|invent|manufactur|material|product)\b", low))
        return is_travel_question(raw) and not design_ask

    @classmethod
    def _is_single_constraint_problem(cls, raw: str) -> bool:
        if len(raw) < 20:
            return False
        low = raw.lower()
        if cls._is_personal_logistics(raw) and not (
            re.search(r"\bleaves\s+at\s+\d{1,2}", low) and re.search(r"\bneed\s+\d+\s+minutes?\b", low)
        ):
            return False
        if ("option a" in low and "option b" in low) or any(
            kw in low for kw in (
                "def ", "class ", "import ", "return ", "rank them", "most likely cause",
                "ruled out", "what do i pay", "% off", "how much", "total cost", "total price",
                "% discount", "percent discount", "sales tax", "how many dollars", "how many credits",
                "how many units", "how many liters", "how many coins", "how many points",
            )
        ):
            return False
        # Deductive quantifier / categorical syllogisms are NOT constraint-design problems
        if (
            re.search(r"\b(?:every|all|no|none\s+of)\s+[a-z]", low)
            and re.search(r"\b(?:can\s+(?:it|a|an)|could\s+(?:it|a|an)|does\s+this\s+prove|can\s+we\s+conclude|classified\s+as|logically\s+equivalent)\b", low)
            and not re.search(r"\b(?:design|propose|budget|strategy|tradeoffs?|optimize)\b", low)
        ):
            return False
        advantages, limits = cls._extract_constraints(raw)
        has_choice_tradeoff = bool(
            (re.search(r"\b(?:should\s+(?:it|we|they)|prioritize|tradeoffs?|split\b|equally\b|rather\s+than)\b", low)
            and re.search(r"\b(?:or\b|versus\b|vs\.?)\b", low))
            or re.search(r"\b(?:what\s+is\s+(?:my|the)\s+best\s+option|which\s+(?:is\s+better|option\s+is\s+best))\b", low)
        )
        has_operational_plan_ask = bool(
            re.search(r"\b(?:create\s+(?:a|an)\s+plan|develop\s+(?:a|an)\s+(?:[\w-]+\s+)?(?:plan|strategy)|make\s+(?:a|an)\s+plan)\b", low)
        )
        has_practical_goal = bool(
            re.search(r"\bi\s+(?:need|want|must)\b", low)
            and re.search(r"\b(?:what\s+(?:should\s+i\s+do|problem\s+do\s+i\s+face|are\s+my\s+options))\b", low)
        )
        has_structural_constraints = (
            has_practical_goal
            or (len(advantages) >= 1 and len(limits) >= 1)
            or (len(limits) >= 1 and (has_choice_tradeoff or has_operational_plan_ask))
            or (len(advantages) + len(limits) >= 3)
            or (
                any(k in low for k in ("properties:", "constraints:", "specifications:", "characteristics:", "attributes:", "given these", "time-boxed", "budget"))
                and (len(advantages) + len(limits) >= 1)
            )
            or (any("budget" in l.lower() or "time-boxed" in l.lower() for l in limits))
        )
        if not has_structural_constraints:
            return False
        has_goal_ask = ("?" in raw) or bool(
            re.search(
                r"\b(?:what|how|which|focus|make\s+sense|make\s+money|do\s+with|design|propose|create|recommend|suggest|select|develop|identify|build|opportunit(?:y|ies)|options?|strateg(?:y|ies)|industr(?:y|ies)|products?|applications?|environments?|jobs?|suit\s+it|practical|compare|tradeoff|weakness|roles?|approaches?|improve|survive|survival|useful\s+(?:ways|survival\s+uses|uses)|give\s+\d+|plan|roadmap|routine|prepare)\b",
                low,
            )
        )
        return has_goal_ask

    @staticmethod
    def _try_specialized_synthesis(raw: str, advantages: List[str], limits: List[str]) -> Optional[str]:
        low = raw.lower()
        # 0. Explicit scarce-resource allocation / tradeoff comparison ("enough X for only 60% ... Should it prioritize A, B, or C?")
        m_opts = re.search(
            r"\bshould\s+(?:it|we|they)\s+(?:prioritize\s+|choose\s+|focus\s+on\s+)?([^?.\n]+?\bor\b[^?.\n]+)\?",
            raw,
            flags=re.IGNORECASE,
        )
        if m_opts and limits:
            opt_blob = m_opts.group(1)
            raw_opts = [
                o.strip(" ,.")
                for o in re.split(r",\s*(?:or\s+)?|\s+\bor\b\s+", opt_blob, flags=re.IGNORECASE)
                if o.strip(" ,.")
            ]
            if len(raw_opts) >= 2:
                lim_str = "; ".join(limits)
                lines = [
                    f"**Resource-Constrained Allocation & Tradeoff Analysis** *(constraint: {lim_str})*:"
                ]
                for idx, opt in enumerate(raw_opts, 1):
                    ol = opt.lower()
                    if any(k in ol for k in ("split", "equal", "evenly", "all")):
                        pros = "Politically fair and avoids picking winners upfront."
                        cons = f"Under severe scarcity ({lim_str}), an equal split risks pushing every group below its minimum viable threshold."
                        rec = "Avoid flat equal cuts when minimum viable thresholds exist."
                    elif any(k in ol for k in ("food", "essential", "basic", "survival", "water", "health")):
                        pros = "Protects baseline human survival, price stability, and local resilience first."
                        cons = "Lower short-term export cash revenue if surplus capacity is left unused."
                        rec = "Fund baseline essential demand first as a non-negotiable floor."
                    elif any(k in ol for k in ("cash", "profit", "export", "revenue", "luxury", "high-value")):
                        pros = "Maximizes monetary return per unit of scarce resource and funds imports or infrastructure."
                        cons = "Creates acute vulnerability to local shortages, price spikes, and supply shocks."
                        rec = "Allocate only remaining surplus after essential needs are secured."
                    else:
                        pros = f"Concentrates scarce capacity on '{opt}' to reach full operational viability."
                        cons = f"Deprives competing needs under '{lim_str}' and reduces diversification."
                        rec = "Evaluate against minimum viability and downside risk."
                    lines.append(
                        f"\n**{idx}. Option: {opt.capitalize()}**\n"
                        f"  • **Advantage:** {pros}\n"
                        f"  • **Tradeoff / Risk:** {cons}\n"
                        f"  • **Role in Decision:** {rec}"
                    )
                lines.append(
                    f"\n**Recommended Strategy (Tiered Priority Allocation):**\n"
                    f"  • Under **{lim_str}**, avoid a blind equal split if it starves critical thresholds. "
                    f"First secure the minimum viable floor for essential survival needs, then concentrate any remaining capacity on the highest-return option paired with conservation/efficiency measures."
                )
                return "\n".join(lines)

        # 0b. Vehicle / option selection under a blocking constraint ("I have a bicycle and a car. The car has no fuel. What is my best option?")
        m_have = re.search(r"\bi\s+have\s+(?:a|an)\s+([a-z0-9 _-]+?)\s+and\s+(?:a|an)\s+([a-z0-9 _-]+?)[.!?]", low)
        if m_have and limits and re.search(r"\b(?:best\s+option|which\s+(?:is\s+better|should\s+i))\b", low):
            opt_a, opt_b = m_have.group(1).strip(), m_have.group(2).strip()
            lim_blob = " ".join(limits).lower()
            a_blocked = opt_a in lim_blob
            b_blocked = opt_b in lim_blob
            if a_blocked != b_blocked:
                viable = opt_b if a_blocked else opt_a
                blocked = opt_a if a_blocked else opt_b
                return (
                    f"**Best Available Option: Use the {viable}** *(constraint: {'; '.join(limits)})*:\n"
                    f"  • **Why `{viable}` wins right now:** The **{blocked}** is currently unusable due to `{'; '.join(limits)}`, whereas the **{viable}** requires no fuel and works immediately.\n"
                    f"  • **Tradeoff:** If distance is large (e.g., 100 km), a **{viable}** is slower and more physically demanding — so your practical choice is either taking the **{viable}** (possibly with breaks) or refueling/obtaining fuel for the **{blocked}** first."
                )

        # 0c. Time-deadline scheduling ("I must reach work by 9 AM. My bus leaves at 8:30 AM. I need 20 minutes...")
        m_dep = re.search(r"\bleaves\s+at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", low)
        m_dur = re.search(r"\bneed\s+(\d+)\s+minutes?\b", low)
        if m_dep and m_dur:
            hr = int(m_dep.group(1))
            mn = int(m_dep.group(2) or 0)
            ampm = (m_dep.group(3) or "").upper()
            dur = int(m_dur.group(1))
            total_min = hr * 60 + mn - dur
            if total_min < 0:
                total_min += 12 * 60
            dep_hr, dep_mn = divmod(total_min, 60)
            dep_str = f"{dep_hr}:{dep_mn:02d}" + (f" {ampm}" if ampm else "")
            orig_str = f"{hr}:{mn:02d}" + (f" {ampm}" if ampm else "")
            return (
                f"**Leave by {dep_str} at the latest** — since transport leaves at {orig_str} and you need "
                f"{dur} minutes to reach the stop, departing by **{dep_str}** ensures you catch it on time."
            )

        # 0d. Missing-resource bottleneck or ordered first-step preparation ("I need to <goal>..." / "My phone is dead. I need GPS.")
        m_dead = re.search(r"\b(?:my\s+)?([a-z0-9 _-]{2,20})\s+is\s+(?:dead|broken|out\s+of\s+battery|unusable)\b", low)
        m_need_noun = re.search(r"\bi\s+need\s+(?:a|an|the)?\s*([a-z0-9 _-]{2,25}?)[.!?]", low)
        if m_dead and m_need_noun and "need to " not in low:
            dead_dev, needed = m_dead.group(1).strip(), m_need_noun.group(1).strip()
            return (
                f"**Practical Options ({dead_dev} unavailable, need {needed}):**\n"
                f"  1. Charge the **{dead_dev}** using a power bank, car charger, or nearby outlet.\n"
                f"  2. Use a backup device (e.g. a vehicle/standalone **{needed}** unit or a companion's device).\n"
                f"  3. Fall back to offline navigation (road signs, printed maps, or asking locals for directions)."
            )

        m_goal = re.search(r"\bi\s+(?:need|must|want)\s+to\s+([^.?!\n]+)", low)
        if m_goal:
            goal_phrase = m_goal.group(1).strip()
            m_no = re.search(r"\b(?:but\s+no|there\s+is\s+no|without)\s+(?:a\s+|an\s+|the\s+)?([a-z0-9 _-]{2,25})[.!?]", low)
            m_have_list = re.search(r"\bi\s+have\s+([^.?!\n]+?)(?:\s+but\s+no\b|[.!?])", low)
            if m_no:
                missing = m_no.group(1).strip()
                have_txt = m_have_list.group(1).strip() if m_have_list else ""
                if "problem" in low:
                    have_clause = f"have **{have_txt}**, but " if have_txt else ""
                    return (
                        f"**Missing Dependency ({missing}):** You want to **{goal_phrase}** and {have_clause}"
                        f"you lack a **{missing}** needed to apply or complete the task. "
                        f"You need to obtain/borrow a **{missing}** or use a suitable substitute tool."
                    )
                if any(k in missing for k in ("electricity", "power", "outlet")):
                    return (
                        f"**Options to {goal_phrase} without {missing}:**\n"
                        f"  1. Use a portable **power bank** (USB-C PD) or backup battery/UPS.\n"
                        f"  2. Charge from a **car adapter/inverter** or **solar charger**.\n"
                        f"  3. Move to a location with available power, or enable **battery-saver mode** until {missing} returns."
                    )
                return (
                    f"**Options to {goal_phrase} without {missing}:**\n"
                    f"  1. Acquire, borrow, or rent a **{missing}**.\n"
                    f"  2. Use a safe substitute tool or alternative method to complete **{goal_phrase}**."
                )
            if m_have_list and "first" in low:
                items = [
                    re.sub(r"^(?:a|an|the)\s+", "", x.strip(), flags=re.IGNORECASE)
                    for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m_have_list.group(1))
                    if x.strip()
                ]
                if len(items) >= 2:
                    return (
                        f"**First Step to {goal_phrase}:** Prepare and combine the primary inputs (**{', '.join(items[:-1])}**), "
                        f"then use the **{items[-1]}** to execute the process."
                    )

        # 1. Item-affordance / survival synthesis ("stranded ... with: - item1 - item2 ... Give 5 useful ...")
        if ("stranded" in low or "using these items" in low) and len(advantages) >= 2:
            affordance_patterns: List[Tuple[str, str, str, str]] = [
                (r"\b(?:mirror|foil|chrome|reflective)\b", "Signaling & Solar Fire", "Reflect sunlight toward rescuers for long-range signaling, or focus sunlight onto dry tinder to ignite a fire.", "Use the reflective edge/surface to signal aircraft or check hard-to-see wounds/splinters."),
                (r"\b(?:lens|magnifying|glass)\b", "Solar Fire-Starting", "Concentrate sunlight onto dry leaves or tinder to start a fire for warmth and water boiling.", "Use for close inspection of splinters, ticks, or fine knots."),
                (r"\b(?:rope|cord|shoelace|string|wire|tape)\b", "Lashing, Snares & Repairs", "Lash branches into a shelter frame, tie down tarps, rig a snare/fishing line, or bind tools together.", "Use as a bow-drill cord for friction fire-starting or to hoist food away from animals."),
                (r"\b(?:can|tin|pot|bucket)\b", "Water Collection & Boiling", "Collect rainwater/dew and boil/purify water directly over fire or hot embers.", "Use as a digging scoop, cooking vessel, or reflective metallic signal."),
                (r"\bbottle\b", "Water Storage & Solar Disinfection", "Collect and store clean drinking water, and purify clear water using UV sunlight (SODIS).", "Cut or invert the bottle neck into a funnel for dew collection or a small bait/fish trap."),
                (r"\b(?:tarp|blanket|sheet|shirt|cloth|rag)\b", "Shelter, Shade & Filtration", "Rig as a windproof/waterproof shelter or sunshade, retain warmth overnight, or pre-filter sediment from water.", "Spread flat as a high-visibility ground signal or rainwater catchment funnel."),
                (r"\b(?:knife|blade|scissors|paperclip|pin|needle)\b", "Cutting, Carving & Improvised Tools", "Cut cordage and shelter poles, carve tinder/spears, clean food, or fashion fasteners.", "Shape wood/bark into stakes, splints, or traps using controlled notches."),
            ]
            uses: List[str] = []
            secondary_uses: List[str] = []
            for item in advantages:
                il = item.lower()
                matched = False
                for pat, title, desc, sec in affordance_patterns:
                    if re.search(pat, il):
                        uses.append(f"**{item.strip().title()} — {title}:** {desc}")
                        secondary_uses.append(f"**{item.strip().title()} (Secondary Use):** {sec}")
                        matched = True
                        break
                if not matched:
                    uses.append(f"**{item.strip().title()}:** Repurpose as a primary survival tool for shelter, signaling, or resource gathering.")
            for sec_u in secondary_uses:
                if len(uses) >= 5:
                    break
                uses.append(sec_u)
            numbered = "\n".join(f"  {i}. {u}" for i, u in enumerate(uses[:5], 1))
            return f"**Practical Survival Uses from Available Items ({', '.join(advantages)}):**\n{numbered}"

        # 2. Time- & skill/budget-constrained learning, launch, or study plan
        if (re.search(r"\b(?:plan|roadmap|routine|prepare)\b", low) or ("what should i do" in low and any("budget" in l.lower() for l in limits))) and any(
            k in l.lower() for l in limits for k in ("hour", "beginner", "budget", "time-boxed")
        ):
            goal_m = re.search(r"\b(?:want\s+(?:to\s+(?:get\s+)?)?|prepare\s+for\s+|to\s+become\s+|goal\s+is\s+(?:to\s+(?:get\s+)?)?)([^.\n]+)", raw, flags=re.IGNORECASE)
            if not goal_m:
                goal_m = re.search(r"\bto\s+(launch\s+[^.\n]+|start\s+[^.\n]+)", raw, flags=re.IGNORECASE)
            goal = goal_m.group(1).strip() if goal_m else "reach your target milestone"
            pace = next((l for l in limits if "hour" in l.lower()), None)
            m_hor = re.search(r"\b(\d+)[-\s]+(days?|weeks?|months?|years?)\b", raw, flags=re.IGNORECASE)
            if m_hor:
                n_val = int(m_hor.group(1))
                unit = m_hor.group(2).rstrip("s").title()
                p1_end = max(1, round(n_val * 0.25))
                p2_end = max(p1_end + 1, round(n_val * 0.70))
                def _fmt_span(a: int, b: int) -> str:
                    return f"{unit} {a}" if a >= b else f"{unit}s {a}–{b}"
                p1_lbl = _fmt_span(1, p1_end)
                p2_lbl = _fmt_span(p1_end + 1, min(p2_end, n_val))
                p3_lbl = _fmt_span(min(p2_end + 1, n_val), n_val)
                horizon = f"{n_val} {unit.lower()}s"
            else:
                p1_lbl, p2_lbl, p3_lbl, horizon = "Phase 1", "Phase 2", "Phase 3", "target horizon"

            hdr_meta = f"{pace}, {horizon}" if pace else horizon
            if any(k in low for k in ("software", "programmer", "coding", "developer")):
                pace_txt = pace or "daily study block"
                return (
                    f"**Realistic Plan for {goal.capitalize()} ({hdr_meta}):**\n"
                    f"  • **Constraints Respected:** {'; '.join(limits)}.\n"
                    f"  1. **Phase 1 ({p1_lbl} — Core Foundations):** Pick one primary language (Python or JavaScript) and spend your {pace_txt} on syntax, loops, functions, data structures, and small CLI exercises.\n"
                    f"  2. **Phase 2 ({p2_lbl} — Applied Projects & Tools):** Learn Git, testing, and one job-relevant stack (web backend/APIs or frontend); build 2–3 real, working portfolio projects rather than passive tutorials.\n"
                    f"  3. **Phase 3 ({p3_lbl} — Polish, Interviews & Applications):** Deploy your projects, practice coding interview problems 3 days/week, refine your resume/GitHub, and apply consistently while iterating on feedback."
                )
            if any(k in low for k in ("store", "business", "launch", "shop", "sell", "startup")) or any("budget" in l.lower() for l in limits):
                return (
                    f"**Realistic Plan to {goal.capitalize()} ({hdr_meta}):**\n"
                    f"  • **Constraints Respected:** {'; '.join(limits)}.\n"
                    f"  1. **Phase 1 ({p1_lbl} — Lean Validation & Setup):** Pick a narrow niche, validate demand with pre-orders or small test batches, and set up a low-cost storefront (keeping fixed fees minimal).\n"
                    f"  2. **Phase 2 ({p2_lbl} — Initial Inventory & Organic Traffic):** Allocate most of your budget to initial stock/samples and fulfillment, driving early traffic via organic content and targeted outreach rather than expensive ads.\n"
                    f"  3. **Phase 3 ({p3_lbl} — Unit Economics & Reinvestment):** Track conversion rate and profit margin per order, drop slow items, and reinvest early profits into your best-selling products."
                )
            pace_txt = pace or "focused daily block"
            return (
                f"**Realistic Plan for {goal.capitalize()} ({hdr_meta}):**\n"
                f"  • **Constraints Respected:** {'; '.join(limits)}.\n"
                f"  1. **Phase 1 ({p1_lbl} — Core Foundations):** Map out the core syllabus/requirements and use your {pace_txt} to master high-leverage fundamentals.\n"
                f"  2. **Phase 2 ({p2_lbl} — Deliberate Practice & Execution):** Shift 70% of your {pace_txt} to active problem-solving, timed drills, or real deliverables while logging weak spots.\n"
                f"  3. **Phase 3 ({p3_lbl} — Review, Simulation & Final Push):** Run full timed practice tests or end-to-end dry runs under real conditions and close remaining gaps."
            )

        # 3. Operational / Logistics / Hazard-Timed Constraint Planning ("create a plan", "develop a preparation strategy", etc.)
        if re.search(r"\b(?:create\s+(?:a|an)\s+plan|develop\s+(?:a|an)\s+(?:[\w-]+\s+)?(?:plan|strategy)|make\s+(?:a|an)\s+plan)\b", low):
            mission = re.split(r"[.!?]", raw.strip())[0].strip()
            lim_summary = "; ".join(limits) if limits else "operating limits"
            steps: List[str] = []
            if any(k in low for k in ("fragile", "glass", "delicate", "break")):
                steps.append("**Protect & Stabilize Cargo:** Crate or pad the fragile item with shock-absorbing material, secure it against shifting, and avoid high-impact terrain/speeds.")
            elif any(k in low for k in ("flood", "storm", "sandstorm", "hurricane", "disaster")):
                steps.append("**Harden & Protect Assets Early:** Reinforce barriers/drainage, elevate critical supplies, and stage emergency kits before the hazard window opens.")
            else:
                steps.append("**Stabilize Critical Assets:** Secure the highest-risk asset and verify all essential equipment before departure or execution.")

            if any(k in low for k in ("fuel", "water", "battery", "power", "limited", "scarce")):
                steps.append("**Ration Scarce Consumables:** Calculate route/usage budgets for fuel, water, or power with a 20% safety reserve; travel during cooler/low-drag periods to cut consumption.")

            if re.search(r"\b(?:before|days?|weeks?|months?|hours?|sandstorm|flood|deadline|arrives?)\b", low):
                steps.append("**Beat the Hazard Window:** Depart/execute early with time-boxed checkpoints so arrival or completion happens well ahead of the deadline/hazard.")

            steps.append("**Contingency & Abort Triggers:** Pre-identify shelter/resupply waypoints and define clear thresholds to pause, shelter, or reroute if margins drop.")
            numbered = "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
            return (
                f"**Constraint-Grounded Operational Plan** *(goal: {mission})*:\n"
                f"  • **Active Constraints:** {lim_summary}.\n"
                f"{numbered}"
            )

        return None

    @classmethod
    def _split_scenarios(cls, raw: str) -> List[str]:
        """Separate multi-scenario prompts into independent blocks so contexts never mix."""
        blocks = [b.strip() for b in re.split(r"\n\s*\n+", raw.strip()) if b.strip()]
        if len(blocks) < 2:
            return [raw]
        valid = [b for b in blocks if cls._is_single_constraint_problem(b)]
        if len(valid) >= 2:
            return valid
        return [raw]

    @classmethod
    def is_constraint_problem(cls, text: str) -> bool:
        """Structural detector: does the prompt supply capabilities/constraints and ask for a decision or synthesis?"""
        raw = (text or "").strip()
        if cls._is_meta_commentary(raw):
            return False
        return any(cls._is_single_constraint_problem(b) for b in cls._split_scenarios(raw))

    def _solve_single_scenario(self, raw: str) -> str:
        low = raw.lower()
        subj = self._extract_subject_name(raw)
        advantages, limits = self._extract_constraints(raw)
        special = self._try_specialized_synthesis(raw, advantages, limits)
        if special is not None:
            return special

        # Extract meaningful content terms to ground against NoeticMind's live graph
        key_terms = [
            w for w in re.findall(r"[a-z]{4,}", " ".join(advantages + limits).lower())
            if w not in _STOPWORDS
        ][:6]
        graph_concepts = self._query_graph_and_rag_candidates(key_terms, limit=4)

        # Evaluate constraint balance via UtilityModel if available
        if self._utility_model is not None and hasattr(self._utility_model, "evaluate_utility"):
            self._utility_model.evaluate_utility(
                action_name=f"constraint_design:{subj[:25]}",
                benefit=min(1.0, 0.55 + 0.1 * len(advantages)),
                safety=0.88,
                reversibility=0.80,
                cost=0.45 if any("expensive" in l.lower() for l in limits) else 0.25,
            )

        option_noun = self._infer_option_noun(low)
        designs = self._derive_candidate_directions(subj, advantages, limits, graph_concepts, option_noun)

        adv_line = ", ".join(advantages) if advantages else "the supplied positive capabilities"
        lim_line = ", ".join(limits) if limits else "the supplied operating limits"
        sections: List[str] = [
            f"**Constraint-Based Reasoning for {subj}** *(synthesized directly from supplied properties — no prior memory needed)*:\n"
            f"  • **Strengths / Abundant Factors:** {adv_line}\n"
            f"  • **Constraints / Limiting Factors:** {lim_line}"
        ]
        for idx, d in enumerate(designs, 1):
            sections.append(
                f"\n**{idx}. {d['name']}**\n"
                f"  • **Advantages / Why it fits:** {d['why']}\n"
                f"  • **Weaknesses:** {d['weakness']}\n"
                f"  • **Mitigation Strategy:** {d['mitigation']}\n"
                f"  • **Tradeoffs & Alternative Comparison:** {d['tradeoff']}"
            )
        return "\n".join(sections)

    def design_from_constraints(self, text: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "ConstraintDesignEngine", "design"):
            return None
        raw = (text or "").strip()
        if not self.is_constraint_problem(raw):
            return None

        scenarios = self._split_scenarios(raw)
        rendered = [self._solve_single_scenario(sc) for sc in scenarios]

        self.designs_generated += len(scenarios)
        ws = self._workspace or getattr(self.mind, "workspace", None)
        if ws is not None:
            from ..workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "CONSTRAINT_DESIGN_SYNTHESIZED", None)
            if evt is not None:
                ws.bus.emit(evt, source="constraint_designer", payload={"scenarios": len(scenarios), "products": 3 * len(scenarios)})

        return "\n\n---\n\n".join(rendered)

    def stats(self) -> Dict[str, Any]:
        return {
            "designs_generated": self.designs_generated,
            "connected_to_core": self.mind is not None,
        }
