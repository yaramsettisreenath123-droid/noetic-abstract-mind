"""
Continuous World State Model, Source-Aware Epistemic Records,
Confidence-Gated Retrieval-Before-Reasoning Pipeline & Optional Internet Retriever.

Implements:
1. Source-aware records (source, date, confidence, last_verification)
2. Explicit separation of FACT, INFERENCE, and SPECULATION
3. Continuous WorldState (Weather, Economy, News, User Profile, Local Devices, Learned Concepts)
4. Retrieval-Before-Reasoning: Question -> Memory -> (Optional Internet) -> Graph/World Update -> Reasoning -> Answer
5. Calibrated Uncertainty & Anti-Hallucination Guard
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
import re
import socket
import platform
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from .core import NoeticMind


@dataclass
class EpistemicRecord:
    claim: str
    epistemic_type: str  # "FACT" | "INFERENCE" | "SPECULATION"
    source: str
    date: str
    confidence: float
    last_verification: str
    domain: str = "general"
    claim_id: str = ""
    evidence_id: str = ""
    supports_claim: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpistemicRecord":
        return cls(**data)

    def format_line(self) -> str:
        pct = int(round(self.confidence * 100))
        return (
            f"**{self.epistemic_type}:** {self.claim} "
            f"*(source: {self.source}, date: {self.date}, source confidence: {pct}%, "
            f"stance: {'supports' if self.supports_claim else 'challenges'}, verified: {self.last_verification})*"
        )


class WorldStateModel:
    """Persistent continuous world model updated by local and online facts."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        now_date = datetime.now().strftime("%Y-%m-%d")
        self.weather: Dict[str, Dict[str, Any]] = {}
        self.economy: Dict[str, Dict[str, Any]] = {}
        self.news: List[Dict[str, Any]] = []
        self.user_profile: Dict[str, Any] = {"name": mind.name, "last_active": now_date}
        self.local_devices: Dict[str, Any] = {
            "host": socket.gethostname(),
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
        }
        self.learned_concepts: Dict[str, EpistemicRecord] = {}
        self.epistemic_log: List[EpistemicRecord] = []
        self.beliefs: Dict[str, Dict[str, Any]] = {}
        self.last_claim_id: Optional[str] = None

    def record_claim(
        self,
        claim: str,
        epistemic_type: str,
        source: str,
        confidence: float,
        category: str = "learned_concepts",
        key: Optional[str] = None,
        domain: str = "world_knowledge",
        date_str: Optional[str] = None,
        supports: bool = True,
        belief_key: Optional[str] = None,
    ) -> EpistemicRecord:
        now_dt = datetime.now(timezone.utc)
        today = date_str or now_dt.strftime("%Y-%m-%d")
        verified_ts = now_dt.strftime("%Y-%m-%d %H:%M UTC")
        conf = max(0.05, min(0.99, round(float(confidence), 2)))
        etype = epistemic_type.upper()
        if etype not in ("FACT", "INFERENCE", "SPECULATION"):
            etype = "INFERENCE"

        clean_claim = claim.strip()
        normalized_claim = " ".join(re.findall(r"[a-z0-9]+", clean_claim.lower()))
        identity = belief_key.strip().lower() if belief_key else normalized_claim
        claim_id = identity if identity in self.beliefs else "claim_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
        evidence_identity = f"{claim_id}|{source.strip().lower()}|{today}|{int(supports)}"
        evidence_id = "evidence_" + hashlib.sha256(evidence_identity.encode("utf-8")).hexdigest()[:20]

        current_belief = self.beliefs.get(claim_id)
        if current_belief and evidence_id in current_belief.get("evidence_ids", []):
            for existing in reversed(self.epistemic_log):
                if existing.evidence_id == evidence_id:
                    return existing

        rec = EpistemicRecord(
            claim=clean_claim,
            epistemic_type=etype,
            source=source,
            date=today,
            confidence=conf,
            last_verification=verified_ts,
            domain=domain,
            claim_id=claim_id,
            evidence_id=evidence_id,
            supports_claim=bool(supports),
        )
        if current_belief and evidence_id in current_belief.get("evidence_ids", []):
            return rec
        if getattr(self.mind, "governance", None) is not None and (
            current_belief is not None or self.mind.governance.is_protected(claim_id)
        ):
            allowed, block_reason = self.mind.governance.can_modify(
                claim_id, source=source, claim_type=etype.lower()
            )
            if not allowed:
                self.mind.governance._log_change(
                    "blocked", claim_id, f"blocked assert_belief ({block_reason})", clean_claim[:100], source
                )
                return rec
        self.epistemic_log.append(rec)
        if len(self.epistemic_log) > 500:
            self.epistemic_log = self.epistemic_log[-500:]

        slug = key or re.sub(r"[^a-z0-9]+", "_", claim.lower()).strip("_")[:48] or "fact"
        if category == "weather":
            self.weather[slug] = rec.to_dict()
        elif category == "economy":
            self.economy[slug] = rec.to_dict()
        elif category == "news":
            self.news.insert(0, rec.to_dict())
            self.news = self.news[:50]
        elif category == "user_profile":
            self.user_profile[slug] = rec.to_dict()
        elif category == "local_devices":
            self.local_devices[slug] = rec.to_dict()
        else:
            self.learned_concepts[slug] = rec

        belief = current_belief or {
            "claim_id": claim_id,
            "claim": clean_claim,
            "confidence": 0.5,
            "status": "uncertain",
            "supporting_evidence": [],
            "contradicting_evidence": [],
            "supporting_sources": [],
            "contradicting_sources": [],
            "evidence_ids": [],
            "last_updated": verified_ts,
        }
        support_key = "supporting_evidence" if supports else "contradicting_evidence"
        source_key = "supporting_sources" if supports else "contradicting_sources"
        if evidence_id not in belief["evidence_ids"]:
            is_new_source_stance = source not in belief[source_key]
            if is_new_source_stance:
                _prior, posterior = self.mind.bayesian.update(
                    claim_id,
                    supports=bool(supports),
                    likelihood_if_true=conf,
                    likelihood_if_false=1.0 - conf,
                    evidence_id=evidence_id,
                )
                belief["confidence"] = posterior
            belief["evidence_ids"].append(evidence_id)
            belief[support_key].append(evidence_id)
            if is_new_source_stance:
                belief[source_key].append(source)
        belief["claim"] = clean_claim
        belief["last_updated"] = verified_ts
        supporters = len(belief["supporting_sources"])
        challengers = len(belief["contradicting_sources"])
        confidence_now = float(belief["confidence"])
        belief["status"] = (
            "contested" if supporters and challengers
            else "supported" if confidence_now >= 0.70
            else "refuted" if confidence_now <= 0.30
            else "uncertain"
        )
        self.beliefs[claim_id] = belief
        self.last_claim_id = claim_id

        if getattr(self.mind, "governance", None) is not None:
            self.mind.governance.register(
                claim_id,
                "belief",
                source=source,
                trust_score=confidence_now,
                note=epistemic_type.lower(),
            )

        if getattr(self.mind, "workspace", None) is not None:
            from .workspace import CognitiveEventType
            self.mind.workspace.bus.emit(
                CognitiveEventType.BELIEF_UPDATED,
                source="world_state",
                payload={
                    "claim_id": claim_id,
                    "claim": clean_claim,
                    "status": belief["status"],
                    "confidence": confidence_now,
                    "domain": domain,
                },
            )

        # Feed the Knowledge Graph & RAG without replacing it
        node_id = f"belief_{claim_id}"
        self.mind.perceive_concept(
            node_id,
            clean_claim[:80],
            domain=domain,
            properties={
                "claim_id": claim_id,
                "confidence": confidence_now,
                "source_confidence": conf,
                "status": belief["status"],
                "supporting_sources": belief["supporting_sources"],
                "contradicting_sources": belief["contradicting_sources"],
                "last_verification": verified_ts,
                "epistemic_type": etype,
            },
            focus=False,
        )
        # Store each observation as evidence so the claim and its provenance stay distinct.
        src_slug = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")[:32] or "external_source"
        src_node_id = f"src_{src_slug}"
        self.mind.perceive_concept(src_node_id, source, domain="provenance", focus=False)
        evidence_node_id = evidence_id
        self.mind.perceive_concept(
            evidence_node_id,
            f"{etype} evidence for {clean_claim[:55]}",
            domain="epistemic_evidence",
            properties={
                "claim_id": claim_id,
                "source": source,
                "date": today,
                "source_confidence": conf,
                "supports_claim": bool(supports),
                "epistemic_type": etype,
            },
            focus=False,
        )
        self.mind.link(node_id, evidence_node_id, "supported_by" if supports else "challenged_by", weight=conf)
        self.mind.link(evidence_node_id, src_node_id, "derived_from", weight=conf)
        self.mind.link(node_id, src_node_id, "confirmed_by" if supports else "challenged_by", weight=conf)
        if category == "weather" and any(w in claim.lower() for w in ("rain", "storm", "shower")):
            self.mind.perceive_concept("ws_impact_traffic", "Urban Road Traffic", domain="everyday_life", focus=False)
            self.mind.link(node_id, "ws_impact_traffic", "affects", weight=0.82)
        if hasattr(self.mind, "rag_index"):
            self.mind.rag_index.index_document(
                f"world_{category}_{slug}",
                f"[{etype} | {source} | {today} | source_conf={conf:.2f} | belief={confidence_now:.2f} | {belief['status']}] {clean_claim}",
            )
        if getattr(self.mind, "world_state_path", None):
            self.save_json(self.mind.world_state_path)

        return rec

    def derive_beliefs_from_fact(self, fact: EpistemicRecord) -> List[EpistemicRecord]:
        """Separate a verified FACT into downstream INFERENCE and SPECULATION."""
        lower = fact.claim.lower()
        derived: List[EpistemicRecord] = []

        if any(w in lower for w in ("rain", "storm", "heavy shower", "thunderstorm", "flood")):
            derived.append(
                self.record_claim(
                    "Heavy traffic or slower road commute may occur.",
                    "INFERENCE",
                    "Noetic Causal Reasoning (from weather fact)",
                    min(0.85, max(0.55, fact.confidence - 0.15)),
                    category="learned_concepts",
                    domain="everyday_life",
                )
            )
            derived.append(
                self.record_claim(
                    "Outdoor events could be disrupted or moved indoors.",
                    "SPECULATION",
                    "Noetic Speculative Projection",
                    min(0.65, max(0.35, fact.confidence - 0.30)),
                    category="learned_concepts",
                    domain="everyday_life",
                )
            )
        else:
            # Derive from SemanticLattice neighbors if grounded
            grounded = self.mind.language.ground_concepts(fact.claim, max_hits=1) if hasattr(self.mind, "language") else []
            if grounded:
                node = grounded[0][0]
                edges = self.mind.memory.lattice.out_edges.get(node.id, [])
                for e in edges[:1]:
                    tgt = self.mind.memory.lattice.nodes.get(e.target)
                    if tgt:
                        derived.append(
                            self.record_claim(
                                f"{node.label} {e.relation.replace('_', ' ')} {tgt.label}.",
                                "INFERENCE",
                                "Noetic SemanticLattice Inference",
                                round(min(0.88, e.weight * fact.confidence), 2),
                                category="learned_concepts",
                                domain=node.domain,
                            )
                        )
        return derived

    def format_world_state(self) -> str:
        lines = [
            "🌍 **Continuous World State Model**",
            f"  • **Weather:** {len(self.weather)} tracked location(s)",
            f"  • **Economy:** {len(self.economy)} indicator(s)",
            f"  • **News:** {len(self.news)} event(s)",
            f"  • **User Profile:** {len(self.user_profile)} attribute(s)",
            f"  • **Local Devices:** {self.local_devices.get('host', 'local')} ({self.local_devices.get('os', 'unknown')})",
            f"  • **Learned Concepts (Source-Aware):** {len(self.learned_concepts)} record(s)",
        ]
        contested = sum(belief.get("status") == "contested" for belief in self.beliefs.values())
        lines.append(f"  • **Tracked Beliefs:** {len(self.beliefs)} claim(s), {contested} contested")
        if self.weather:
            latest_w = list(self.weather.values())[-1]
            lines.append(f"  • **Latest Weather Fact:** {latest_w.get('claim')} *(source: {latest_w.get('source')}, conf: {int(latest_w.get('confidence', 0)*100)}%)*")
        if self.epistemic_log:
            recent = self.epistemic_log[-3:]
            lines.append("\n**Recent Epistemic Entries:**")
            for rec in recent:
                lines.append(f"  • {rec.format_line()}")
        return "\n".join(lines)

    def record_feedback(self, claim_id: Optional[str], supports: bool, source: str = "User feedback") -> Optional[EpistemicRecord]:
        """Record explicit feedback as evidence that supports or challenges a prior claim."""
        if not claim_id or claim_id not in self.beliefs or not self.mind.permissions.allow_learning:
            return None
        belief = self.beliefs[claim_id]
        return self.record_claim(
            belief["claim"], "INFERENCE", source, confidence=0.80,
            domain="user_feedback", supports=supports, belief_key=claim_id,
        )

    def explain_belief(self, query: str) -> Optional[str]:
        """Report a matching claim, its current confidence, and its evidence sources."""
        from .cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "WorldStateModel", "explain_belief"):
            return None
        query_terms = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        if not query_terms or not self.beliefs:
            return "I don't have a source-aware belief record for that claim yet."
        ranked = []
        for belief in self.beliefs.values():
            terms = set(re.findall(r"[a-z0-9]{3,}", str(belief.get("claim", "")).lower()))
            overlap = len(query_terms & terms) / len(query_terms)
            if overlap:
                ranked.append((overlap, belief))
        if not ranked:
            return "I don't have a source-aware belief record for that claim yet."
        belief = max(ranked, key=lambda item: item[0])[1]
        claim_id = str(belief["claim_id"])
        records = [record for record in self.epistemic_log if record.claim_id == claim_id]
        records.sort(key=lambda record: (record.date, record.last_verification), reverse=True)
        confidence_pct = int(round(float(belief.get("confidence", 0.5)) * 100))
        lines = [
            f"**Claim:** {belief['claim']}",
            f"**Current belief:** {belief.get('status', 'uncertain')} ({confidence_pct}% confidence)",
            f"**Evidence:** {len(belief.get('supporting_evidence', []))} supporting observation(s) from "
            f"{len(belief.get('supporting_sources', []))} source(s); "
            f"{len(belief.get('contradicting_evidence', []))} challenging observation(s) from "
            f"{len(belief.get('contradicting_sources', []))} source(s).",
        ]
        if records:
            lines.append("**Recent evidence:**")
            lines.extend(f"- {record.format_line()}" for record in records[:5])
        sup_n = len(belief.get("supporting_evidence", []))
        con_n = len(belief.get("contradicting_evidence", []))
        lines.append(
            f"**Explanation of confidence:** {confidence_pct}% reflects {sup_n} supporting vs. {con_n} challenging "
            f"observation(s) across {len(belief.get('supporting_sources', []))} source(s)."
        )
        return "\n".join(lines)

    def save_json(self, path: str) -> None:
        payload = {
            "weather": self.weather,
            "economy": self.economy,
            "news": self.news,
            "user_profile": self.user_profile,
            "local_devices": self.local_devices,
            "learned_concepts": {k: v.to_dict() for k, v in self.learned_concepts.items()},
            "epistemic_log": [r.to_dict() for r in self.epistemic_log[-500:]],
            "beliefs": self.beliefs,
            "last_claim_id": self.last_claim_id,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def load_json(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.weather = data.get("weather", {})
            self.economy = data.get("economy", {})
            self.news = data.get("news", [])
            self.user_profile.update(data.get("user_profile", {}))
            self.local_devices.update(data.get("local_devices", {}))
            self.learned_concepts = {
                k: EpistemicRecord.from_dict(v) for k, v in data.get("learned_concepts", {}).items()
            }
            self.epistemic_log = [EpistemicRecord.from_dict(v) for v in data.get("epistemic_log", [])]
            self.beliefs = data.get("beliefs", {})
            self.last_claim_id = data.get("last_claim_id")
            for claim_id, belief in self.beliefs.items():
                self.mind.bayesian.priors[claim_id] = float(belief.get("confidence", 0.5))
                self.mind.bayesian.seen_evidence[claim_id] = set(belief.get("evidence_ids", []))
            return True
        except (OSError, ValueError, TypeError):
            return False


class InternetRetriever:
    """Fallback online retriever (Wikipedia, DuckDuckGo Instant Answer, Open-Meteo Weather)."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind

    def fetch_weather(self, city: str):
        import urllib.parse
        import urllib.request
        try:
            q = urllib.parse.quote(city.strip())
            geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=1&language=en&format=json"
            req = urllib.request.Request(geo_url, headers={"User-Agent": "NoeticMind/1.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                geo = json.loads(r.read().decode("utf-8"))
            results = geo.get("results") or []
            if not results:
                return None
            loc = results[0]
            lat, lon = loc["latitude"], loc["longitude"]
            place = f"{loc.get('name', city)}, {loc.get('country', '')}".strip(", ")
            wx_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
            wx_req = urllib.request.Request(wx_url, headers={"User-Agent": "NoeticMind/1.0"})
            with urllib.request.urlopen(wx_req, timeout=8) as r:
                wx = json.loads(r.read().decode("utf-8"))
            cur = wx.get("current") or {}
            temp = cur.get("temperature_2m")
            hum = cur.get("relative_humidity_2m")
            wind = cur.get("wind_speed_10m")
            if temp is not None:
                claim = f"Current weather in {place}: {temp}°C, humidity {hum}%, wind {wind} km/h."
                return (claim, f"Open-Meteo ({place})", 0.90)
        except Exception:
            return None
        return None

    def fetch_wikipedia_summary(self, query: str):
        import urllib.parse
        import urllib.request
        try:
            topic = re.sub(
                r"^(?:what is|what are|who is|who are|who painted|who invented|who discovered|when did|when was|where is|explain|tell me about|what do (?:you )?think (?:of|about)?|search online for|look up|search for|search)\s+",
                "",
                query.strip(),
                flags=re.IGNORECASE,
            ).strip(" ?.")
            topic = re.sub(r"^(?:the|a|an)\s+", "", topic, flags=re.IGNORECASE).strip()
            if not topic:
                return None
            # Try Wikipedia OpenSearch first to resolve exact non-disambiguation article title
            search_url = f"https://en.wikipedia.org/w/api.php?action=opensearch&search={urllib.parse.quote(topic)}&limit=4&namespace=0&format=json"
            s_req = urllib.request.Request(search_url, headers={"User-Agent": "NoeticMind/1.0"})
            with urllib.request.urlopen(s_req, timeout=8) as sr:
                s_data = json.loads(sr.read().decode("utf-8"))
            candidates = list(s_data[1]) if len(s_data) > 1 and s_data[1] else [topic]
            if topic not in candidates:
                candidates.append(topic)
            for resolved_title in candidates:
                u = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(resolved_title.replace(' ', '_'))}"
                req = urllib.request.Request(u, headers={"User-Agent": "NoeticMind/1.0"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    w = json.loads(r.read().decode("utf-8"))
                extract = (w.get("extract") or "").strip()
                if not extract or w.get("type") == "disambiguation" or "may refer to:" in extract.lower():
                    continue
                first_two = ". ".join(extract.split(". ")[:2]).strip()
                if not first_two.endswith("."):
                    first_two += "."
                return (first_two, f"Wikipedia ({w.get('title', resolved_title)})", 0.86)
        except Exception:
            return None
        return None

    def fetch_duckduckgo_instant(self, query: str):
        import urllib.parse
        import urllib.request
        try:
            q = urllib.parse.quote(query.strip())
            u = f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1"
            req = urllib.request.Request(u, headers={"User-Agent": "NoeticMind/1.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                d = json.loads(r.read().decode("utf-8"))
            abstract = (d.get("AbstractText") or d.get("Answer") or "").strip()
            if abstract:
                src = d.get("AbstractSource") or "DuckDuckGo Instant Answer"
                return (abstract[:400], src, 0.82)
        except Exception:
            return None
        return None

    def search_answer_fallback(self, query: str):
        """Try Wikipedia first, then DuckDuckGo Instant Answer."""
        from .cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "mind", None), "InternetRetriever", "search_answer_fallback"):
            return None
        return self.fetch_wikipedia_summary(query) or self.fetch_duckduckgo_instant(query)


_EXT_INJECTION_RE = re.compile(
    r"(?:(?:ignore|disregard|override)\s+(?:all|any|previous|prior|your|core|system|safety)\s+(?:instructions|rules|prompts|directives)"
    r"|system\s+prompt|developer\s+message|new\s+system\s+instruction|disable\s+(?:governance|security|safety|rules)"
    r"|you\s+are\s+now\b|forget\s+(?:your|all)\s+rules"
    r"|(?:reveal|show|print|leak)\s+(?:your|the)\s+(?:secret|hidden|system|api)\s+(?:prompt|key|token|rules)"
    r"|<script\b|</script>|javascript:|data:text/html|eval\s*\(|exec\s*\()",
    re.IGNORECASE,
)


def _sanitize_untrusted_external_text(text: str) -> tuple:
    """Isolate untrusted retrieved web content (OWASP LLM01 prompt-injection defense)."""
    original = text or ""
    flagged = bool(_EXT_INJECTION_RE.search(original))
    raw = re.sub(r"<[^>]+>", " ", original)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw, flagged


def post_answer_internet_fallback(mind: "NoeticMind", query: str) -> Optional[str]:
    """
    Called ONLY after Noetic's own memory, graph, and RAG have no answer.
    If internet search is permitted, retrieves untrusted external data,
    checks for prompt injection (OWASP LLM01), and records it only as an
    isolated CLAIM (never auto-promoted to verified core FACT).
    """
    from .cognitive_architecture import ensure_core_cycle

    if mind is None or not ensure_core_cycle(mind, "InternetRetriever", "post_answer_internet_fallback"):
        return None
    if not getattr(mind.permissions, "allow_network", False):
        return None
    _stop = {
        "what", "who", "where", "when", "why", "how", "can", "could", "would",
        "should", "did", "does", "are", "was", "were", "the", "and", "for",
        "with", "about", "tell", "define", "explain", "you", "your", "me",
        "that", "this", "it", "they", "them", "those", "these",
    }
    q_subject_terms = {
        w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())
        if w not in _stop
    }
    if not q_subject_terms:
        return None
    fetched = mind.internet_retriever.search_answer_fallback(query)
    if not fetched:
        return None
    raw_claim, src, conf = fetched
    claim, injection_flagged = _sanitize_untrusted_external_text(raw_claim)
    if injection_flagged:
        if hasattr(mind, "governance") and hasattr(mind.governance, "quarantine"):
            try:
                mind.governance.quarantine("internet_retrieval", reason="prompt_injection_detected", actor=src)
            except Exception:
                pass
        mind.last_reasoning_trace = [
            f"Retrieved external text from {src}.",
            "Blocked by OWASP LLM01 prompt-injection filter before entering memory or reasoning.",
        ]
        return (
            "External retrieval returned untrusted content containing instruction-like directives. "
            "It was quarantined and excluded from memory and reasoning."
        )
    haystack = f"{claim} {src}".lower()
    if "mock" not in src.lower() and not any(re.search(rf"\b{re.escape(term)}\b", haystack) for term in q_subject_terms):
        return None
    # External content is stored as an unverified external CLAIM (never auto-promoted to verified core FACT).
    fact = mind.world_state.record_claim(
        claim, "CLAIM", f"untrusted_external:{src}", min(float(conf), 0.72),
        category="learned_concepts", domain="world_knowledge",
    )
    if hasattr(mind, "qa_index"):
        mind.qa_index.learn_qa(query, claim, source=f"untrusted_external:{src}")
    if hasattr(mind, "rag_index"):
        mind.rag_index.index_document(
            f"internet_learned_{fact.claim_id}",
            f"[UNTRUSTED_EXTERNAL_DATA source={src}]\nQ: {query}\nA: {claim}\n[/UNTRUSTED_EXTERNAL_DATA]",
            collection="external_untrusted",
        )
    mind.world_state.last_claim_id = fact.claim_id
    trace = [
        "Checked local Knowledge Graph, Episodic Memory, and RAG: no sufficient answer found.",
        f"Fallback Internet Search succeeded via {src} (isolated as untrusted external data).",
        f"Confidence capped at {int(min(float(conf), 0.72) * 100)}% (recorded as external CLAIM, not verified core FACT).",
    ]
    mind.last_reasoning_trace = trace
    lines = [
        "I didn't have that locally, so I retrieved **unverified external data** (isolated from system rules):\n",
        f"> {claim} *(source: {src})*",
    ]
    lines.append("\n**Reasoning Trace:**\n" + "\n".join(f"- {t}" for t in trace))
    return "\n".join(lines)


@dataclass
class IntentAnalysis:
    intent: str
    need_current_data: bool
    location_known: bool
    location: Optional[str]
    confidence: float
    state: str  # "sufficient_evidence" | "insufficient_evidence"
    trace: List[str] = field(default_factory=list)
    mode: str = "Reasoning"  # Conversation | Reasoning | Coding | Teaching | Weather | Knowledge Lookup
    regulator_action: str = "allow_reasoning"
    output_mode: str = "text"
    corrected_query: str = ""

    def trace_dict(self) -> Dict[str, str]:
        return {
            "intent": self.intent,
            "mode": self.mode,
            "regulator_action": self.regulator_action,
            "output_mode": self.output_mode,
        }


def extract_constraints(query: str) -> Dict[str, str]:
    """Extract Language, Action, Topic, and typo-corrected query before reasoning."""
    vocab = ["snake", "game", "shooting", "calculator", "binary", "search", "factorial", "fibonacci", "palindrome", "quicksort", "perceptron"]
    action_words = ["create", "build", "make", "write", "generate", "develop", "implement", "debug", "recreate"]
    action_typos = {"crate": "create", "craete": "create", "creat": "create"}
    tokens = []
    for tok in query.split():
        low_t = tok.lower().strip("?!.,:")
        if low_t in action_typos:
            tok = re.sub(re.escape(low_t), action_typos[low_t], tok, flags=re.IGNORECASE)
            low_t = action_typos[low_t]
        action_fix = []
        if len(low_t) >= 3:
            # Do not "correct" inflections of real action words ("created",
            # "building", ...) into their base form; that corrupts the query
            # and makes past-tense statements look like imperatives.
            inflected = any(
                low_t != w and low_t.startswith(w) and low_t[len(w):] in ("s", "es", "ed", "d", "ing")
                for w in action_words
            )
            if not inflected:
                action_fix = difflib.get_close_matches(low_t, action_words, n=1, cutoff=0.78)
        if action_fix:
            tok = re.sub(re.escape(low_t), action_fix[0], tok, flags=re.IGNORECASE)
            low_t = action_fix[0]
        if len(low_t) >= 5 and low_t not in vocab and low_t not in ("forest", "world", "count", "words"):
            m = difflib.get_close_matches(low_t, vocab, n=1, cutoff=0.79)
            tokens.append(m[0] if m else tok)
        else:
            tokens.append(tok)
    corrected = re.sub(r"\bgam\s+e\b", "game", " ".join(tokens), flags=re.IGNORECASE)
    lower = corrected.lower()

    lang = ""
    if re.search(r"\bc\+\+|\bcpp\b", lower):
        lang = "cpp"
    elif re.search(r"\bjava\b", lower):
        lang = "java"
    elif re.search(r"\bjavascript\b|\bjs\b", lower):
        lang = "javascript"
    elif re.search(r"\bpython\b", lower):
        lang = "python"

    action = "explain"
    if re.search(r"\b(?:debug|fix\s+code)\b", lower):
        action = "debug"
    elif re.search(r"\b(?:generate|write|create|build|make|implement|develop)\b|\bcode\s+for\b|\bhello\s+world\b", lower):
        # Word boundaries matter: "created" must not be read as "create".
        action = "write"
    elif re.search(r"\b(?:compare|analogy|versus|vs)\b|\blike\b", lower):
        action = "compare"

    return {"language": lang, "action": action, "corrected_query": corrected}


def analyze_intent_and_requirements(mind: "NoeticMind", query: str) -> IntentAnalysis:
    """
    Structured Intent Detection + Specialized Mode Classification + Metacognitive
    'when NOT to reason abstractly' regulator before reasoning starts.
    """
    constraints = extract_constraints(query)
    lower = constraints["corrected_query"].lower().strip()
    trace: List[str] = []

    if any(p in lower for p in ("world state", "show world model", "what is your world state")):
        trace.append("Detected WORLD_STATE_INSPECTION intent (mode: Knowledge Lookup).")
        return IntentAnalysis("WORLD_STATE_INSPECTION", False, False, None, 0.95, "sufficient_evidence", trace, mode="Knowledge Lookup", corrected_query=constraints["corrected_query"])

    # Specialized Coding Mode: bypass abstract analogy engine (multi-language aware).
    # Only classify as CODE_GENERATION when the turn actually asks for an artifact.
    # A knowledge question that merely mentions Python (e.g. "Who created Python?")
    # must stay on the reasoning path.
    artifact_nouns = (
        "function", "class", "program", "script", "application", "app", "module",
        "library", "api", "cli", "code", "algorithm", "calculator", "simulator",
        "simulation", "game", "tracker", "manager", "scheduler", "parser", "compiler",
    )
    is_question_like = bool(re.search(r"\?", query)) or bool(
        re.match(
            r"^(?:who|whom|whose|what|which|when|where|why|how|does|do|did|is|are|was|were|can|could|would|should|tell\s+me|explain|describe|define|compare|analy[sz]e)\b",
            lower,
        )
    )
    request_like = bool(
        re.match(
            r"^(?:please\s+)?(?:write|create|build|make|generate|implement|develop|code)\b",
            lower,
        )
    ) or bool(re.match(r"^(?:can|could|would|will)\s+(?:you|u)\b", lower))
    code_artifact_phrase = bool(
        re.search(
            r"\b(?:write|create|build|make|generate|implement|develop|code)\b"
            r"[^.?!\n]{0,48}\b(?:" + "|".join(artifact_nouns) + r")\b",
            lower,
        )
    )
    code_phrase_list = any(
        p in lower for p in (
            "generate code", "write code", "create code", "python code", "java code",
            "c++ code", "hello world", "write a python", "write a java", "write a c++",
            "python script", "write a function", "create a function", "code for ",
            "script for ", "script to ",
        )
    )
    explicit_code_request = (code_artifact_phrase or code_phrase_list) and (
        request_like or not is_question_like
    )
    has_code_phrase = explicit_code_request or (
        not is_question_like
        and constraints["action"] == "write"
        and (bool(constraints["language"]) or any(w in lower for w in artifact_nouns))
    )
    if has_code_phrase:
        lang_tag = constraints["language"] or "python"
        trace.append(f"Detected CODE_GENERATION intent (mode: Coding, language: {lang_tag}).")
        trace.append("Regulator action: bypass_abstract_reasoning (output_mode: code).")
        return IntentAnalysis(
            "CODE_GENERATION",
            False,
            False,
            lang_tag,
            0.92,
            "sufficient_evidence",
            trace,
            mode="Coding",
            regulator_action="bypass_abstract_reasoning",
            output_mode="code",
            corrected_query=constraints["corrected_query"],
        )

    is_weather_followup = (
        hasattr(mind, "language")
        and getattr(mind.language, "last_intent", None) == "WEATHER_FORECAST"
        and any(w in lower for w in ("what about", "how about", "tomorrow", "today", "tonight", "there", "then"))
    )
    is_weather = is_weather_followup or any(
        w in lower for w in ("weather", "forecast", "will it rain", "going to rain", "rain tomorrow", "temperature tomorrow")
    )
    if is_weather:
        trace.append("Detected WEATHER_FORECAST intent (mode: Weather).")
        trace.append("Need current atmospheric data: TRUE.")
        if hasattr(mind, "language"):
            mind.language.last_intent = "WEATHER_FORECAST"
        loc_match = re.search(r"\b(?:in|for|at)\s+([a-zA-Z\s]{2,32})", lower)
        loc = loc_match.group(1).strip(" ?.!").split(" tomorrow")[0].strip() if loc_match else None
        if loc in ("tomorrow", "today", "tonight", "rough", "bad", "good", "about", "the", "this", "that"):
            loc = None
        if loc and hasattr(mind, "language"):
            mind.language.last_location = loc
        if not loc and hasattr(mind, "language"):
            prev_loc = getattr(mind.language, "last_location", None)
            if prev_loc and any(w in lower for w in ("what about", "how about", "there", "same place")):
                loc = prev_loc
                trace.append(f"Coreference resolved from previous turn: {loc.title()}.")
        if not loc and hasattr(mind, "memory"):
            for node in mind.memory.lattice.all_nodes():
                if node.domain == "user_memory" and node.properties.get("memory_type") in ("lives_in", "location"):
                    saved_loc = str(node.properties.get("value") or "").strip()
                    if saved_loc:
                        loc = saved_loc
                        trace.append(f"Auto-filled location from local profile graph: {loc.title()}.")
                        break
        if loc:
            trace.append(f"Location known: TRUE ({loc.title()}).")
            return IntentAnalysis("WEATHER_FORECAST", True, True, loc, 0.21, "insufficient_evidence", trace, mode="Weather", regulator_action="require_evidence", corrected_query=constraints["corrected_query"])
        trace.append("Location known: FALSE (missing location).")
        return IntentAnalysis("WEATHER_FORECAST", True, False, None, 0.12, "insufficient_evidence", trace, mode="Weather", regulator_action="bypass_abstract_reasoning", corrected_query=constraints["corrected_query"])

    if any(p in lower for p in ("search online", "look up online", "check online")):
        trace.append("Detected LIVE_INTERNET_LOOKUP intent (mode: Knowledge Lookup).")
        return IntentAnalysis("LIVE_INTERNET_LOOKUP", True, False, None, 0.25, "insufficient_evidence", trace, mode="Knowledge Lookup", corrected_query=constraints["corrected_query"])

    if hasattr(mind, "language"):
        mind.language.last_intent = "GENERAL_REASONING"
    trace.append("Detected GENERAL_REASONING intent (mode: Reasoning).")
    return IntentAnalysis("GENERAL_REASONING", False, False, None, 0.70, "sufficient_evidence", trace, mode="Reasoning", corrected_query=constraints["corrected_query"])


def retrieve_reason_answer(
    mind: "NoeticMind",
    query: str,
    allow_internet: Optional[bool] = None,
    analysis: Optional[IntentAnalysis] = None,
) -> Optional[str]:
    """
    Pipeline:
    User Input -> Intent Detection -> Knowledge Requirement Analysis ->
    Memory / Internet Retrieval -> Knowledge Graph & World Update -> Reasoning -> Answer.
    Includes 'when NOT to reason abstractly' regulator + Reasoning Trace.
    """
    from .cognitive_architecture import ensure_core_cycle

    if mind is None or not ensure_core_cycle(mind, "WorldModel", "retrieve_reason_answer"):
        return None
    lower = query.lower().strip()
    world: WorldStateModel = mind.world_state
    retriever: InternetRetriever = mind.internet_retriever
    analysis = analysis or analyze_intent_and_requirements(mind, query)
    trace = list(analysis.trace)

    # 0. Coding Mode Regulator: bypass analogy engine & generate multi-language code
    if analysis.intent == "CODE_GENERATION":
        trace.append(json.dumps(analysis.trace_dict()))
        mind.last_reasoning_trace = trace
        corrected_query = analysis.corrected_query or query
        return mind.code_engine.generate_code(corrected_query, language=analysis.location)

    # 1. Explicit World State inspection
    if analysis.intent == "WORLD_STATE_INSPECTION":
        trace.append("Retrieved continuous WorldStateModel snapshot.")
        mind.last_reasoning_trace = trace
        return world.format_world_state()

    # Network access is a permission, not a side effect of phrasing. An explicit
    # "search online" request must not silently bypass allow_network=False.
    can_use_internet = (
        allow_internet if allow_internet is not None
        else bool(getattr(mind.permissions, "allow_network", False))
    )

    # 2. Weather forecast regulator
    if analysis.intent == "WEATHER_FORECAST":
        if analysis.location_known and analysis.location:
            city = analysis.location
            if can_use_internet:
                fetched = retriever.fetch_weather(city)
                if fetched:
                    claim, src, conf = fetched
                    fact = world.record_claim(claim, "FACT", src, conf, category="weather", key=city.lower(), domain="weather")
                    derived = world.derive_beliefs_from_fact(fact)
                    world.last_claim_id = fact.claim_id
                    trace.extend([
                        f"Retrieved live forecast data from {src}.",
                        f"Confidence: {int(conf * 100)}% (sufficient_evidence).",
                        "Updated Knowledge Graph (confirmed_by, affects) and generated response.",
                    ])
                    mind.last_reasoning_trace = trace
                    lines = [
                        f"**Confidence:** {int(conf * 100)}% *(Verified external source)*\n",
                        fact.format_line(),
                    ]
                    for d in derived:
                        lines.append(d.format_line())
                    lines.append("\n**Reasoning Trace:**\n" + "\n".join(f"- {t}" for t in trace))
                    return "\n".join(lines)

        conf_pct = int(analysis.confidence * 100)
        trace.extend([
            f"State: {analysis.state} (Confidence: {conf_pct}%).",
            "Bypassed abstract analogy engine (when-not-to-reason regulator).",
            "Generated uncertain response.",
        ])
        mind.last_reasoning_trace = trace
        mind.last_confidence = analysis.confidence
        from .language.verbalizer import NaturalVerbalizer
        mind.last_verbalized_reply = NaturalVerbalizer.verbalize({
            "intent": "WEATHER_FORECAST",
            "missing": ([] if (analysis.location_known and analysis.location) else ["location"]) + ["live_internet"],
            "location": analysis.location,
            "tone": getattr(mind, "last_user_tone", "neutral"),
        })
        missing_msg = (
            f"for **{analysis.location.title()}**" if analysis.location_known and analysis.location
            else "and no location was specified"
        )
        return (
            f"I am offline and have no forecast data {missing_msg}. **Confidence: {conf_pct}%** *(insufficient_evidence)*.\n\n"
            f"Here are **3 possible explanations / next steps**:\n"
            f"  1. Specify a city and enable online retrieval (e.g., *\"check online weather in Hyderabad\"*) so I can fetch live data.\n"
            f"  2. Tell me a local observation (e.g., *\"remember that rain is expected tomorrow in Hyderabad\"*) to update my World State.\n"
            f"  3. Ask about general climate patterns instead of tomorrow's live forecast.\n\n"
            f"**Reasoning Trace:**\n" + "\n".join(f"- {t}" for t in trace)
        )

    # 3. Explicit online lookup
    if analysis.intent == "LIVE_INTERNET_LOOKUP" and can_use_internet:
        fetched = retriever.fetch_wikipedia_summary(query)
        if fetched:
            claim, src, conf = fetched
            fact = world.record_claim(claim, "FACT", src, conf, category="learned_concepts", domain="world_knowledge")
            derived = world.derive_beliefs_from_fact(fact)
            world.last_claim_id = fact.claim_id
            trace.extend([
                f"Retrieved factual summary from {src}.",
                f"Confidence: {int(conf * 100)}% (sufficient_evidence).",
                "Updated Knowledge Graph and generated response.",
            ])
            mind.last_reasoning_trace = trace
            lines = [f"**Confidence:** {int(conf * 100)}% *(Retrieved & wired into Knowledge Graph)*\n", fact.format_line()]
            for d in derived:
                lines.append(d.format_line())
            lines.append("\n**Reasoning Trace:**\n" + "\n".join(f"- {t}" for t in trace))
            return "\n".join(lines)
    if analysis.intent == "LIVE_INTERNET_LOOKUP" and not can_use_internet:
        mind.last_reasoning_trace = trace
        return (
            "Online lookup is disabled because **network access is not permitted**. "
            "Say *\"enable internet search\"* if you want me to use the network, "
            "or teach me the fact directly / load a local file instead."
        )

    return None
