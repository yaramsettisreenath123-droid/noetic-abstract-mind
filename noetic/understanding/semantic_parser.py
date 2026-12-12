"""
Deep Semantic Understanding Layer.

Parses natural text into formal propositions, extracts semantic roles
(Agent, Predicate, Patient, Modality, Condition), and grounds them into
the Semantic Lattice.
"""

from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from ..memory.models import AbstractionLevel, ConceptNode

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class SemanticProposition:
    subject: str
    predicate: str
    object: str
    relation_type: str              # 'causes', 'inhibits', 'is_a', 'analogous_to', 'part_of'
    is_negated: bool = False
    modality: str = "factual"       # 'factual', 'hypothetical', 'counterfactual', 'necessary'
    condition: Optional[str] = None
    confidence: float = 0.85

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "relation": self.relation_type,
            "negated": self.is_negated,
            "modality": self.modality,
            "condition": self.condition,
            "confidence": round(self.confidence, 3),
        }


class DeepSemanticParser:
    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    def parse_propositions(self, text: str) -> List[SemanticProposition]:
        """
        Extracts structured semantic propositions from freeform text,
        handling negation ('does not cause', 'never triggers'),
        modality ('if X then Y', 'could induce'), and relational binding.
        """
        propositions: List[SemanticProposition] = []
        sentences = [s.strip() for s in re.split(r"[.!?]\s+", text) if s.strip()]

        # Relational signature rules
        patterns = [
            # Causal & Temporal-Causal
            (r"^(?:if\s+(.+?),?\s+then\s+)?(.+?)\s+(?:causes?|leads?\s+to|triggers?|produces?|generates?|results?\s+in)\s+(.+)$", "causes", False, "factual"),
            (r"^(?:when|because)\s+(.+?),\s+(.+?)\s+(?:happens?|occurs?|increases?|follows?)$", "causes", False, "factual"),
            (r"^(.+?)\s+(?:does\s+not\s+cause|never\s+triggers?|cannot\s+produce)\s+(.+)$", "causes", True, "factual"),
            # Reinforcement / Dependency
            (r"^(.+?)\s+(?:strengthens?|improves?|boosts?|reinforces?|helps?|supports?)\s+(.+)$", "reinforces", False, "factual"),
            (r"^(.+?)\s+(?:depends?\s+on|requires?|needs?)\s+(.+)$", "reinforces", False, "factual"),
            # Inhibitory / Damage
            (r"^(.+?)\s+(?:inhibits?|prevents?|suppresses?|blocks?|stops?|weakens?|damages?|harms?|reduces?)\s+(.+)$", "inhibits", False, "factual"),
            (r"^(.+?)\s+(?:does\s+not\s+inhibit|fails\s+to\s+block)\s+(.+)$", "inhibits", True, "factual"),
            # Taxonomic
            (r"^(.+?)\s+(?:is\s+a|is\s+an|acts?\s+as\s+a|represents?\s+a)\s+(.+)$", "is_a", False, "factual"),
            # Analogical
            (r"^(.+?)\s+(?:is\s+analogous\s+to|mirrors?|resembles?|parallels?|functions?\s+like)\s+(.+)$", "analogous_to", False, "factual"),
            # Hypothetical
            (r"^what\s+if\s+(.+?)\s+(?:operates?\s+like|mimics?|combined\s+with)\s+(.+)$", "analogous_to", False, "hypothetical"),
        ]

        for s in sentences:
            cleaned = s.strip()
            passive_patterns = (
                (r"^(.+?)\s+(?:is|are|was|were)\s+(?:caused|triggered|produced)\s+by\s+(.+)$", "causes"),
                (r"^(.+?)\s+(?:results?|stems?)\s+from\s+(.+)$", "causes"),
                (r"^(.+?)\s+(?:is|are|was|were)\s+(?:inhibited|blocked|suppressed|prevented)\s+by\s+(.+)$", "inhibits"),
            )
            passive_match = next(
                (
                    (match, relation)
                    for pattern, relation in passive_patterns
                    if (match := re.match(pattern, cleaned, flags=re.IGNORECASE))
                ),
                None,
            )
            if passive_match:
                match, relation = passive_match
                obj, subj = match.group(1).strip(), match.group(2).strip()
                if (
                    len(subj) >= 3 and len(obj) >= 3
                    and len(subj.split()) <= 6 and len(obj.split()) <= 6
                ):
                    propositions.append(SemanticProposition(
                        subject=subj.title(),
                        predicate=relation,
                        object=obj.title(),
                        relation_type=relation,
                        confidence=0.88,
                    ))
                    continue

            for pat, rel, neg, mod in patterns:
                m = re.match(pat, cleaned, flags=re.IGNORECASE)
                if m:
                    groups = m.groups()
                    cond = None
                    if len(groups) == 3 and groups[0] is not None:
                        cond, subj, obj = groups[0].strip(), groups[1].strip(), groups[2].strip()
                        mod = "conditional"
                    else:
                        subj = groups[-2].strip() if len(groups) >= 2 else groups[0].strip()
                        obj = groups[-1].strip()

                    # Sanity check tokens & reject pronoun/tiny garbage subjects/objects
                    bad_terms = {"i", "me", "my", "you", "your", "he", "she", "it", "we", "they", "this", "that", "there", "here"}
                    if (
                        len(subj) >= 3 and len(obj) >= 3
                        and subj.lower() not in bad_terms and obj.lower() not in bad_terms
                        and len(subj.split()) <= 6 and len(obj.split()) <= 6
                    ):
                        prop = SemanticProposition(
                            subject=subj.title(),
                            predicate=rel,
                            object=obj.title(),
                            relation_type=rel,
                            is_negated=neg,
                            modality=mod,
                            condition=cond,
                            confidence=0.88 if not neg else 0.75,
                        )
                        propositions.append(prop)
                        break

        return propositions

    def ground_and_commit(
        self,
        propositions: List[SemanticProposition],
        default_domain: str = "semantic_knowledge",
        source: Optional[str] = None,
        source_confidence: float = 0.80,
    ) -> int:
        """Ground extracted propositions and retain source-aware evidence for each claim."""
        if not self.mind.permissions.allow_learning:
            return 0
        committed = 0
        evidence_source = source or f"Local source ({default_domain})"
        source_reliability = max(0.05, min(0.99, float(source_confidence)))
        for p in propositions:
            canonical_claim = f"{p.subject} {p.relation_type.replace('_', ' ')} {p.object}"
            epistemic_type = "FACT" if p.modality == "factual" else (
                "SPECULATION" if p.modality in ("hypothetical", "counterfactual") else "INFERENCE"
            )
            if hasattr(self.mind, "world_state"):
                self.mind.world_state.record_claim(
                    canonical_claim,
                    epistemic_type,
                    evidence_source,
                    confidence=max(0.05, min(0.99, p.confidence * source_reliability)),
                    domain=default_domain,
                    supports=not p.is_negated,
                    belief_key=f"{p.subject.lower()}|{p.relation_type}|{p.object.lower()}",
                )
            if p.is_negated:
                # If negated causal relation, encode as an inhibition or contradiction edge!
                src = self.mind.perceive_concept(
                    self._slug(p.subject), p.subject, domain=default_domain, focus=False
                )
                tgt = self.mind.perceive_concept(
                    self._slug(p.object), p.object, domain=default_domain, focus=False
                )
                self.mind.link(src.id, tgt.id, "contradicts", weight=p.confidence * source_reliability)
                committed += 1
            else:
                src = self.mind.perceive_concept(
                    self._slug(p.subject), p.subject, domain=default_domain, focus=False
                )
                tgt = self.mind.perceive_concept(
                    self._slug(p.object), p.object, domain=default_domain, focus=False
                )
                self.mind.link(src.id, tgt.id, p.relation_type, weight=p.confidence * source_reliability, is_hierarchical=(p.relation_type == "is_a"))
                committed += 1
        return committed

    def _slug(self, name: str) -> str:
        clean = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
        return f"sem_{clean[:24]}" if clean else "sem_node"

    def detect_emotion_and_tone(self, text: str) -> str:
        """Classify user emotional tone offline from lexical and punctuation cues."""
        lower = text.lower()
        if any(w in lower for w in ("stressed", "anxious", "worried", "frustrated", "overwhelmed", "stuck", "tired", "exhausted", "panic")):
            return "stressed"
        if any(w in lower for w in ("confused", "don't understand", "lost", "unclear", "hard to grasp")):
            return "confused"
        if any(w in lower for w in ("awesome", "amazing", "love", "cool", "fascinating", "wow", "excited")) or "!" in text:
            return "excited"
        if "?" in text or any(w in lower for w in ("why", "how", "wonder", "curious", "what if")):
            return "curious"
        return "neutral"
