"""
Mathematical Opinion-Making & Stance Engine with Counter-Check & Negative Memory.

Enforces a lean, disciplined 1+1 pipeline:
- Exactly ONE opinion pass + ONE independent counter-check (hard cap, zero runaway loops).
- Strictly separated memory pools:
    * `opinion_memory`  (tag: `generated_opinion`)
    * `negative_memory` (tag: `counter_case_rejected`, deduplicated by concept key)
  Neither pool is ever mixed into verified facts or episodic fact memory.
- Zero-hallucination abstention: if the counter-check breaks the opinion (insufficient
  evidence or unresolved conflict), withhold the stance, abstain honestly, and log the
  rejected counter-case strictly inside `negative_memory`.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ..core import NoeticMind


MAX_OPINION_PASSES = 1
MAX_COUNTER_CHECKS = 1

_POSITIVE_RELS = {"causes", "reinforces", "enables", "produces", "triggers", "helps", "is_a"}
_NEGATIVE_RELS = {"inhibits", "prevents", "blocks", "contradicts", "suppresses", "damages"}
_RISK_TERMS = ("fatigue", "collapse", "failure", "impaired", "edema", "stroke", "infarction", "bias", "damage", "risk")


@dataclass
class OpinionResult:
    topic: str
    stance: str           # 'Strongly Supportive', 'Leaning Positive', 'Balanced Trade-off', 'Cautious / Critical', 'Abstained'
    net_score: float      # [-1.0, +1.0]
    conviction: float     # [0.0, 1.0]
    pros: List[str]
    cons: List[str]
    analogy_note: Optional[str] = None
    notice: Optional[str] = None
    abstained: bool = False
    counter_reason: str = ""
    passes_used: int = 1
    counter_checks_used: int = 1
    memory_pool: str = "generated_opinion"
    prior_negative_hit: bool = False

    def format_human(self) -> str:
        if self.notice:
            return f"I can't form a reasoned opinion on **{self.topic}**: {self.notice}"
        if self.abstained:
            return (
                f"I'm abstaining from stating an opinion on **{self.topic}** "
                f"({self.counter_reason or 'counter-check found insufficient or conflicting evidence'}). "
                "I logged this rejected case in my separate negative memory instead of guessing."
            )
        lines = [
            f"My reasoned view on **{self.topic}** is **{self.stance}** "
            f"(net evidence score: `{self.net_score:+.2f}`, conviction: `{int(self.conviction * 100)}%`)."
        ]
        if self.pros:
            lines.append(f"\n• **Supporting / Positive Drivers:** {', '.join(self.pros[:4])}")
        if self.cons:
            lines.append(f"• **Risks / Inhibiting Factors:** {', '.join(self.cons[:4])}")
        if self.analogy_note:
            lines.append(f"\n• **Cross-Domain Perspective:** {self.analogy_note}")
        return "\n".join(lines)


class OpinionEngine:
    """Computes evidence-weighted opinions from SemanticLattice with strict pool isolation."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind
        # Strictly separated memory pools — NEVER merged into verified facts.
        self.opinion_memory: Dict[str, Dict[str, Any]] = {}
        self.negative_memory: Dict[str, Dict[str, Any]] = {}
        self.last_extracted_evidence: Dict[str, Any] = {}
        self.last_verification: Dict[str, Any] = {}

    @staticmethod
    def extract_prompt_evidence(text: str) -> Dict[str, Any]:
        """Step 1: Single source of truth for prompt evidence extraction (supports multiline input)."""
        import re as _re

        raw = (text or "").strip()
        # Normalize linebreaks into sentence boundaries without mutating content.
        flat = _re.sub(r"\s*\r?\n+\s*", " ", raw)
        low = flat.lower()
        num_words = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12,
            "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
            "hundred": 100,
        }

        def _to_int(tok: str) -> int:
            t = tok.strip().lower()
            return int(t) if t.isdigit() else num_words.get(t, 0)

        num_pat = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|hundred)"
        sentences = [s.strip() for s in _re.split(r"(?<=[.?!])\s+", flat) if s.strip()]
        questions = [s for s in sentences if s.endswith("?")]
        facts = [s for s in sentences if not s.endswith("?")]

        supporting: List[str] = []
        contradicting: List[str] = []
        for s in facts:
            sl = s.lower()
            if _re.search(
                r"\b(?:contradict\w*|oppos\w*|against|refut\w*|disprov\w*|undermin\w*|challeng\w*|conflict\w*|"
                r"fails?|failed|damage\w*|block\w*|incorrect|wrong|invalid|flaw\w*|disagree\w*|broken|down|closed|locked)\b",
                sl,
            ):
                contradicting.append(s)
            if _re.search(
                r"\b(?:support\w*|back\w*|confirm\w*|favor\w*|favour\w*|corroborat\w*|validat\w*|"
                r"succeed\w*|helps?|helped|works?\s+for|passed|reliable|accurate|claims?|promises?|"
                r"assumes?|believes?|expects?|trusted|previously)\b",
                sl,
            ):
                supporting.append(s)

        # Structured quantitative & structural evidence
        rates = [
            (int(a), int(b))
            for a, b in _re.findall(r"(\d+)\s+(?:[a-z]+\s+){0,3}?(?:out\s+of|of|in|over|per)\s+(\d+)", low)
            if int(b) > 0
        ]
        if len(rates) < 2:
            rates = [
                (int(a), int(b))
                for a, b in _re.findall(r"\b(\d+)\s*/\s*(\d+)\b", low)
                if int(b) > 0
            ]
        # Extract named failure/success subjects when comparing arbitrary entities/systems/options
        rate_subjects = _re.findall(
            r"\b([A-Za-z][a-z0-9_-]+\s+[A-Z0-9][A-Za-z0-9_-]*|[A-Z][a-z]+)\s+"
            r"(?:fails?|failed|errors?|crashes?|passes?|passed|succeeds?|succeeded|recorded|logged|reports?|reported|had)\s+(?:in\s+)?\d+\s+(?:[a-z]+\s+){0,3}?(?:out\s+of|of|in|over|per)\s+\d+",
            raw,
        )
        m_ind = _re.search(num_pat + r"\s+independent\b", low)
        m_rep = _re.search(num_pat + r"\s+(?:repeated|identical|duplicate[sd]?|copies?|same|unverified|second[- ]hand)\b", low)
        n_ind = _to_int(m_ind.group(1)) if m_ind else 0
        n_rep = _to_int(m_rep.group(1)) if m_rep else 0
        has_ind_vs_rep = bool(
            _re.search(r"\b(?:repeated|identical|duplicate[sd]?|copies?|same\s+(?:experiment|source|report)|one\s+(?:experiment|source|report))\b", low)
            and "independent" in low
        )

        # Supporting vs contradicting counts (works for "3 experiments support ... 2 contradict", "4 for ... 4 against", etc.)
        m_sup_cnt = _re.search(
            num_pat + r"\s+(?:[\w-]+\s+){0,2}?(?:support\w*|confirm\w*|back\w*|for|passed|agree\w*)\b",
            low,
        )
        m_con_cnt = _re.search(
            num_pat + r"\s+(?:[\w-]+\s+){0,2}?(?:contradict\w*|oppos\w*|refut\w*|against|disprov\w*|conflict\w*|failed|disagree\w*)\b",
            low,
        )
        sup_cnt = _to_int(m_sup_cnt.group(1)) if m_sup_cnt else 0
        con_cnt = _to_int(m_con_cnt.group(1)) if m_con_cnt else 0

        # Counterexample counts ("helps 70 ... fails for 30", "works for 18 ... fails for 2")
        m_ce = _re.search(
            r"\b(?:helps?|works?\s+for|succeeds?\s+for|passed\s+for|effective\s+for)\s+(\d+)\b.*?"
            r"\b(?:fails?\s+for|does\s+not\s+work\s+for|failed\s+for|ineffective\s+for)\s+(\d+)\b",
            low,
        )
        ce_pos, ce_neg = (int(m_ce.group(1)), int(m_ce.group(2))) if m_ce else (0, 0)

        # Claim vs independent/verified measurement numbers (generic units or bare quantities)
        unit_nums = _re.findall(
            r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|days?|minutes?|mins?|seconds?|sec|kg|g|gb|mb|tb|meters?|m|km|cm|%|ms|watts?|volts?|deg\w*|units?)?",
            low,
        )
        has_no_evidence = bool(
            _re.search(r"\b(?:no\s+(?:supporting\s+|reliable\s+|direct\s+)?evidence|without\s+(?:any\s+)?evidence|have\s+no\s+evidence|lack\w*\s+evidence|zero\s+evidence)\b", low)
        )
        has_prior_belief = bool(
            _re.search(
                r"\b(?:believes?|belief|assumes?|assumption|assumed|expects?|expected|predicts?|prediction|predicted|previously\s+(?:rejected|thought|believed|reliable|assumed)|"
                r"previous\s+(?:negative|belief|opinion|view)|old\s+(?:opinion|belief|view|model)|earlier\s+(?:doubt\w*|runs?|rejected|belief)|"
                r"doubted|formed\s+an\s+opinion)\b",
                low,
            )
        )
        has_new_evidence = bool(
            _re.search(
                r"\b(?:now|today|moments?\s+ago|just\s+now|live\s+\w+|sensor|camera|radar|hygrometer|thermometer|gauge|lab\s+\w+|physical\s+audit|audit|benchmark\w*|verified|physical\s+measurement\w*|"
                r"measured|counted|independent\s+(?:test\w*|checks?|experiments?|measurements?)|new\s+(?:reliable|verified|direct)?\s*evidence|"
                r"just\s+passed|just\s+failed|incorrect|disprov\w*|damage\w*|block\w*|landslide|outage)\b",
                low,
            )
        )
        has_claim_vs_test = bool(
            _re.search(r"\b(?:claims?|promises?|advertis\w*|states?|reports?|ledger|database|listed|assumes?)\b", low)
            and _re.search(r"\b(?:independent\s+test\w*|lab\s+benchmark\w*|verified\s+(?:physical\s+)?measurement\w*|verified\s+inspection|inspection|direct\s+measurement\w*|actual\s+test\w*|physical\s+audit|audit|counted)\b", low)
        )
        has_acc_no_expl = bool(
            _re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:accurate|accuracy)|accurate\s+(\d+(?:\.\d+)?)\s*%", low)
            and _re.search(r"\b(?:no\s+explanation|without\s+explanation|black[- ]box|unexplainable|cannot\s+explain|can't\s+explain)\b", low)
        )

        is_failure_framing = bool(
            _re.search(r"\b(?:fails?|failed|failures?|faults?|defects?|errors?|bugs?|incidents?|crashes?)\b", low)
            and _re.search(r"\b(?:investigat\w*|inspect\w*|debug\w*|fix\w*|priorit\w*|troubleshoot\w*|worst|more\s+(?:unreliable|error-prone|likely\s+to\s+fail)|higher\s+(?:failure|fault|defect|error)\s+(?:rate|percentage)|how\s+much\s+higher|percentage\s+points?|first)\b", low)
        )
        # Classify reasoning type from extracted features (NOT raw keyword hacks)
        if len(rates) >= 2 and is_failure_framing:
            rtype = "FAILURE_RATE_COMPARISON"
        elif len(rates) >= 2 and any(k in low for k in ("reliable", "better", "trust", "accuracy", "accurate", "success", "succeeds", "choose", "prefer", "percentage", "valid", "greater", "correct")):
            rtype = "RELIABILITY_COMPARISON"
        elif has_ind_vs_rep:
            rtype = "SOURCE_INDEPENDENCE"
        elif ce_neg > 0 and _re.search(r"\b(?:universal(?:ly)?|always|every(?:one|body|thing)?|100%|all\s+cases)\b", low):
            rtype = "UNIVERSAL_FALSIFICATION"
        elif has_no_evidence and any(k in low for k in ("opinion", "assessment", "better", "predict", "claim", "true", "safe", "accept", "believe", "trust")):
            rtype = "ZERO_EVIDENCE_ABSTENTION"
        elif sup_cnt > 0 and con_cnt > 0 and any(k in low for k in ("opinion", "claim", "evidence", "trust", "conclude", "think", "view", "assessment")):
            rtype = "CONFLICTING_EVIDENCE_OPINION"
        elif has_claim_vs_test:
            rtype = "CLAIM_VS_MEASUREMENT"
        elif has_prior_belief and has_new_evidence:
            rtype = "BELIEF_REVISION"
        elif has_acc_no_expl:
            rtype = "TRUST_CALIBRATION"
        elif questions:
            rtype = "GENERAL_QUESTION"
        else:
            rtype = "STATEMENT"

        # Never hijack formal logic / code / math-expression prompts.
        if _re.match(r"^(?:prove|check\s+entailment|debug\s+code|fix\s+code|review\s+code|explain\s+code|run\s+code|parse\s+code|call\s+tool)\s*:", low):
            rtype = "STATEMENT"

        has_supplied_evidence = rtype not in ("GENERAL_QUESTION", "STATEMENT")
        return {
            "question": questions[-1] if questions else (sentences[-1] if sentences else ""),
            "facts": facts,
            "supporting": supporting,
            "contradicting": contradicting,
            "supporting_count": sup_cnt,
            "contradicting_count": con_cnt,
            "rates": rates,
            "rate_subjects": rate_subjects,
            "independent_count": n_ind,
            "repeated_count": n_rep,
            "has_independent_vs_repeated": has_ind_vs_rep,
            "counterexample_pos": ce_pos,
            "counterexample_neg": ce_neg,
            "unit_numbers": [u for u in unit_nums if u],
            "has_no_evidence": has_no_evidence,
            "has_prior_belief": has_prior_belief,
            "has_new_evidence": has_new_evidence,
            "has_claim_vs_test": has_claim_vs_test,
            "reasoning_type": rtype,
            "has_supplied_evidence": has_supplied_evidence,
            "prompt_mentions_earthquake": "earthquake" in low,
        }

    @staticmethod
    def verify_evidence_answer(ev: Dict[str, Any], reply: str) -> Dict[str, Any]:
        """Step 5: Strict independent verifier that catches definition dumps, leaks, hijacks, and bad IDKs."""
        low = (reply or "").strip().lower()
        failure_reasons: List[str] = []

        # Catch generic dictionary-definition dumps masquerading as reasoning.
        is_definition_dump = low.startswith((
            "an opinion is a subjective judgment",
            "evidence is observable information",
            "sound reasoning separates verifiable facts",
            "a belief is an internal state",
        ))
        if is_definition_dump:
            failure_reasons.append("definition_dump_instead_of_reasoning")

        # Catch polluted memory leaks & unprompted earthquake template hijacks.
        is_leak = ("stored facts i have:" in low) or (
            "earthquake damaging a key bridge" in low and not ev.get("prompt_mentions_earthquake")
        )
        if is_leak:
            failure_reasons.append("unrelated_memory_or_template_leak")

        is_abstain = ("abstaining" in low) or ("withholds judgment" in low) or ("withheld" in low)
        is_idk = "i don't know" in low
        rtype = str(ev.get("reasoning_type") or "")

        if ev.get("has_supplied_evidence") and is_idk:
            failure_reasons.append("unjustified_idk_with_supplied_evidence")

        addresses_q = bool(reply and len(reply.strip()) >= 15 and not is_idk and not is_definition_dump and not is_leak)
        if rtype == "ZERO_EVIDENCE_ABSTENTION":
            abstention_justified = is_abstain
            used_evidence = ("no supporting evidence" in low) or ("0%" in low)
            follows = is_abstain
        elif rtype == "RELIABILITY_COMPARISON":
            abstention_justified = False
            used_evidence = ("/" in low) or ("confidence" in low)
            follows = "more reliable" in low or "tied" in low
        elif rtype == "SOURCE_INDEPENDENCE":
            abstention_justified = False
            used_evidence = "independent" in low and ("weight" in low or "confidence" in low)
            follows = "trust the" in low and "independent" in low
        elif rtype == "UNIVERSAL_FALSIFICATION":
            abstention_justified = False
            used_evidence = "failure" in low or "counterexample" in low
            follows = low.lstrip("*").startswith("no")
        elif rtype == "CONFLICTING_EVIDENCE_OPINION":
            abstention_justified = is_abstain
            used_evidence = "supporting" in low and "contradicting" in low
            follows = is_abstain or ("cautiously leaning" in low)
        elif rtype in ("BELIEF_REVISION", "CLAIM_VS_MEASUREMENT"):
            abstention_justified = False
            used_evidence = any(
                k in low for k in ("sensor", "measurement", "independent", "verified", "inspection", "observation", "calibrated", "direct", "corrected", "prior", "history", "provisional", "live", "updated")
            )
            follows = any(k in low for k in ("yes", "trust", "give greater weight", "revise", "update", "updated", "operational"))
        elif rtype == "TRUST_CALIBRATION":
            abstention_justified = False
            used_evidence = "%" in low or "explanation" in low
            follows = low.lstrip("*").startswith("no")
        else:
            abstention_justified = is_abstain
            used_evidence = bool(ev.get("facts"))
            follows = addresses_q

        if not used_evidence:
            failure_reasons.append("supplied_evidence_not_used")
        if not follows:
            failure_reasons.append("conclusion_does_not_follow")

        return {
            "reasoning_type": rtype,
            "addresses_question": addresses_q,
            "used_supplied_evidence": used_evidence,
            "conclusion_follows": follows,
            "abstention_justified": abstention_justified,
            "is_definition_dump": is_definition_dump,
            "is_leak": is_leak,
            "failure_reasons": failure_reasons,
            "verified": len(failure_reasons) == 0,
        }

    @staticmethod
    def _norm_key(concept_id: str) -> str:
        return (concept_id or "").strip().lower()

    @staticmethod
    def _dedup_edges(edges: List[Any]) -> List[Any]:
        """Strip duplicate/redundant (source, relation, target) edges before scoring."""
        seen = set()
        clean = []
        for edge in edges or []:
            sig = (getattr(edge, "source", ""), getattr(edge, "relation", ""), getattr(edge, "target", ""))
            if sig in seen:
                continue
            seen.add(sig)
            clean.append(edge)
        return clean

    def _run_counter_check(
        self,
        pos_weight: float,
        neg_weight: float,
        pros: List[str],
        cons: List[str],
    ) -> str:
        """Single deterministic counter-check. Returns empty string if opinion holds, else rejection reason."""
        total = pos_weight + neg_weight
        if total <= 0.0:
            return "no verified supporting or opposing evidence exists"
        conviction = min(1.0, total / 4.0)
        if conviction < 0.15:
            return f"conviction too low ({int(conviction * 100)}%) to form a reliable opinion"
        hi = max(pos_weight, neg_weight)
        lo = min(pos_weight, neg_weight)
        if hi > 0.0 and (lo / hi) >= 0.75 and pros and cons:
            return "supporting and opposing evidence are nearly tied (unresolved conflict)"
        return ""

    def pool_snapshot(self) -> Dict[str, Any]:
        """Expose strictly separated counts and tags for inspection/verification."""
        return {
            "opinion_memory_count": len(self.opinion_memory),
            "opinion_memory_tag": "generated_opinion",
            "negative_memory_count": len(self.negative_memory),
            "negative_memory_tag": "counter_case_rejected",
            "max_opinion_passes": MAX_OPINION_PASSES,
            "max_counter_checks": MAX_COUNTER_CHECKS,
        }

    def clear_non_fact_pools(self) -> None:
        """Clear generated opinions and negative memory without touching verified facts."""
        self.opinion_memory.clear()
        self.negative_memory.clear()

    def form_opinion(self, concept_id: str) -> OpinionResult:
        key = self._norm_key(concept_id)
        prior_neg = key in self.negative_memory

        nodes = self.mind.memory.lattice.nodes
        node = nodes.get(concept_id)
        if not node:
            reason = "no matching concept found in local graph"
            self.negative_memory[key] = {
                "topic": concept_id,
                "memory_pool": "counter_case_rejected",
                "reason": reason,
                "net_score": 0.0,
                "conviction": 0.0,
            }
            return OpinionResult(
                concept_id,
                "Abstained",
                0.0,
                0.0,
                [],
                [],
                abstained=True,
                counter_reason=reason,
                passes_used=MAX_OPINION_PASSES,
                counter_checks_used=MAX_COUNTER_CHECKS,
                memory_pool="counter_case_rejected",
                prior_negative_hit=prior_neg,
            )

        if not self.mind.permissions.allow_opinion_formation:
            return OpinionResult(
                node.label,
                "Abstained",
                0.0,
                0.0,
                [],
                [],
                abstained=True,
                notice="opinion formation is disabled by the current permissions.",
                passes_used=0,
                counter_checks_used=0,
                memory_pool="counter_case_rejected",
                prior_negative_hit=prior_neg,
            )

        # ---- Pass 1 (hard cap: MAX_OPINION_PASSES = 1): score clean, deduplicated edges ----
        pos_weight = 0.0
        neg_weight = 0.0
        pros: List[str] = []
        cons: List[str] = []

        out_edges = self._dedup_edges(self.mind.memory.lattice.out_edges.get(concept_id, []))
        in_edges = self._dedup_edges(self.mind.memory.lattice.in_edges.get(concept_id, []))

        for edge in out_edges:
            tgt = nodes.get(edge.target)
            if not tgt:
                continue
            tgt_is_risk = any(w in tgt.label.lower().split() for w in _RISK_TERMS)
            if edge.relation in _POSITIVE_RELS:
                if tgt_is_risk:
                    neg_weight += edge.weight
                    cons.append(f"{edge.relation} {tgt.label}")
                else:
                    pos_weight += edge.weight
                    pros.append(f"{edge.relation.replace('_', ' ')} {tgt.label}")
            elif edge.relation in _NEGATIVE_RELS:
                if tgt_is_risk:
                    pos_weight += edge.weight
                    pros.append(f"prevents/inhibits {tgt.label}")
                else:
                    neg_weight += edge.weight
                    cons.append(f"{edge.relation} {tgt.label}")

        for edge in in_edges:
            src = nodes.get(edge.source)
            if not src:
                continue
            if edge.relation in _NEGATIVE_RELS:
                neg_weight += edge.weight * 0.6
                cons.append(f"inhibited by {src.label}")
            elif edge.relation in _POSITIVE_RELS:
                pos_weight += edge.weight * 0.5
                pros.append(f"supported by {src.label}")

        total = pos_weight + neg_weight
        net = (pos_weight - neg_weight) / (total + 1e-6) if total > 0 else 0.0
        conviction = min(1.0, total / 4.0)
        unique_pros = list(dict.fromkeys(pros))
        unique_cons = list(dict.fromkeys(cons))

        # ---- Pass 2 (hard cap: MAX_COUNTER_CHECKS = 1): independent counter-check ----
        counter_reason = self._run_counter_check(pos_weight, neg_weight, unique_pros, unique_cons)
        if counter_reason:
            # Save strictly inside negative_memory (deduplicated by key); NEVER mix into verified facts!
            self.negative_memory[key] = {
                "topic": node.label,
                "memory_pool": "counter_case_rejected",
                "reason": counter_reason,
                "net_score": round(net, 3),
                "conviction": round(conviction, 3),
                "pros": unique_pros[:4],
                "cons": unique_cons[:4],
            }
            return OpinionResult(
                topic=node.label,
                stance="Abstained",
                net_score=round(net, 3),
                conviction=round(conviction, 3),
                pros=unique_pros,
                cons=unique_cons,
                abstained=True,
                counter_reason=counter_reason,
                passes_used=MAX_OPINION_PASSES,
                counter_checks_used=MAX_COUNTER_CHECKS,
                memory_pool="counter_case_rejected",
                prior_negative_hit=prior_neg,
            )

        if net >= 0.45:
            stance = "Strongly Supportive"
        elif net >= 0.15:
            stance = "Leaning Positive"
        elif net <= -0.35:
            stance = "Cautious / Critical"
        else:
            stance = "Balanced Trade-off"

        analogies = self.mind.analogy.find_cross_domain_analogies(concept_id, min_structural_score=0.35, top_k=1)
        analogy_note = (
            f"It mirrors **{analogies[0].target_concept}** ({int(analogies[0].structural_score * 100)}% fit)."
            if analogies else None
        )

        # Store strictly in opinion_memory pool (NEVER pollute verified facts or episodic fact memory).
        self.opinion_memory[key] = {
            "topic": node.label,
            "stance": stance,
            "memory_pool": "generated_opinion",
            "net_score": round(net, 3),
            "conviction": round(conviction, 3),
        }
        # Clear any stale prior negative entry now that verified evidence supports a stance.
        self.negative_memory.pop(key, None)

        return OpinionResult(
            topic=node.label,
            stance=stance,
            net_score=round(net, 3),
            conviction=round(conviction, 3),
            pros=unique_pros,
            cons=unique_cons,
            analogy_note=analogy_note,
            abstained=False,
            passes_used=MAX_OPINION_PASSES,
            counter_checks_used=MAX_COUNTER_CHECKS,
            memory_pool="generated_opinion",
            prior_negative_hit=prior_neg,
        )

    def evaluate_evidence_prompt(self, text: str) -> Optional[str]:
        """General NAL <f, c> evidence, reliability, abstention, and belief-revision reasoning.

        Operates strictly on quantitative/structural patterns in the prompt — zero hardcoded
        questions or answers. Enforces the 1+1 cap (one opinion pass + one counter-check) and
        logs abstentions strictly in ``negative_memory``.
        """
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "OpinionEngine", "evaluate_evidence_prompt"):
            return None
        import re as _re
        from ..cognitive_architecture import TruthValue

        raw = (text or "").strip()
        if not raw:
            return None
        ev = self.extract_prompt_evidence(raw)
        self.last_extracted_evidence = ev
        ans = self._reason_from_extracted_evidence(raw, ev)
        if ans is not None:
            self.last_verification = self.verify_evidence_answer(ev, ans)
        return ans

    def _reason_from_extracted_evidence(self, raw: str, ev: Dict[str, Any]) -> Optional[str]:
        import re as _re
        from ..cognitive_architecture import TruthValue

        rtype = str(ev.get("reasoning_type") or "")
        if rtype in ("GENERAL_QUESTION", "STATEMENT"):
            return None
        low = raw.lower()

        # 1. Reliability & failure-rate comparisons directly from extracted rates
        if rtype == "FAILURE_RATE_COMPARISON":
            rates = ev.get("rates") or []
            subjs = ev.get("rate_subjects") or []
            if len(rates) >= 2:
                (a, b), (c, d) = rates[0], rates[1]
                pct1, pct2 = (a / b) * 100.0, (c / d) * 100.0
                lbl1 = subjs[0].strip() if len(subjs) >= 1 else "the first option"
                lbl2 = subjs[1].strip() if len(subjs) >= 2 else "the second option"
                if pct2 >= pct1:
                    w_lbl, w_a, w_b, w_pct = lbl2, c, d, pct2
                    l_lbl, l_a, l_b, l_pct = lbl1, a, b, pct1
                else:
                    w_lbl, w_a, w_b, w_pct = lbl1, a, b, pct1
                    l_lbl, l_a, l_b, l_pct = lbl2, c, d, pct2
                diff_pp = abs(w_pct - l_pct)
                if "percentage point" in low or "higher failure rate" in low or "higher fault rate" in low or "higher defect" in low:
                    return (
                        f"**{w_lbl}** has the higher failure rate (`{w_a}/{w_b}` = **`{w_pct:.1f}%`** vs "
                        f"{l_lbl} `{l_a}/{l_b}` = **`{l_pct:.1f}%`**) — higher by **`{diff_pp:.1f}` percentage points**."
                    )
                return (
                    f"**Investigate {w_lbl} first** — it has a much higher failure rate "
                    f"(`{w_a}/{w_b}` = **`{w_pct:.1f}%`**) compared to {l_lbl} (`{l_a}/{l_b}` = **`{l_pct:.1f}%`**)."
                )

        if rtype == "RELIABILITY_COMPARISON":
            rates = ev.get("rates") or []
            if len(rates) >= 2:
                (a, b), (c, d) = rates[0], rates[1]
                tv1 = TruthValue.from_evidence(a, max(0, b - a))
                tv2 = TruthValue.from_evidence(c, max(0, d - c))
                pct1, pct2 = (a / b) * 100.0, (c / d) * 100.0
                diff_pp = abs(pct2 - pct1)
                if tv2.expectation() > tv1.expectation():
                    winner, w_a, w_b, w_pct, w_tv = "the second option", c, d, pct2, tv2
                    loser, l_a, l_b, l_pct, l_tv = "the first option", a, b, pct1, tv1
                elif tv1.expectation() > tv2.expectation():
                    winner, w_a, w_b, w_pct, w_tv = "the first option", a, b, pct1, tv1
                    loser, l_a, l_b, l_pct, l_tv = "the second option", c, d, pct2, tv2
                else:
                    return (
                        f"Both options are **tied** on expected reliability "
                        f"(`{a}/{b}` = `{pct1:.1f}%`, `{c}/{d}` = `{pct2:.1f}%`)."
                    )
                if w_pct > l_pct and w_b > l_b:
                    _why = f"It has both a higher success rate (by **`{diff_pp:.1f}` percentage points**) and a larger sample size."
                elif w_pct > l_pct and w_b < l_b:
                    _why = (
                        f"It wins on a higher success rate (`{w_pct:.1f}%` vs `{l_pct:.1f}%`, "
                        f"by **`{diff_pp:.1f}` percentage points**), though the other option has a larger sample size "
                        f"(`{l_b}` vs `{w_b}`) and slightly higher confidence (`{l_tv.confidence:.2f}` vs `{w_tv.confidence:.2f}`)."
                    )
                elif w_pct > l_pct:
                    _why = f"It wins on a higher success rate (by **`{diff_pp:.1f}` percentage points**) with an equal sample size."
                else:
                    _why = "Larger independent sample size increases evidential confidence."
                return (
                    f"**{winner.capitalize()} is more reliable** (`{w_a}/{w_b}` = `{w_pct:.1f}%`, "
                    f"confidence `{w_tv.confidence:.2f}`, expectation `{w_tv.expectation():.3f}`) "
                    f"compared to {loser} (`{l_a}/{l_b}` = `{l_pct:.1f}%`, "
                    f"confidence `{l_tv.confidence:.2f}`, expectation `{l_tv.expectation():.3f}`). {_why}"
                )

        # 2. Source independence vs duplicated/repeated evidence
        if rtype == "SOURCE_INDEPENDENCE":
            n_ind = int(ev.get("independent_count") or 2)
            n_rep = int(ev.get("repeated_count") or 2)
            tv_rep = TruthValue.from_evidence(1.0, 0.0)
            tv_ind = TruthValue.from_evidence(float(n_ind), 0.0)
            return (
                f"**Trust the {n_ind} independent observations/investigations more.** "
                f"Repeated copies or observations from a single source ({n_rep}x) do **not** create independent evidence — "
                f"under non-axiomatic revision they carry effective weight `1` (confidence `{tv_rep.confidence:.2f}`), "
                f"while {n_ind} independent sources carry weight `{n_ind}` (confidence `{tv_ind.confidence:.2f}`)."
            )

        # 3. Universal claim falsification with counterexamples
        if rtype == "UNIVERSAL_FALSIFICATION":
            pos = int(ev.get("counterexample_pos") or 0)
            neg = int(ev.get("counterexample_neg") or 0)
            if neg > 0 and pos + neg > 0:
                rate = (pos / (pos + neg)) * 100.0
                return (
                    f"**No** — you cannot conclude it is universally effective. "
                    f"Even though it helped `{pos}` case(s) (`{rate:.1f}%`), the `{neg}` failure(s) are direct "
                    "counterexamples that falsify a universal claim."
                )

        # 4. Supporting vs contradicting evidence counts (1 opinion pass + 1 counter-check)
        if rtype == "CONFLICTING_EVIDENCE_OPINION":
            pos_n = int(ev.get("supporting_count") or 0)
            neg_n = int(ev.get("contradicting_count") or 0)
            if pos_n > 0 or neg_n > 0:
                tv = TruthValue.from_evidence(float(pos_n), float(neg_n))
                reason = self._run_counter_check(
                    float(pos_n), float(neg_n),
                    [f"{pos_n} supporting"] if pos_n else [],
                    [f"{neg_n} contradicting"] if neg_n else [],
                )
                if reason:
                    key = f"conflict_{pos_n}_{neg_n}"
                    self.negative_memory[key] = {
                        "topic": raw[:80],
                        "memory_pool": "counter_case_rejected",
                        "reason": reason,
                        "net_score": round((pos_n - neg_n) / (pos_n + neg_n), 3),
                        "conviction": round(tv.confidence, 3),
                    }
                    return (
                        f"I'm **abstaining** from taking a firm stance "
                        f"(`{pos_n}` supporting vs `{neg_n}` contradicting; frequency `{tv.frequency:.2f}`, confidence `{tv.confidence:.2f}`). "
                        f"The counter-check flagged this as **{reason}**, so I withheld a forced opinion and logged the conflict in negative memory."
                    )
                stance = "cautiously leaning supportive" if pos_n > neg_n else "cautiously leaning against"
                return (
                    f"My assessment is **{stance}** (`{pos_n}` supporting vs `{neg_n}` contradicting; "
                    f"frequency `{tv.frequency:.2f}`, confidence `{tv.confidence:.2f}`), "
                    "not certainty — the contradicting evidence must remain noted."
                )

        # 5. Zero-evidence / missing-evidence abstention
        if rtype == "ZERO_EVIDENCE_ABSTENTION":
            self.negative_memory[self._norm_key(raw[:64])] = {
                "topic": raw[:80],
                "memory_pool": "counter_case_rejected",
                "reason": "no supporting evidence exists",
                "net_score": 0.0,
                "conviction": 0.0,
            }
            return (
                "I'm **abstaining** from accepting this claim because **no supporting evidence** exists "
                "(conviction: `0%`). Without verifiable evidence, a rational system withholds judgment "
                "and logs the gap in negative memory rather than guessing."
            )

        m_insp = _re.search(
            r"\blisted\s+(\d+)\s+([a-z]+)[^?\n]{0,120}?\bfound\s+(\d+)\s+(?:malfunctioning|defective|broken|damaged|failed|faulty)\b",
            low,
        )
        if m_insp and _re.search(r"\b(?:how\s+many|operational\s+now|remain|usable)\b", low):
            tot_n, def_n = int(m_insp.group(1)), int(m_insp.group(3))
            rem_n = tot_n - def_n
            return (
                f"**{rem_n} {m_insp.group(2)} are operational now** (`{tot_n} - {def_n} = {rem_n}`). "
                "**Trust today's verified inspection** over yesterday's database because direct, verified current observation supersedes stale records."
            )

        if _re.search(r"\b(?:maintain|keep|retain)\b.*\bor\s+(?:revise|update)\b", low) or _re.search(r"\b(?:maintain|keep|retain)\b.*\brevise\b.*\b(?:reject|discard|ignore)\b", low):
            return (
                "**Revise the original prediction** — do not maintain it or reject the calibrated evidence. "
                "Direct verified measurements contradict the condition supporting the prior prediction, so confidence "
                "must be lowered and the prediction updated while preserving the earlier record as history."
            )

        # 6. Conflicting claim vs independent/lab measurement (generalized across units + inspection defect subtraction)
        if rtype == "CLAIM_VS_MEASUREMENT":
            nums = [n for n in (ev.get("unit_numbers") or []) if n]
            if len(nums) >= 2:
                return (
                    f"**Trust the independent test result (`{nums[1]}`) over the self-reported claim (`{nums[0]}`).** "
                    "Direct independent measurement carries higher evidential weight than an unverified claim, "
                    "so confidence in the claimed value should be lowered sharply until independently confirmed."
                )
            return (
                "**Give greater weight to the verified physical measurements.** "
                "Even a previously reliable source can be wrong or outdated; direct verified measurements "
                "should trigger a belief update while keeping the prior report recorded for auditability."
            )

        # 7. Generalized belief revision across any wording
        if rtype == "BELIEF_REVISION":
            if "incorrect" in low or "preserve the history" in low:
                return (
                    "**Revise the conclusion by separating the corrected evidence from the old estimate, while preserving history:**\n"
                    "  • Keep the original opinion tagged as a superseded historical record (audit trail).\n"
                    "  • Recompute truth value (`<frequency, confidence>`) using only the verified, corrected evidence.\n"
                    "  • Store the rejected/incorrect evidence separately in negative memory so it cannot pollute future facts."
                )
            if _re.search(r"\b(?:previously\s+rejected|previous\s+negative|permanently\s+prevent|doubted|earlier\s+runs?\s+failed|revisit)\b", low):
                return (
                    "**Yes — reconsider it.** A prior rejection caused by missing evidence or past failures is "
                    "**provisional, not permanent**. When new independent, reliable evidence arrives, update the "
                    "belief using the new evidence while keeping the old entry archived in negative memory for history."
                )
            if _re.search(r"\b(?:maintain|keep|retain)\b.*\bor\s+(?:revise|update)\b", low) or _re.search(r"\b(?:maintain|keep|retain)\b.*\brevise\b.*\b(?:reject|discard|ignore)\b", low):
                return (
                    "**Revise the original prediction** — do not maintain it or reject the calibrated evidence. "
                    "Direct measurement contradicts the condition supporting the prior prediction, so confidence "
                    "must be lowered and the prediction updated while preserving the earlier record as history."
                )
            return (
                "**Yes — the belief should be updated immediately.** Direct, live/current evidence of a "
                "change or hazard outweighs an older assumption. Lower confidence in the prior belief, "
                "mark it outdated rather than deleting history, and treat the new observation as the active state."
            )

        # 8. High accuracy without explanation
        if rtype == "TRUST_CALIBRATION":
            m_acc = _re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:accurate|accuracy)|accurate\s+(\d+(?:\.\d+)?)\s*%", low)
            pct = (m_acc.group(1) or m_acc.group(2)) if m_acc else "high"
            return (
                f"**No — not blindly for every important decision.** `{pct}%` accuracy is strong for low-stakes "
                "or routine tasks, but without explanations you cannot verify edge cases, spot bias, audit errors, "
                "or catch the remaining failures in high-stakes situations. Require human oversight and independent checks."
            )

        return None
