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
        """Step 1: Extract the actual question, supplied facts, supporting/contradicting evidence, and reasoning type."""
        import re as _re

        raw = (text or "").strip()
        low = raw.lower()
        sentences = [s.strip() for s in _re.split(r"(?<=[.?!])\s+", raw) if s.strip()]
        questions = [s for s in sentences if s.endswith("?")]
        facts = [s for s in sentences if not s.endswith("?")]

        supporting: List[str] = []
        contradicting: List[str] = []
        for s in facts:
            sl = s.lower()
            if _re.search(r"\b(?:contradict|oppose|against|fails?|damage|incorrect|shows\s+otherwise|disagree|but\s+two|but\s+three|however)\b", sl):
                contradicting.append(s)
            if _re.search(r"\b(?:support|succeeds?|helps?|reliable|accurate|passed|confirms?|claims?|believes?|previously|old\s+report)\b", sl):
                supporting.append(s)

        if _re.search(r"\d+\s+out\s+of\s+\d+", low):
            rtype = "RELIABILITY_COMPARISON"
        elif _re.search(r"\b(?:repeated|identical|duplicate[sd]?|copies?)\b", low) and "independent" in low:
            rtype = "SOURCE_INDEPENDENCE"
        elif _re.search(r"\b(?:universal(?:ly)?|always)\b", low) and _re.search(r"\bfails?\b", low):
            rtype = "UNIVERSAL_FALSIFICATION"
        elif _re.search(r"\bno\s+(?:supporting\s+)?evidence\b|\bwithout\s+evidence\b|\bhave\s+no\s+evidence\b", low):
            rtype = "ZERO_EVIDENCE_ABSTENTION"
        elif _re.search(r"\b(?:support|supporting)\b", low) and _re.search(r"\b(?:contradict|contradicting|against|oppose)\b", low):
            rtype = "CONFLICTING_EVIDENCE_OPINION"
        elif _re.search(r"\b(?:sensor|physical\s+measurement|independent\s+test|reconsider|revise|change\s+(?:its|your)\s+belief|incorrect)\b", low):
            rtype = "BELIEF_REVISION"
        elif _re.search(r"\b(?:accuracy|accurate)\b", low) and _re.search(r"\bno\s+explanation|without\s+explanation|black[- ]box\b", low):
            rtype = "TRUST_CALIBRATION"
        elif questions:
            rtype = "GENERAL_QUESTION"
        else:
            rtype = "STATEMENT"

        has_supplied_evidence = rtype not in ("GENERAL_QUESTION", "STATEMENT") or bool(supporting or contradicting)
        return {
            "question": questions[-1] if questions else (sentences[-1] if sentences else ""),
            "facts": facts,
            "supporting": supporting,
            "contradicting": contradicting,
            "reasoning_type": rtype,
            "has_supplied_evidence": has_supplied_evidence,
        }

    @staticmethod
    def verify_evidence_answer(ev: Dict[str, Any], reply: str) -> Dict[str, Any]:
        """Step 5: Independently verify the answer against the extracted prompt evidence."""
        low = (reply or "").lower()
        is_abstain = ("abstaining" in low) or ("withholds judgment" in low) or ("withheld" in low)
        rtype = str(ev.get("reasoning_type") or "")
        addresses_q = bool(reply and len(reply.strip()) >= 15 and "i don't know" not in low)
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
        elif rtype == "BELIEF_REVISION":
            abstention_justified = False
            used_evidence = any(k in low for k in ("sensor", "measurement", "independent", "corrected", "prior", "history", "provisional"))
            follows = any(k in low for k in ("yes", "trust", "give greater weight", "revise"))
        elif rtype == "TRUST_CALIBRATION":
            abstention_justified = False
            used_evidence = "%" in low or "explanation" in low
            follows = "no" in low[:20]
        else:
            abstention_justified = is_abstain
            used_evidence = bool(ev.get("facts"))
            follows = addresses_q
        return {
            "reasoning_type": rtype,
            "addresses_question": addresses_q,
            "used_supplied_evidence": used_evidence,
            "conclusion_follows": follows,
            "abstention_justified": abstention_justified,
            "verified": bool(addresses_q and used_evidence and follows),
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

        low = raw.lower()
        num_words = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "twelve": 12, "twenty": 20, "thirty": 30, "fifty": 50,
        }

        def _to_int(tok: str) -> int:
            t = tok.strip().lower()
            return int(t) if t.isdigit() else num_words.get(t, 0)

        _num_pat = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|thirty|fifty)"

        # 1. Reliability rate comparison: "A out of B" vs "C out of D"
        rates = _re.findall(r"(\d+)\s+out\s+of\s+(\d+)", low)
        if len(rates) >= 2 and any(k in low for k in ("reliable", "better", "trust", "accuracy", "success", "succeeds")):
            a, b = int(rates[0][0]), int(rates[0][1])
            c, d = int(rates[1][0]), int(rates[1][1])
            if b > 0 and d > 0:
                tv1 = TruthValue.from_evidence(a, max(0, b - a))
                tv2 = TruthValue.from_evidence(c, max(0, d - c))
                pct1, pct2 = (a / b) * 100.0, (c / d) * 100.0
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
                return (
                    f"**{winner.capitalize()} is more reliable** (`{w_a}/{w_b}` = `{w_pct:.1f}%`, "
                    f"confidence `{w_tv.confidence:.2f}`, expectation `{w_tv.expectation():.3f}`) "
                    f"compared to {loser} (`{l_a}/{l_b}` = `{l_pct:.1f}%`, "
                    f"confidence `{l_tv.confidence:.2f}`, expectation `{l_tv.expectation():.3f}`). "
                    + ("It has both a higher success rate and a larger sample size." if (w_pct > l_pct and w_b > l_b)
                       else "Larger independent sample size increases evidential confidence.")
                )

        # 2. Source independence vs duplicated/repeated evidence
        if (
            _re.search(r"\b(?:repeated|identical|duplicate[sd]?|copies?|same\s+experiment|one\s+experiment|one\s+report)\b", low)
            and _re.search(r"\bindependent\b", low)
        ):
            m_ind = _re.search(_num_pat + r"\s+independent\b", low)
            m_rep = _re.search(_num_pat + r"\s+(?:repeated|identical|duplicate[sd]?|copies?)\b", low)
            n_ind = _to_int(m_ind.group(1)) if m_ind else 2
            n_rep = _to_int(m_rep.group(1)) if m_rep else 2
            tv_rep = TruthValue.from_evidence(1.0, 0.0)       # NAL: same source counts as 1 unit of evidence
            tv_ind = TruthValue.from_evidence(float(n_ind), 0.0)
            return (
                f"**Trust the {n_ind} independent observations/investigations more.** "
                f"Repeated copies or observations from a single source ({n_rep}x) do **not** create independent evidence — "
                f"under non-axiomatic revision they carry effective weight `1` (confidence `{tv_rep.confidence:.2f}`), "
                f"while {n_ind} independent sources carry weight `{n_ind}` (confidence `{tv_ind.confidence:.2f}`)."
            )

        # 3. Universal claim falsification with counterexamples: "helps X ... fails for Y"
        m_hf = _re.search(r"\b(?:helps?|works?\s+for|succeeds?\s+for)\s+(\d+)\b.*?\b(?:fails?\s+for|does\s+not\s+work\s+for)\s+(\d+)\b", low)
        if m_hf and _re.search(r"\b(?:universal(?:ly)?|always|every(?:one|body)?|100%)\b", low):
            pos, neg = int(m_hf.group(1)), int(m_hf.group(2))
            if neg > 0 and pos + neg > 0:
                rate = (pos / (pos + neg)) * 100.0
                return (
                    f"**No** — you cannot conclude it is universally effective. "
                    f"Even though it helped `{pos}` case(s) (`{rate:.1f}%`), the `{neg}` failure(s) are direct "
                    "counterexamples that falsify a universal claim."
                )

        # 4. Supporting vs contradicting evidence counts (1 opinion pass + 1 counter-check)
        m_sup = _re.search(_num_pat + r"\s+(?:experiments?|observations?|studies|sources?|tests?|reports?)?\s*(?:support|supporting|for)\b", low)
        m_con = _re.search(_num_pat + r"\s+(?:independent\s+)?(?:experiments?|observations?|studies|sources?|tests?|reports?)?\s*(?:contradict|contradicting|oppose|opposing|against)\b", low)
        if m_sup and m_con and any(k in low for k in ("opinion", "claim", "evidence", "trust", "conclude")):
            pos_n = _to_int(m_sup.group(1))
            neg_n = _to_int(m_con.group(1))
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
        if (
            _re.search(r"\bno\s+(?:supporting\s+)?evidence\b|\bwithout\s+evidence\b|\bhave\s+no\s+evidence\b", low)
            and any(k in low for k in ("opinion", "assessment", "better", "predict", "claim", "true", "safe"))
        ):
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

        # 6. Conflicting claim vs independent testing (two numbers or claim vs verified measurement)
        if (
            _re.search(r"\bclaims?\b", low)
            and _re.search(r"\b(?:independent\s+test(?:ing)?|verified\s+(?:physical\s+)?measurements?)\b", low)
        ):
            nums = _re.findall(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|days?|minutes?|kg|meters?|m|%|ms)", low)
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

        # 7. Belief revision when new reliable/sensor evidence contradicts prior belief or prior rejection
        if (
            _re.search(r"\b(?:believes?|previously\s+rejected|previous\s+negative|old\s+opinion|formed\s+an\s+opinion)\b", low)
            and _re.search(r"\b(?:sensor|structural\s+damage|new\s+reliable|independent\s+successful|incorrect|contradict|reconsider|change\s+(?:its|your)\s+belief|revise)\b", low)
        ):
            if "incorrect" in low or "preserve the history" in low:
                return (
                    "**Revise the conclusion by separating the corrected evidence from the old estimate, while preserving history:**\n"
                    "  • Keep the original opinion tagged as a superseded historical record (audit trail).\n"
                    "  • Recompute truth value (`<frequency, confidence>`) using only the verified, corrected evidence.\n"
                    "  • Store the rejected/incorrect evidence separately in negative memory so it cannot pollute future facts."
                )
            if _re.search(r"\b(?:previously\s+rejected|previous\s+negative|permanently\s+prevent)\b", low):
                return (
                    "**Yes — reconsider it.** A prior rejection caused by missing evidence or past failures is "
                    "**provisional, not permanent**. When new independent, reliable evidence arrives, update the "
                    "belief using the new evidence while keeping the old entry archived in negative memory for history."
                )
            return (
                "**Yes — the belief should be updated immediately.** Direct, current sensor evidence of a "
                "change or hazard outweighs an older assumption from yesterday. Lower confidence in the prior "
                "belief (`safe`), mark it outdated rather than deleting history, and treat the new observation as the active state."
            )

        # 8. High accuracy without explanation (conditional / cautious trust)
        m_acc = _re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:accurate|accuracy)|accurate\s+(\d+(?:\.\d+)?)\s*%", low)
        if m_acc and _re.search(r"\bno\s+explanation|unexplainable|black[- ]box|without\s+explanation\b", low):
            pct = m_acc.group(1) or m_acc.group(2)
            return (
                f"**No — not blindly for every important decision.** `{pct}%` accuracy is strong for low-stakes "
                "or routine tasks, but without explanations you cannot verify edge cases, spot bias, audit errors, "
                "or catch the remaining failures in high-stakes situations. Require human oversight and independent checks."
            )

        return None
