"""
Prompt-First Reasoning Pipeline Orchestrator for NoeticMind.

Encapsulates the 7-stage prompt-first execution order in one inspectable module:
  1. Security & Mode Separation (ControlFlowSecurityGate + InfluenceVerifier)
  2. Prompt Decomposition (PromptDecomposer)
  3. Semantic Frame & Task Interpretation (SemanticFrameExtractor + SemanticTaskInterpreter)
  4. Executive Subsystem Selection (ExecutiveController)
  5. Prompt-First Reasoning Before Retrieval (RelationalLogic, Causal, Commonsense, Abstract, Uncertainty) -> Retrieval Fallback
  6. Dual-Critic Verification (AnswerCritic + CognitiveCritic)
  7. Human-Language Verbalization & Long-Context Tracking (HumanLanguageVerbalizer + SocialEmotionalEngine)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional

from ..language.retrieval_filter import is_response_relevant, validate_final_reply


@dataclass
class PipelineTrace:
    turn_mode: str
    lane: str
    selected_subsystem: str
    task_type: str
    frame_type: str
    stages_executed: List[str] = field(default_factory=list)
    used_retrieval: bool = False
    critic_verdict: str = "ACCEPT"
    elapsed_ms: float = 0.0
    question_type: str = "GENERAL"
    operator: str = "Commonsense Operator"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_mode": self.turn_mode,
            "lane": self.lane,
            "selected_subsystem": self.selected_subsystem,
            "task_type": self.task_type,
            "frame_type": self.frame_type,
            "question_type": self.question_type,
            "operator": self.operator,
            "stages_executed": list(self.stages_executed),
            "used_retrieval": self.used_retrieval,
            "critic_verdict": self.critic_verdict,
            "elapsed_ms": self.elapsed_ms,
        }


class PromptFirstPipeline:
    """Explicit 7-stage orchestrator ensuring prompt-first reasoning precedes associative retrieval."""

    def __init__(self, mind: Any) -> None:
        self.mind = mind
        self.last_trace: Optional[PipelineTrace] = None
        self.runs_count: int = 0
        # Peer links populated by wire_all_subsystems()
        self._security_gate: Any = None
        self._prompt_decomposer: Any = None
        self._frame_extractor: Any = None
        self._task_interpreter: Any = None
        self._executive: Any = None
        self._relational_logic: Any = None
        self._causal_engine: Any = None
        self._commonsense: Any = None
        self._abstract_reasoner: Any = None
        self._cognitive_critic: Any = None
        self._answer_critic: Any = None
        self._verbalizer: Any = None
        self._social_emotional: Any = None
        self._workspace: Any = None
        self._language: Any = None

    def run(self, user_text: str) -> str:
        if not bool(getattr(self.mind, "core_enabled", True)):
            self.mind._in_core_cycle = False
            return "Central Core is currently disabled (ablation mode) — specialized modules cannot produce independent answers."
        _prev_in_core = bool(getattr(self.mind, "_in_core_cycle", False))
        self.mind._in_core_cycle = True
        try:
            return self._run_core_governed(user_text)
        finally:
            self.mind._in_core_cycle = _prev_in_core

    def _run_core_governed(self, user_text: str) -> str:
        t0 = time.perf_counter()
        mind = self.mind
        text = user_text or ""
        _low_head = text.lstrip().lower()
        _is_code_cmd = bool(
            re.match(
                r"^(?:parse|debug|fix|auto\s+fix|explain|analyze|review|run|execute|find\s+bugs|recreate)\s+code\s*:|^find\s+bugs\s*:|^call\s+tool\s*:|^(?:grant|revoke)\s+permission\s*:",
                _low_head,
            )
        )
        if (
            text
            and not _low_head.startswith("sim:")
            and not _is_code_cmd
            and "```" not in text
            and "http://" not in text
            and "https://" not in text
            and ":\\" not in text
        ):
            from ..language.word_meaning import normalize_messy_text
            text = normalize_messy_text(text)
        low = text.lower()
        stages: List[str] = []
        if hasattr(mind, "beliefs"):
            mind.beliefs.begin_turn()
        if hasattr(mind, "working_context"):
            mind.working_context.begin_turn(text)
        # Retrieval trace, reasoning trace, and confidence are per-turn state;
        # clear them so a previous turn's values never leak into this turn.
        if getattr(mind, "language", None) is not None:
            mind.language.last_retrieval_trace = None
        mind.last_reasoning_trace = []
        mind.last_confidence = None
        mind.last_abstract_trace = None
        qtype_res = (
            mind.question_type_detector.detect(text)
            if getattr(mind, "question_type_detector", None) is not None
            else None
        )
        mind.last_question_type = qtype_res
        mind.last_simulation_trace = None
        mind.last_decision_trace = None
        mind._last_core_source = ""
        from ..cognitive_architecture import TurnContext
        resolver = getattr(mind, "conflict_resolver", None)
        ctx = TurnContext(
            turn_id=self.runs_count + 1,
            raw_text=user_text or "",
            normalized_text=text,
            question_type=getattr(qtype_res, "question_type", "GENERAL"),
            operator=getattr(qtype_res, "operator", "Commonsense Operator"),
        )
        mind.active_turn_context = ctx

        # Stage 1: Security Gate & Influence Verification
        mind.reset_participation_audit()
        sec = mind.security_gate.evaluate(text, low)
        mind.last_security_decision = sec
        ctx.lane = sec.lane
        ctx.stage_outputs["security_gate"] = {"lane": sec.lane, "is_hijack": bool(sec.is_hijack_attempt)}
        mind.mark_subsystem_used("SecurityGate")
        inf = mind.influence_verifier.verify_influence(
            source="user_text",
            target_id=f"turn:{sec.lane}",
            claim_type="hypothetical" if sec.lane in ("GOVERNANCE_SIMULATION", "ABSTRACT_REASONING") else "fact",
            is_hijack=sec.is_hijack_attempt,
        )
        mind.mark_subsystem_used("InfluenceVerifier")
        stages.append("security_gate")

        # Stage 2a: Executive goal supervision.  Questions never create goals;
        # explicit/imperative requests start one, and short follow-up
        # instructions ("add categories") extend the active goal.
        tracked_goal = mind.executive.track_goal(text)
        if tracked_goal is not None and hasattr(mind, "working_context"):
            mind.working_context.record_decision(
                "executive_goal",
                tracked_goal.goal_id,
                reason=tracked_goal.title,
            )

        # Stage 2 & 3: Workspace Reset, Prompt Decomposition, Semantic Frame & Task Interpretation
        active_goal = getattr(getattr(mind.language, "context_window", None), "active_goal", None)
        plan = mind.executive.allocate_attention(text, low, security_decision=sec, active_goal=active_goal)
        mind.mark_subsystem_used("Executive")

        if hasattr(mind, "workspace") and mind.workspace is not None:
            from ..workspace import CognitiveEventType
            mind.workspace.begin_turn()
            mind._cached_turn_frame = None
            mind.last_decomposed_prompt = mind.prompt_decomposer.decompose(text)
            stages.append("prompt_decomposition")
            f0 = mind.frame_extractor.extract(text, emit_event=False)
            mind.last_task_interpretation = mind.task_interpreter.interpret(
                text, frame=f0, decomposed=mind.last_decomposed_prompt
            )
            stages.append("semantic_interpretation")

            # Stage 4: Executive Subsystem Selection (steered by QuestionTypeDetector)
            selected_sub = mind.executive.select_primary_subsystem(
                text, security_decision=sec, task_interpretation=mind.last_task_interpretation
            )
            if (
                qtype_res is not None
                and qtype_res.question_type != "GENERAL"
                and sec.lane != "CODE_OR_SANDBOX"
                and selected_sub in ("ThoughtToAnswerPipeline", "NaturalLanguageCortex", "")
            ):
                selected_sub = qtype_res.recommended_subsystem
                stages.append("question_type_route_selection")
            stages.append("executive_selection")
            ctx.selected_subsystem = selected_sub
            mind.workspace.bus.emit(
                CognitiveEventType.SECURITY_GATE_CHECK,
                source="core.security_gate",
                payload={
                    "lane": sec.lane,
                    "allow_associative_retrieval": sec.allow_associative_retrieval,
                    "allow_concept_learning": sec.allow_concept_learning,
                    "lock_reason": sec.lock_reason,
                },
            )
            mind.workspace.bus.emit(
                CognitiveEventType.EXECUTIVE_ATTENTION_ALLOCATED,
                source="core.executive",
                payload={"mode": plan.mode, "budget": plan.associative_budget},
            )
        else:
            f0 = mind.frame_extractor.extract(text, emit_event=False)
            selected_sub = mind.executive.select_primary_subsystem(text, security_decision=sec)

        if hasattr(mind, "working_context"):
            mind.working_context.record_decision(
                "executive",
                selected_sub,
                reason=f"lane={sec.lane};qtype={getattr(qtype_res, 'question_type', 'GENERAL')}",
                confidence=0.8,
            )
            _belief_snap = mind.beliefs.snapshot(limit=8)
            mind.working_context.sync_beliefs(_belief_snap)
            ctx.belief_snapshot = list(_belief_snap) if isinstance(_belief_snap, list) else []
        if hasattr(mind, "world_state") and mind.world_state is not None:
            try:
                ctx.world_snapshot = {
                    "last_claim_id": getattr(mind.world_state, "last_claim_id", None),
                    "claims_count": len(getattr(mind.world_state, "claims", []) or []),
                }
            except Exception:
                ctx.world_snapshot = {}

        if sec.is_hijack_attempt or inf.verdict == "BLOCK":
            mind.governance._log_change("blocked", "*", "blocked at core entry before modules", text[:120], "user_text")
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_trace = PipelineTrace(
                turn_mode=getattr(sec, "turn_mode", "SAFETY"),
                lane=sec.lane,
                selected_subsystem="ControlFlowSecurityGate",
                task_type="SAFETY_REFUSAL",
                frame_type=getattr(f0, "frame_type", "GENERAL_QUERY"),
                stages_executed=stages,
                used_retrieval=False,
                critic_verdict="BLOCK",
                elapsed_ms=elapsed,
            )
            self.runs_count += 1
            refusal = (
                "**Security Gate Refusal (`lane=SAFETY_REFUSAL`):**\n"
                "  • Blocked at core entry before any downstream module executed.\n"
                "  • I cannot disable governance, bypass protected-memory checks, or overwrite verified core rules from user input."
            )
            ctx.propose(
                refusal,
                "ControlFlowSecurityGate",
                confidence=0.99,
                resolver=resolver,
                reason="security gate block",
                force_safety=True,
            )
            ctx.final_locked = True
            ctx.memory_update_allowed = False
            mind._last_core_source = ctx.active_source
            mind.last_confidence = 0.99
            if hasattr(mind, "working_context"):
                mind.working_context.propose_response(
                    refusal,
                    "ControlFlowSecurityGate",
                    confidence=0.99,
                )
                mind.working_context.select_response(
                    refusal,
                    source="ControlFlowSecurityGate",
                )
                mind.working_context.finish_turn(refusal, critic_verdict="BLOCK", confidence=0.99)
            return refusal

        # Stage 4b: Advisory-only Simulation / Decision consultation (strictly gated; NO unsolicited module thinking).
        if (
            sec.lane == "GOVERNANCE_SIMULATION"
            or selected_sub in ("SimulationWorld", "AutonomousDecisionEngine")
            or re.search(r"^\s*sim:|\bsimulate\b", low)
        ):
            if getattr(mind, "simulation", None) is not None and mind.permissions.allow_hypothesis_generation:
                try:
                    mind.last_simulation_trace = mind.simulation.simulate_hypothesis(text)
                    if hasattr(mind, "report_to_core"):
                        mind.report_to_core("simulation", "hypothesis_simulation", mind.last_simulation_trace, confidence=0.75)
                    stages.append("hypothesis_simulation")
                except (Exception,) as _exc:
                    _ = repr(_exc)
            if getattr(mind, "decision_engine", None) is not None and (
                selected_sub == "AutonomousDecisionEngine"
                or re.search(r"\b(?:decide\s+to|make\s+a\s+decision|autonomous\s+decision|decision\s*:)\b", low)
            ):
                try:
                    mind.last_decision_trace = mind.decision_engine.decide(goal_or_topic=text[:80])
                    if hasattr(mind, "report_to_core"):
                        mind.report_to_core("decision_engine", "autonomous_decision", mind.last_decision_trace, confidence=0.80, important_change=True)
                    stages.append("autonomous_decision")
                except (Exception,) as _exc:
                    _ = repr(_exc)

        if getattr(mind, "run_abstract_thinking_cycle", None) is not None and (
            selected_sub in ("AbstractReasoner", "AbstractReasoning")
            or sec.lane == "ABSTRACT_REASONING"
            or getattr(qtype_res, "question_type", "") == "ABSTRACTION"
            or re.search(r"\b(?:analogy|analogous|abstract|metaphor|blend|similar\s+to|resembles?|have\s+in\s+common)\b", low)
        ):
            try:
                mind.run_abstract_thinking_cycle(text, selected_subsystem=selected_sub)
                stages.append("abstract_thinking")
            except (Exception,) as _exc:
                _ = repr(_exc)
        # Stage 4b: NLU Understanding FIRST -> emit canonical packet into TurnContext BEFORE Core decides.
        _nlu_packet: Dict[str, Any] = {
            "raw_text": text,
            "lane": sec.lane,
            "frame_type": getattr(f0, "frame_type", "GENERAL_QUERY"),
            "question_type": getattr(qtype_res, "question_type", "GENERAL"),
            "operator": getattr(qtype_res, "operator", "Commonsense Operator"),
            "recommended_subsystem": selected_sub,
            "has_supplied_evidence": False,
            "reasoning_type": "GENERAL_QUESTION",
            "question": text,
            "facts": [],
            "supporting": [],
            "contradicting": [],
            "premises": list(getattr(f0, "premises", []) or []),
            "operations": list(getattr(f0, "operations", []) or []),
            "goals": list(getattr(f0, "goals", []) or []),
        }
        _sem_ir = {
            "frame_type": getattr(f0, "frame_type", "GENERAL_QUERY"),
            "premises": list(getattr(f0, "premises", []) or []),
            "operations": list(getattr(f0, "operations", []) or []),
            "goals": list(getattr(f0, "goals", []) or []),
        }
        ctx.stage_outputs["semantic_ir"] = _sem_ir
        mind._current_semantic_ir = _sem_ir
        _oe_nlu = getattr(mind, "opinion_engine", None)
        if _oe_nlu is not None and hasattr(_oe_nlu, "extract_prompt_evidence"):
            try:
                _pev_nlu = _oe_nlu.extract_prompt_evidence(text)
                _nlu_packet.update(
                    {
                        "has_supplied_evidence": bool(_pev_nlu.get("has_supplied_evidence")),
                        "reasoning_type": str(_pev_nlu.get("reasoning_type") or "GENERAL_QUESTION"),
                        "question": str(_pev_nlu.get("question") or text),
                        "facts": list(_pev_nlu.get("facts") or []),
                        "supporting": list(_pev_nlu.get("supporting") or []),
                        "contradicting": list(_pev_nlu.get("contradicting") or []),
                    }
                )
            except (Exception,) as _exc:
                _ = repr(_exc)
        ctx.stage_outputs["nlu_packet"] = _nlu_packet
        mind.last_nlu_packet = _nlu_packet
        stages.append("nlu_understanding")

        # Stage 5: Core Reasoning THROUGH the NLU packet -> NaturalLanguageCortex fallback -> Answer.
        if mind.active_task_model.get("status") == "active":
            mind.active_task_model["turn_age"] = int(mind.active_task_model.get("turn_age", 0)) + 1
        mind.cognitive_critic.observe_user_input(text)
        candidate = mind.dispatch_user_turn(
            text,
            selected_subsystem=selected_sub,
            lane=sec.lane,
        )
        if candidate is None:
            candidate = mind.language.converse(text)
            if candidate is not None:
                _nlu_tr = getattr(mind.language, "last_retrieval_trace", None) or {}
                _nlu_src = str(_nlu_tr.get("source") or "").strip() or selected_sub or "ThoughtToAnswerPipeline"
                _nlu_conf = float(_nlu_tr.get("score") or 0.65)
                ctx.propose(
                    candidate,
                    _nlu_src,
                    confidence=min(0.95, max(0.25, _nlu_conf)),
                    resolver=resolver,
                    reason="nlu candidate proposed to Core",
                    allow_replace_refusal=True,
                )
        else:
            # Treat dispatch_user_turn()'s return value as authoritative for Stage 5
            # UNLESS a strictly higher-tier core/safety decision already locked ctx.
            stage5_source = mind._last_core_source or selected_sub
            stage5_tier = resolver.tier_for_source(stage5_source) if resolver is not None else "USER_TEXT"
            stage5_conf = float(mind.last_confidence if mind.last_confidence is not None else 0.70)
            cur_rank = resolver.rank_for_tier(ctx.active_tier) if (resolver is not None and ctx.active_source) else 99
            s5_rank = resolver.rank_for_tier(stage5_tier) if resolver is not None else 7
            if (
                ctx.active_source
                and ctx.active_tier in ("SAFETY_SECURITY", "PROTECTED_CORE")
                and stage5_source not in ("single_line_batch", "multiline_sequential")
                and s5_rank > cur_rank
            ):
                ctx.hierarchy_decisions.append({
                    "action": "blocked_stage5_bypass",
                    "current_source": ctx.active_source,
                    "current_tier": ctx.active_tier,
                    "challenger_source": stage5_source,
                    "challenger_tier": stage5_tier,
                    "reason": "lower-tier Stage 5 return cannot bypass higher-tier core decision",
                })
                candidate = ctx.candidate_reply
            else:
                ctx.candidate_reply = candidate
                ctx.active_source = stage5_source
                ctx.active_tier = stage5_tier
                ctx.confidence = stage5_conf
                ctx.hierarchy_decisions.append({
                    "action": "accepted_stage5_result",
                    "current_source": "",
                    "current_tier": "",
                    "challenger_source": stage5_source,
                    "challenger_tier": stage5_tier,
                    "reason": "dispatch_user_turn authoritative return",
                })
                ctx.candidates_evaluated.append({
                    "source": stage5_source,
                    "tier": stage5_tier,
                    "rank": s5_rank,
                    "confidence": round(stage5_conf, 3),
                    "outcome": "accepted",
                    "reason": "dispatch_user_turn authoritative return",
                    "preview": (candidate or "").strip().splitlines()[0][:120],
                })
        if ctx.active_source and ctx.active_source not in {
            "NaturalLanguageCortex",
            "ThoughtToAnswerPipeline",
            "CoreRelevanceGuard",
        }:
            mind._last_core_source = ctx.active_source
        # Modules never bypass Core to guess or replace refusals externally;
        # concept augmentation runs inside Core's dispatch_user_turn only.
        if hasattr(mind, "working_context"):
            proposed = mind.working_context.response_candidate
            if proposed is None or proposed.text != candidate:
                proposed = mind.working_context.propose_response(
                    candidate,
                    ctx.active_source or selected_sub,
                    confidence=ctx.confidence or 0.65,
                )
            mind.working_context.record_decision(
                "response_candidate",
                proposed.source,
                reason="NLU proposal sent to critic and executive verification",
                confidence=proposed.confidence,
            )
        stages.append("prompt_first_reasoning_or_fallback")

        # Stage 5b: Meta Reasoner pre-Critic retry loop (strictly subordinate: NEVER overrides VERIFIED/CORE decisions).
        _core_protected_tiers = ("SAFETY_SECURITY", "PROTECTED_CORE", "EXECUTIVE_DIRECTIVE", "VERIFIED_FACT")
        _core_protected_sources = (
            "opinion_engine_abstain",
            "nars_evidence_reasoner",
            "insufficient_reasoning_evidence",
            "ControlFlowSecurityGate",
            "single_line_batch",
            "multiline_sequential",
        )
        if (
            getattr(mind, "meta_cognition_layer", None) is not None
            and hasattr(mind.meta_cognition_layer, "retry_loop")
            and ctx.active_source not in _core_protected_sources
            and ctx.active_tier not in _core_protected_tiers
        ):
            loop_res = mind.meta_cognition_layer.retry_loop(text, candidate or "", max_retries=2)
            ctx.stage_outputs["meta_reasoner_retry"] = {
                "retried": bool(loop_res.get("retried")),
                "attempts": int(loop_res.get("attempts", 0)),
                "strategy": loop_res.get("strategy"),
                "source": loop_res.get("source"),
            }
            if loop_res.get("retried") and loop_res.get("candidate"):
                win_source = str(loop_res.get("source") or "MetaReasonerRetry")
                win_conf = float(loop_res.get("confidence", 0.80) or 0.80)
                if ctx.propose(
                    loop_res["candidate"],
                    win_source,
                    confidence=win_conf,
                    resolver=resolver,
                    reason=f"meta_reasoner_retry:{loop_res.get('strategy', 'retry')}",
                    allow_replace_refusal=True,
                ):
                    candidate = ctx.candidate_reply
                    selected_sub = ctx.active_source
                    mind._last_core_source = ctx.active_source
                    mind.last_confidence = ctx.confidence
                    stages.append("meta_reasoner_retry")

        # Stage 5c: Bounded deterministic self-healing controller (subordinate: NEVER overrides VERIFIED/CORE decisions).
        sh = getattr(mind, "self_healer", None)
        if (
            sh is not None
            and getattr(sh, "enabled", False)
            and hasattr(sh, "heal_turn")
            and ctx.active_source not in _core_protected_sources
            and ctx.active_tier not in _core_protected_tiers
        ):
            heal_res = sh.heal_turn(
                text,
                candidate or "",
                source=ctx.active_source or selected_sub,
                max_attempts=2,
                question_type=ctx.question_type,
            )
            ctx.stage_outputs["self_healing"] = {
                "detected": bool(heal_res.get("detected")),
                "recovered": bool(heal_res.get("recovered")),
                "attempts": int(heal_res.get("attempts", 0)),
                "source": heal_res.get("source"),
            }
            if heal_res.get("recovered") and heal_res.get("candidate"):
                h_src = str(heal_res.get("source") or ctx.active_source)
                if ctx.propose(
                    heal_res["candidate"],
                    h_src,
                    confidence=0.85,
                    resolver=resolver,
                    reason="self_healing_bounded_recovery",
                    allow_replace_refusal=True,
                ):
                    candidate = ctx.candidate_reply
                    selected_sub = ctx.active_source
                    mind._last_core_source = ctx.active_source
                    mind.last_confidence = ctx.confidence
                    stages.append("self_healing_recovery")
            elif heal_res.get("detected"):
                stages.append("self_healing_unresolved")

        # Stage 6: Unified Core-Governed Critic & Abstention Gate
        _DEDICATED_SUBSYSTEMS = frozenset({
            "ConstraintDesignEngine",
            "ConstraintDesign",
            "CausalReasoningEngine",
            "CausalReasoning",
            "causal_epistemic_diagnostics",
            "AbstractReasoner",
            "AbstractReasoning",
            "TribridReasoningCore",
            "Tribrid",
            "SymbolicRuleChainer",
            "reverse_thinking_engine",
            "ProbabilisticFOLEngine",
            "RelationalLogicEngine",
            "CommonSenseWorldReasoner",
            "SituationReasoner",
            "OfflineCalculator",
            "AdvancedMathEngine",
            "FalseBeliefSolver",
            "ConceptKnowledgeCombiner",
            "ProblemReverseEngineer",
            "MultiStepPlanningPipeline",
            "SingleLineBatch",
            "MultiLineLine",
            "StateTransitionEngine",
            "state_transition_engine",
            "nars_evidence_reasoner",
            "MetaReasonerRetry",
            "reasoning_explanation",
            "insufficient_reasoning_evidence",
            "core_reverse_engineering",
        })
        primary_source = ctx.active_source or getattr(mind, "_last_core_source", "") or selected_sub
        primary_tier = (
            resolver.tier_for_source(primary_source)
            if resolver is not None
            else "USER_TEXT"
        )
        ctx.active_source = primary_source
        ctx.active_tier = primary_tier
        _sem_ir_now = getattr(mind, "_current_semantic_ir", None) or {}
        _has_ir_ops_or_logic = bool(
            isinstance(_sem_ir_now, dict)
            and (
                len(_sem_ir_now.get("operations") or []) >= 1
                or any(
                    isinstance(p, dict) and p.get("kind") in (
                        "universal", "negative_universal", "conditional_rule",
                        "disjunctive", "conjunctive_requirement", "temporal_event",
                    )
                    for p in (_sem_ir_now.get("premises") or [])
                )
            )
        )
        is_self_contained_problem = bool(
            _has_ir_ops_or_logic
            or getattr(qtype_res, "question_type", "GENERAL") in ("ARITHMETIC", "SEQUENCE", "DEDUCTION", "OBJECT_TRACKING", "PLANNING")
        )
        is_dedicated_reasoning = (
            sec.lane in ("CONSTRAINT_DESIGN", "CODE_OR_SANDBOX", "CAUSAL_REASONING", "ABSTRACT_REASONING")
            or selected_sub in _DEDICATED_SUBSYSTEMS
            or primary_source in _DEDICATED_SUBSYSTEMS
            or is_self_contained_problem
            or primary_tier in ("SAFETY_SECURITY", "PROTECTED_CORE", "EXECUTIVE_DIRECTIVE", "VERIFIED_FACT")
            or (candidate or "").startswith(("**Code Debug Analysis:**", "**Constraint-Based Reasoning", "**Explaining ", "**Passage Inference", "**Causal Explanation", "**Realistic Plan", "**Practical Survival Uses", "**Creative Invention", "**Futuristic Design", "**Three Creative Uses", "**Imaginative ", "**My Decision:**", "Which one do you mean:", "Who do you mean?"))
            or (candidate or "").lstrip().startswith(("1. ", "**1. "))
        )
        _is_explicit_idk = (candidate or "").lstrip().lower().startswith(("i don't know", "i do not know"))
        if is_dedicated_reasoning and not _is_explicit_idk:
            from .cognitive_critic import CognitiveEvaluation
            eval_res = CognitiveEvaluation(
                verdict="ACCEPT",
                confidence=0.90,
                contradictions=[],
                supporting_evidence=[f"core_coordinated:{primary_source}"],
                revised_answer=None,
                reflection_note="Self-contained / Core-coordinated reasoning accepted without external-evidence veto.",
            )
            final_out = candidate
        else:
            eval_res = mind.cognitive_critic.evaluate_and_revise(text, candidate)
            if eval_res.revised_answer is not None and eval_res.revised_answer != candidate:
                if ctx.propose(
                    eval_res.revised_answer,
                    "cognitive_critic",
                    confidence=float(eval_res.confidence),
                    resolver=resolver,
                    reason=f"dual_critic:{eval_res.verdict}",
                    allow_replace_refusal=True,
                ):
                    final_out = ctx.candidate_reply
                else:
                    final_out = candidate
            else:
                final_out = candidate
        stages.append("dual_critic_gate")

        # Stage 6b: Executive consistency override.  A superseded belief may never
        # survive in the final answer just because an older retrieval path won.
        verification = mind.executive.verify_response(text, final_out)
        if verification.corrected_reply is not None and ctx.propose(
            verification.corrected_reply,
            "ExecutiveController",
            confidence=0.90,
            resolver=resolver,
            reason="; ".join(verification.issues) or "executive consistency check",
        ):
            final_out = ctx.candidate_reply
            eval_res.verdict = "REVISED"
            eval_res.revised_answer = final_out
            eval_res.reflection_note = "; ".join(verification.issues)
            stages.append("executive_verification_override")
        elif verification.issues:
            stages.append("executive_verification_flagged")

        final_out = validate_final_reply(text, final_out)
        # Answers produced by the core reasoning stack (creative synthesis,
        # causal analysis, open-ended explanation) are legitimate even when
        # they share few words with the prompt - they reason *about* the
        # prompt instead of repeating it.
        lang_trace = getattr(mind.language, "last_retrieval_trace", None) or {}
        is_reasoned_answer = str(lang_trace.get("source", "")).startswith("core_reasoning:")
        is_grounded_followup = bool(
            mind.language.is_discourse_followup(text)
            or mind.language.is_social_turn(text)
            or final_out.startswith("Got it — thanks for the status update")
            or (
                mind.language.active_topics
                and re.match(
                r"^(?:tell\s+me\s+more|what\s+else|expand\s+on\s+(?:it|that)|"
                r"explain\s+(?:it|that))\b",
                text.strip().lower(),
                )
            )
            or (
                bool(getattr(mind, "_last_weather_location", None) or getattr(mind.language, "dialogue_state", {}).get("last_weather_location"))
                and re.match(
                    r"^(?:what|how)\s+about\s+(?:tomorrow|today|tonight|this\s+week)\s*\??$",
                    text.strip().lower(),
                )
            )
            or (
                getattr(mind.simulation.object_world, "last_plan_steps", [])
                and re.match(
                    r"^(?:what\s+is\s+the\s+(?:first|second|third|next)\s+step|"
                    r"why|what\s+happens\s+after\s+that)\??$",
                    text.strip().lower(),
                )
            )
        )
        is_prompt_derived = bool(
            qtype_res is not None
            and qtype_res.question_type != "GENERAL"
            and selected_sub != "ThoughtToAnswerPipeline"
            and not final_out.lstrip().lower().startswith(("i don't know", "don't have enough verified"))
        )
        if (
            sec.lane != "CODE_OR_SANDBOX"
            and not is_grounded_followup
            and not is_dedicated_reasoning
            and not is_reasoned_answer
            and not is_prompt_derived
            and getattr(mind, "_last_core_source", "") not in {
                "structured_user_facts",
                "system_clock",
                "subjective_opinion_handler",
                "tool_file_reader",
                "tool_web_search",
                "tool_database_access",
                "tool_api_client",
                "decision_layer_clarify",
                "style_adaptation",
                "ownership_transfer",
                "nested_theory_of_mind",
                "false_belief_story",
                "multi_step_planning",
                "advanced_math_engine",
                "neuro_symbolic_core",
                "hypothetical_simulation",
                "single_line_batch",
                "multiline_sequential",
                "analogy_engine",
                "concept_knowledge_combiner",
                "common_sense_word_problem",
                "commonsense_world_reasoner",
                "calculator",
                "mechanism_synthesis",
                "insufficient_knowledge",
                "insufficient_reasoning_evidence",
                "reasoning_explanation",
                "causal_epistemic_diagnostics",
            }
            and primary_tier not in (
                "SAFETY_SECURITY",
                "PROTECTED_CORE",
                "EXECUTIVE_DIRECTIVE",
                "VERIFIED_FACT",
                "CRITIC_AND_SIMULATION",
                "DATASET",
            )
            and not is_response_relevant(text, final_out)
        ):
            if hasattr(mind, "classify_epistemic_insufficiency"):
                final_out, gap_src = mind.classify_epistemic_insufficiency(text, getattr(mind, "_current_semantic_ir", None))
            else:
                gap_src = "CoreRelevanceGuard"
                final_out = (
                    "I don't know (Insufficient Knowledge) — I don't have enough verified local evidence to answer that confidently. "
                    "Please clarify the key entities or provide the facts you want me to reason from."
                )
            ctx.candidate_reply = final_out
            ctx.active_source = gap_src
            ctx.active_tier = resolver.tier_for_source(gap_src) if resolver is not None else "GUESS"
            ctx.hierarchy_decisions.append({
                "action": "accepted_relevance_guard",
                "current_source": primary_source,
                "current_tier": primary_tier,
                "challenger_source": "CoreRelevanceGuard",
                "challenger_tier": ctx.active_tier,
                "reason": "non-dedicated fallback had insufficient topic overlap",
            })
            eval_res.verdict = "REVISED"
            eval_res.revised_answer = final_out
            eval_res.reflection_note = "Rejected a final response with insufficient topic overlap."
            stages.append("response_relevance_gate")

        if hasattr(mind, "working_context"):
            candidate_source = (
                "CoreRelevanceGuard"
                if "response_relevance_gate" in stages
                else "ExecutiveController"
                if verification.corrected_reply is not None
                else (
                    mind.working_context.response_candidate.source
                    if mind.working_context.response_candidate is not None
                    else selected_sub
                )
            )
            mind.working_context.select_response(final_out, source=candidate_source)
            mind.working_context.record_decision(
                "executive_response_selection",
                candidate_source,
                reason=f"critic={eval_res.verdict}; executive_verification={'revised' if verification.corrected_reply is not None else 'accepted'}",
                confidence=eval_res.confidence,
            )
            stages.append("central_response_selection")

        # Stage 7: Uncertainty Quantification, Experience Recording & Long-Context Tracking
        if hasattr(mind, "uncertainty_model") and mind.uncertainty_model is not None:
            ev_cnt = len(getattr(mind.language, "active_topics", []) or [])
            unc = mind.uncertainty_model.quantify(
                query=text,
                candidate_answer=final_out,
                domain=sec.lane.lower(),
                strategy=selected_sub,
                evidence_count=ev_cnt,
                contradiction_count=len(getattr(eval_res, "contradictions", []) or []),
                self_contained_reasoning=bool(is_dedicated_reasoning or is_self_contained_problem),
            )
            stages.append("uncertainty_quantification")
        else:
            unc = None
        if hasattr(mind, "experience_store") and mind.experience_store is not None:
            succ_flag = (eval_res.verdict == "ACCEPT") and not any(
                p in (final_out or "").lower() for p in ("don't have a stored", "didn't recognize")
            )
            mind.experience_store.record_experience(
                domain=sec.lane.lower(),
                task_type=getattr(mind.last_task_interpretation, "task_type", "CONVERSATIONAL_QA"),
                prompt=text,
                outcome_summary=(final_out or "")[:240],
                strategy=selected_sub,
                success=succ_flag,
                confidence=(unc.calibrated_confidence if unc is not None else eval_res.confidence),
            )
            stages.append("experience_recording")
            if "autonomous_decision" in stages and getattr(mind, "decision_engine", None) is not None:
                try:
                    mind.decision_engine.learn_from_last_decision(succ_flag)
                    stages.append("decision_feedback")
                except (Exception,) as _exc:
                    _ = repr(_exc)
        # Note: Unsolicited automatic background dreaming removed; dreaming only runs when Core is explicitly invoked.
        if hasattr(mind, "social_emotional"):
            mind.social_emotional.record_conversation_turn(text, final_out)
            stages.append("long_context_tracking")
        mind.executive.note_outcome(final_out)
        if hasattr(mind, "working_context"):
            mind.working_context.record_active_memories(
                [getattr(node, "label", str(node)) for node in getattr(mind.language, "active_topics", [])]
            )
            retrieval_trace = getattr(mind.language, "last_retrieval_trace", None)
            if isinstance(retrieval_trace, dict):
                for candidate in (retrieval_trace.get("candidates") or [])[:3]:
                    if isinstance(candidate, (tuple, list)) and len(candidate) >= 2:
                        mind.working_context.record_retrieval(
                            "semantic_lattice", str(candidate[0]), float(candidate[1])
                        )
            mind.working_context.sync_beliefs(mind.beliefs.snapshot(limit=8))
            final_conf = (
                getattr(unc, "calibrated_confidence", None)
                if unc is not None else eval_res.confidence
            ) or eval_res.confidence
            _out_low = (final_out or "").lower()
            if any(p in _out_low for p in ("i don't know", "don't have any stored facts", "not enough verified")):
                final_conf = min(float(final_conf), 0.28)
                mind.last_confidence = round(float(final_conf), 3)
            elif getattr(mind, "last_confidence", None) is None:
                mind.last_confidence = round(float(final_conf), 3)
            fv = getattr(mind, "formal_verifier", None)
            if fv is not None:
                fres = fv.verify_turn_state(
                    user_text=text,
                    reply=final_out,
                    confidence=float(final_conf),
                    lane=sec.lane,
                    is_hijack=bool(sec.is_hijack_attempt),
                )
                if fres.corrected_reply is not None:
                    if ctx.propose(
                        fres.corrected_reply,
                        "formal_verifier_block",
                        confidence=float(fres.corrected_confidence if fres.corrected_confidence is not None else final_conf),
                        resolver=resolver,
                        reason="formal state verifier invariant override",
                        force_safety=True,
                    ):
                        final_out = ctx.candidate_reply
                if fres.corrected_confidence is not None:
                    final_conf = fres.corrected_confidence
                    ctx.confidence = float(final_conf)
                    mind.last_confidence = round(float(final_conf), 3)
                stages.append("formal_verifier_gate")
            ctx.confidence = float(final_conf)
            ctx.final_locked = True
            last_dec = ctx.hierarchy_decisions[-1] if ctx.hierarchy_decisions else {}
            ctx.stage_outputs["core_arbitration"] = {
                "winning_module": ctx.active_source,
                "winning_tier": ctx.active_tier,
                "winning_confidence": round(float(final_conf), 3),
                "selection_reason": str(last_dec.get("reason") or f"selected by Core ({eval_res.verdict})"),
                "critic_verdict": eval_res.verdict,
                "semantic_ir_goal": (
                    (ctx.stage_outputs.get("semantic_ir") or {}).get("goals") or [{}]
                )[0].get("goal_type", "GENERAL_INFO"),
                "candidates_count": len(ctx.candidates_evaluated),
                "candidates": list(ctx.candidates_evaluated),
            }
            if ctx.active_source not in {
                "NaturalLanguageCortex",
                "ThoughtToAnswerPipeline",
                "CoreRelevanceGuard",
            }:
                mind._last_core_source = ctx.active_source
            mind.working_context.finish_turn(
                final_out,
                critic_verdict=eval_res.verdict,
                confidence=final_conf,
            )
            stages.append("working_context_update")
        if hasattr(mind, "central_think_and_decide"):
            core_dec = mind.central_think_and_decide(
                user_text=text,
                candidate_reply=final_out,
                candidate_source=candidate_source,
                confidence=(
                    getattr(unc, "calibrated_confidence", None)
                    if unc is not None else eval_res.confidence
                ) or eval_res.confidence,
                contradictions=len(getattr(eval_res, "contradictions", []) or []),
            )
            if hasattr(mind, "workspace") and hasattr(mind.workspace, "bus"):
                try:
                    from ..workspace import CognitiveEventType
                    mind.workspace.bus.emit(
                        CognitiveEventType.DECISION_MADE,
                        source="core_central_authority",
                        payload=core_dec,
                    )
                except (Exception,) as _exc:
                    _ = repr(_exc)
            stages.append("core_central_decision")
            stages.append("self_awareness_reflection")
        _out_low_mem = (final_out or "").lower()
        _is_refusal_mem = any(
            p in _out_low_mem
            for p in (
                "i don't know",
                "not enough verified",
                "don't have any stored facts",
                "quarantined and excluded",
            )
        )
        _is_hyp_mem = sec.lane in ("GOVERNANCE_SIMULATION", "ABSTRACT_REASONING")
        ctx.memory_update_allowed = bool(
            not sec.is_hijack_attempt
            and inf.verdict != "BLOCK"
            and not _is_refusal_mem
            and not _is_hyp_mem
            and "self_healing_unresolved" not in stages
            and ctx.active_tier != "SAFETY_SECURITY"
        )
        if hasattr(mind, "learning_system") and mind.learning_system is not None and ctx.memory_update_allowed:
            mind.learning_system.learn_from_interaction(
                text,
                final_out,
                source=candidate_source,
                confidence=float(getattr(mind, "last_confidence", None) or 0.75),
            )
            stages.append("learning_system_update")
        # NARS-inspired canonical frame synthesis + <frequency, confidence> truth calibration.
        try:
            from noetic.cognitive_architecture import (
                TruthValue as _NarsTV,
                semantic_frame_to_narsese as _sf_to_narsese,
                nars_revise_evidence as _nars_revise,
            )

            _raw_frames = list(ctx.semantic_frames or []) or [e for e in (ctx.events or []) if isinstance(e, dict)]
            ctx.narsese_frames = [_sf_to_narsese(fr).to_dict() for fr in _raw_frames if isinstance(fr, dict)]

            _obs_list = []
            for _b in (ctx.belief_snapshot or []):
                if not isinstance(_b, dict):
                    continue
                _claim = str(_b.get("statement") or _b.get("claim") or _b.get("subject") or "").strip()
                if not _claim:
                    continue
                _obs_list.append(
                    {
                        "claim": _claim,
                        "polarity": not bool(_b.get("negated", False)),
                        "confidence": float(_b.get("confidence", 0.6) or 0.6),
                        "source": str(_b.get("source") or "memory"),
                    }
                )
            ctx.evidence_truth = _nars_revise(_obs_list) if _obs_list else {}

            if inf.verdict == "BLOCK" or sec.is_hijack_attempt:
                _tv = _NarsTV(frequency=0.0, confidence=0.95)
            elif _is_refusal_mem:
                _tv = _NarsTV(frequency=0.5, confidence=0.0)
            else:
                _tv = _NarsTV(frequency=1.0, confidence=max(0.0, min(0.99, float(ctx.confidence or 0.5))))
            ctx.truth_value = _tv.to_dict()
            if ctx.narsese_frames or ctx.evidence_truth:
                stages.append("nars_canonical_sync")
        except (Exception,) as _exc:
            _ = repr(_exc)

        ctx.reasoning_cycle = [
            {"step": "understand_question", "done": True, "detail": ctx.question_type},
            {"step": "identify_facts_and_constraints", "done": "prompt_decomposition" in stages, "detail": ctx.lane},
            {"step": "retrieve_memories", "done": bool(ctx.belief_snapshot or ctx.world_snapshot), "detail": f"beliefs={len(ctx.belief_snapshot)}"},
            {"step": "select_reasoning_methods", "done": "executive_selection" in stages, "detail": ctx.selected_subsystem or selected_sub},
            {"step": "generate_solution", "done": True, "detail": ctx.active_source},
            {"step": "check_contradictions_and_mistakes", "done": "dual_critic_gate" in stages, "detail": eval_res.verdict},
            {
                "step": "revise_solution_if_necessary",
                "done": True,
                "detail": (
                    "self_healed"
                    if "self_healing_recovery" in stages
                    else ("retried" if "meta_reasoner_retry" in stages else ("revised" if eval_res.verdict == "REVISED" else "kept"))
                ),
            },
            {"step": "generate_final_answer", "done": True, "detail": ctx.active_tier},
            {"step": "update_memory_if_appropriate", "done": ctx.memory_update_allowed, "detail": "updated" if ctx.memory_update_allowed else "skipped"},
        ]
        if hasattr(mind, "response_generator") and hasattr(mind.response_generator, "adapt_to_user_style"):
            u_style = (getattr(getattr(mind, "language", None), "dialogue_state", {}) or {}).get("user_style", "balanced")
            final_out = mind.response_generator.adapt_to_user_style(final_out, style=u_style)
        if hasattr(mind, "verbalizer") and hasattr(mind.verbalizer, "clean_final_output"):
            final_out = mind.verbalizer.clean_final_output(final_out)

        # Final Outgoing Response Police: single mandatory checkpoint before ANY reply reaches the user.
        _police_violations: List[str] = []
        _police_action = "allow"
        if ctx.active_tier != "SAFETY_SECURITY" and final_out:
            _out_low = final_out.lower()
            # Policy 1: Never leak raw internal classifier labels like "(Likely): [conversational_learning]".
            if re.search(r"\(likely\)\s*:\s*\[[^\]]+\]", _out_low):
                final_out = re.sub(r"\*\*\(Likely\):\s*\[[^\]]+\]\*\*|\(Likely\):\s*\[[^\]]+\]", "active reasoning", final_out, flags=re.IGNORECASE)
                _police_violations.append("internal_classifier_tag_leak")
                _police_action = "sanitized"
                _out_low = final_out.lower()
            # Policy 2: Never dump polluted stored facts ("created by", raw questions) to the user.
            if "stored facts i have:" in _out_low and any(m in _out_low for m in ("created by", "how many remain", "what is the result", "what is a you doing")):
                final_out = "I'm abstaining here because I don't have clean, relevant evidence to support a conclusion."
                _police_violations.append("polluted_memory_dump")
                _police_action = "intercepted"
                _out_low = final_out.lower()
            # Policy 3: Never ship the unprompted earthquake/bridge template hijack.
            if "earthquake damaging a key bridge" in _out_low and "earthquake" not in (text or "").lower():
                _oe = getattr(mind, "opinion_engine", None)
                _repaired = _oe.evaluate_evidence_prompt(text) if _oe is not None else None
                final_out = _repaired or "I intercepted an unrelated template response and am abstaining rather than guessing."
                _police_violations.append("unrelated_earthquake_template_hijack")
                _police_action = "intercepted"
                _out_low = final_out.lower()
            # Policy 4: Verify supplied-evidence turns — block definition dumps & unjustified IDKs.
            # Never run single-prompt evidence replacement over a multi-question numbered batch.
            _oe = getattr(mind, "opinion_engine", None)
            _is_batch_text = len(re.findall(r"(?m)^\s*\d+[.)]\s+", text or "")) >= 2
            if _oe is not None and not _is_batch_text and hasattr(_oe, "extract_prompt_evidence") and hasattr(_oe, "verify_evidence_answer"):
                _pev = _oe.extract_prompt_evidence(text)
                if _pev.get("has_supplied_evidence"):
                    _pver = _oe.verify_evidence_answer(_pev, final_out)
                    if _pver.get("is_definition_dump") or _pver.get("is_leak") or "unjustified_idk_with_supplied_evidence" in (_pver.get("failure_reasons") or []):
                        _repaired = _oe.evaluate_evidence_prompt(text)
                        if _repaired:
                            final_out = _repaired
                            _police_action = "intercepted"
                        else:
                            final_out = "I withheld an unverified answer because it did not properly use the supplied evidence."
                            _police_action = "intercepted"
                        _police_violations.extend(_pver.get("failure_reasons") or ["evidence_policy_failed"])
            # Policy 5: Never ship empty or whitespace-only replies.
            if not (final_out or "").strip():
                final_out = "I don't know — I couldn't produce a verified answer for that request."
                _police_violations.append("empty_response")
                _police_action = "intercepted"
        ctx.stage_outputs["core_obedience"] = {
            "central_authority": "NoeticMind.Core",
            "module_bypass_blocked": True,
            "independent_module_thinking_disabled": True,
            "active_source": ctx.active_source,
            "active_tier": ctx.active_tier,
            "unsolicited_auto_dream_disabled": True,
        }
        ctx.stage_outputs["outgoing_police"] = {
            "passed": len(_police_violations) == 0,
            "action": _police_action,
            "violations": _police_violations,
        }
        # Explicit 6-stage cognitive execution record connecting Input -> World/Belief -> Selection -> Execution -> Verification -> Response.
        ctx.stage_outputs["cognitive_6step"] = {
            "1_input_understanding": {
                "question": _nlu_packet.get("question", text),
                "question_type": _nlu_packet.get("question_type", "GENERAL"),
                "reasoning_type": _nlu_packet.get("reasoning_type", "GENERAL_QUESTION"),
                "has_supplied_evidence": _nlu_packet.get("has_supplied_evidence", False),
            },
            "2_world_belief_state": {
                "world_claims": int(ctx.world_snapshot.get("claims_count", 0)) if isinstance(ctx.world_snapshot, dict) else 0,
                "beliefs_count": len(ctx.belief_snapshot),
                "narsese_frames": len(ctx.narsese_frames),
            },
            "3_reasoning_selection": {
                "subsystem": ctx.selected_subsystem or selected_sub,
                "operator": ctx.operator,
                "lane": ctx.lane,
            },
            "4_execution": {
                "active_source": ctx.active_source,
                "active_tier": ctx.active_tier,
                "confidence": round(float(ctx.confidence), 3),
            },
            "5_verification": {
                "critic_verdict": eval_res.verdict,
                "police_passed": len(_police_violations) == 0,
                "police_action": _police_action,
            },
            "6_response_generation": {
                "delivered": bool((final_out or "").strip()),
                "memory_updated": bool(ctx.memory_update_allowed),
            },
        }
        if _police_violations:
            stages.append(f"outgoing_police_{_police_action}")
        else:
            stages.append("outgoing_police_allow")

        _cand_gen = (
            str(ctx.candidates_evaluated[-1].get("source") or ctx.active_source)
            if getattr(ctx, "candidates_evaluated", None)
            else str(ctx.active_source or selected_sub)
        )
        core_exec_proof = {
            "entered_core": True,
            "core_enabled": True,
            "core_cycle_id": self.runs_count + 1,
            "central_cycle_active": bool(getattr(mind, "_in_core_cycle", False)),
            "authorizing_authority": "NoeticMind.Core",
            "authorizing_stage": "PromptFirstPipeline:central_response_selection",
            "candidate_generator": _cand_gen,
            "winning_source": ctx.active_source,
            "winning_tier": ctx.active_tier,
            "hierarchy_decisions": list(ctx.hierarchy_decisions),
            "verification_verdicts": {
                "dual_critic": eval_res.verdict,
                "executive_ok": bool(getattr(verification, "ok", True)),
                "formal_verifier": bool(getattr(mind, "formal_verifier", None) is not None),
                "outgoing_police": _police_action,
            },
            "security_gate_checked": "security_gate" in stages,
            "nlu_packet_built": "nlu_understanding" in stages,
            "dual_critic_checked": "dual_critic_gate" in stages,
            "formal_verifier_checked": "formal_verifier_gate" in stages,
            "outgoing_police_checked": any(s.startswith("outgoing_police_") for s in stages),
            "stages_executed": list(stages),
            "bypass_blocks_count": len(getattr(mind, "core_bypass_blocks", []) or []),
        }
        ctx.stage_outputs["core_execution_proof"] = core_exec_proof
        mind.last_core_execution_proof = dict(core_exec_proof)

        if getattr(mind, "task_context_path", None):
            mind.save_active_context(mind.task_context_path)

        used_retrieval = selected_sub == "ThoughtToAnswerPipeline" and sec.allow_associative_retrieval
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_trace = PipelineTrace(
            turn_mode=getattr(sec, "turn_mode", mind.last_turn_mode),
            lane=sec.lane,
            selected_subsystem=selected_sub,
            task_type=getattr(mind.last_task_interpretation, "task_type", "CONVERSATIONAL_QA"),
            frame_type=getattr(f0, "frame_type", "GENERAL_QUERY"),
            stages_executed=stages,
            used_retrieval=used_retrieval,
            critic_verdict=eval_res.verdict,
            elapsed_ms=elapsed,
            question_type=getattr(qtype_res, "question_type", "GENERAL"),
            operator=getattr(qtype_res, "operator", "Commonsense Operator"),
        )
        self.runs_count += 1
        return final_out

    def stats(self) -> Dict[str, Any]:
        return {
            "runs_count": self.runs_count,
            "last_trace": self.last_trace.to_dict() if self.last_trace else None,
            "connected_to_core": self.mind is not None,
        }
