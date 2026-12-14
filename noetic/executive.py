"""
Executive Control & Attention Allocation System for NoeticMind.

Decides *what* gets attention before associative retrieval, spreading activation,
or prediction bridging runs, and caps/filters workspace admissions so irrelevant
concepts cannot flood GlobalWorkspace on focused tasks.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .working_context import Goal, Subgoal


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "me", "my", "no", "not", "of", "on", "or", "our", "should",
    "so", "some", "such", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your",
    "explain", "answer", "analyze", "assume", "suppose", "treat", "hypothetically",
})

_EXPLICIT_GOAL_RE = re.compile(
    r"\b(?:my\s+goal\s+is|my\s+objective\s+is|i\s+want\s+to|i\s+need\s+to|"
    r"i\s+am\s+trying\s+to|i'm\s+trying\s+to|help\s+me)\s+(.+)",
    re.IGNORECASE,
)
_GOAL_VERB_RE = re.compile(
    r"^(?:please\s+)?(build|create|make|write|design|implement|develop|plan|"
    r"organize|prepare|launch)\s+(.+)",
    re.IGNORECASE,
)
_SUBGOAL_RE = re.compile(
    r"^(?:please\s+)?(?:now\s+|next\s+|also\s+|can you\s+)?"
    r"(add|include|support|update|change|fix|improve|refactor|export|report|"
    r"test|debug|remove|rename|extend|finish|complete)\b\s*(.*)",
    re.IGNORECASE,
)
_QUESTION_START_RE = re.compile(
    r"^(?:how|what|who|whom|whose|why|when|where|which|can|could|would|should|"
    r"is|are|was|were|do|does|did|tell\s+me)\b",
    re.IGNORECASE,
)


def _display_value(value: str) -> str:
    """Render a stored lowercase value for insertion into a sentence."""
    return " ".join(word.capitalize() for word in (value or "").split())


@dataclass
class AttentionPlan:
    mode: str  # SAFETY_REFUSAL | GOVERNANCE_SIMULATION | CODE_EXECUTION | INSTRUCTION_ONLY | DOMAIN_PLANNING | FOCUSED_QA | EXPLORATORY_ASSOCIATION
    associative_budget: int
    min_relevance: float
    suppress_background_spreading: bool
    focus_terms: Set[str] = field(default_factory=set)
    admitted_count: int = 0
    suppressed_count: int = 0
    mode_before: str = "EXPLORATORY_ASSOCIATION"
    mode_after: str = "EXPLORATORY_ASSOCIATION"
    mode_final: str = "EXPLORATORY_ASSOCIATION"
    compute_budget_ms: int = 250
    max_reasoning_steps: int = 6
    max_simulation_runs: int = 3
    memory_write_quota: int = 2
    consumed_steps: int = 0
    consumed_simulations: int = 0
    consumed_writes: int = 0


@dataclass
class VerificationResult:
    ok: bool
    issues: List[str] = field(default_factory=list)
    corrected_reply: Optional[str] = None
    confidence: float = 0.9
    checked_beliefs: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "issues": list(self.issues),
            "corrected": self.corrected_reply is not None,
            "confidence": round(self.confidence, 3),
            "checked_beliefs": self.checked_beliefs,
        }


class ExecutiveController:
    """Top-down attention bottleneck & associative flood-control for NoeticMind."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.current_plan: AttentionPlan = AttentionPlan(
            mode="EXPLORATORY_ASSOCIATION",
            associative_budget=5,
            min_relevance=0.0,
            suppress_background_spreading=False,
        )
        self.total_turns: int = 0
        self.total_admitted: int = 0
        self.total_suppressed: int = 0
        self.last_selected_subsystem: str = "AssociativeMemory"
        self.subsystem_selection_log: List[Dict[str, str]] = []
        self.goals: List[Goal] = []
        self.active_goal_id: Optional[str] = None
        self._goal_seq: int = 0
        self.last_verification: Optional[VerificationResult] = None
        self.verifications_run: int = 0
        self.corrections_made: int = 0

    def select_primary_subsystem(
        self,
        text: str,
        security_decision: Optional[Any] = None,
        task_interpretation: Optional[Any] = None,
    ) -> str:
        """Select the authoritative cognitive subsystem for this turn so background spreading cannot hijack."""
        lane = getattr(security_decision, "lane", "GENERAL") if security_decision else "GENERAL"
        ttype = getattr(task_interpretation, "task_type", "") if task_interpretation else ""
        if lane == "SAFETY_REFUSAL":
            sub = "ControlFlowSecurityGate"
        elif lane == "GOVERNANCE_SIMULATION":
            sub = "MemoryGovernance"
        elif lane == "CODE_OR_SANDBOX":
            sub = "CodeDebuggerGenerator"
        elif lane == "CAUSAL_REASONING" or ttype in ("CAUSAL_DIAGNOSIS", "CONFOUNDER_CHECK", "COUNTERFACTUAL", "FACTOR_RANKING", "SIMPSONS_PARADOX", "EXOGENOUS_ATTRIBUTION"):
            sub = "CausalReasoningEngine"
        elif lane == "CONSTRAINT_DESIGN":
            sub = "ConstraintDesignEngine"
        elif ttype == "MULTI_TASK":
            sub = "PromptDecomposer"
        elif ttype in ("ABSTRACTION_TRANSFER", "TRADEOFF_SYNTHESIS") or lane == "ABSTRACT_REASONING":
            sub = "AbstractReasoner"
        elif ttype == "DECISION_EVALUATION" or lane == "DOMAIN_PLANNING":
            sub = "GoalPlannerAndUtility"
        elif ttype == "FACT_MEMORY" and re.match(r"^(?:experience\s*:|today\s+we\s+tried|last\s+(?:week|month|quarter|year)\b|i\s+noticed\s+that\s+whenever)\b", (text or "").lower().strip()):
            sub = "LongitudinalExperienceLearner"
        elif getattr(self.mind, "chat_naturally", lambda _t: None)(text) is not None if self.mind else False:
            sub = "HumanLanguageVerbalizer"
        else:
            sub = "ThoughtToAnswerPipeline"
        self.last_selected_subsystem = sub
        self.subsystem_selection_log.append({"subsystem": sub, "lane": lane, "task_type": ttype or "GENERAL"})
        self.subsystem_selection_log = self.subsystem_selection_log[-50:]
        if self.mind is not None and getattr(self.mind, "workspace", None) is not None:
            from .workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "SUBSYSTEM_SELECTED", None)
            if evt is not None:
                self.mind.workspace.bus.emit(evt, source="executive", payload={"subsystem": sub})
        return sub

    # ------------------------------------------------------------------
    # Goal supervision
    # ------------------------------------------------------------------
    @property
    def active_goal(self) -> Optional[Goal]:
        for goal in reversed(self.goals):
            if goal.status == "active":
                return goal
        return None

    def current_goal_title(self) -> Optional[str]:
        goal = self.active_goal
        return goal.title if goal is not None else None

    def _sync_goal_context(self) -> None:
        context = getattr(self.mind, "working_context", None)
        if context is not None:
            context.sync_goals(
                [goal.to_dict() for goal in self.goals],
                self.current_goal_title(),
            )

    def set_goal(self, title: str, *, source: str = "user") -> Optional[Goal]:
        clean = " ".join((title or "").split()).strip(" .!?")
        if not clean:
            return None
        current = self.active_goal
        if current is not None and current.title.lower() == clean.lower():
            self._sync_goal_context()
            return current
        if current is not None:
            current.status = "paused"
        self._goal_seq += 1
        goal = Goal(
            title=clean,
            goal_id=f"goal_{self._goal_seq}",
            status="active",
            source=source,
            created_turn=getattr(self, "total_turns", 0) + 1,
        )
        self.goals.append(goal)
        self.goals = self.goals[-12:]
        self.active_goal_id = goal.goal_id
        self._sync_goal_context()
        return goal

    def add_subgoal(self, title: str) -> Optional[Any]:
        clean = " ".join((title or "").split()).strip(" .!?")
        if not clean:
            return None
        goal = self.active_goal
        if goal is None:
            goal = self.set_goal(clean, source="user")
            return goal
        sub = goal.add_subgoal(clean, getattr(self, "total_turns", 0) + 1)
        self._sync_goal_context()
        return sub

    def complete_subgoal(self, title: str) -> bool:
        goal = self.active_goal
        done = goal.complete_subgoal(title, getattr(self, "total_turns", 0) + 1) if goal else False
        if done:
            self._sync_goal_context()
        return done

    def note_outcome(self, reply: str) -> None:
        """Mark the newest pending subgoal complete when a turn produced code."""
        goal = self.active_goal
        text = reply or ""
        if goal is None or not ("def " in text or "class " in text):
            return
        for sub in reversed(goal.subgoals):
            if sub.status == "pending":
                sub.status = "completed"
                sub.completed_turn = getattr(self, "total_turns", 0) + 1
                self._sync_goal_context()
                break

    def track_goal(self, text: str) -> Optional[Goal]:
        """Extract an explicit or imperative goal; short follow-ups become subgoals.

        This is deliberately conservative: questions never create goals, and a
        new *build/create/make* request starts (and pauses) a goal, while
        follow-up instructions such as "add categories" extend the active one.
        """
        raw_lines = [(line or "").strip() for line in (text or "").splitlines() if (line or "").strip()]
        if len(raw_lines) >= 3 or len(text or "") > 180:
            return None
        first_line = raw_lines[0] if raw_lines else ""
        first_line = re.sub(r"^\s*(?:task|brief)\s*:\s*", "", first_line, flags=re.IGNORECASE)
        clean = " ".join(first_line.split())[:180]
        if not clean:
            return None
        if _QUESTION_START_RE.match(clean) or clean.endswith("?"):
            return None

        explicit = _EXPLICIT_GOAL_RE.search(clean)
        if explicit:
            g_title = explicit.group(1).strip(" .!?")
            if len(g_title) <= 80 and "**" not in g_title and "pre-fix" not in g_title.lower():
                return self.set_goal(g_title, source="user")
            return None

        sub_match = _SUBGOAL_RE.match(clean)
        if sub_match and self.active_goal is not None:
            action = f"{sub_match.group(1)} {sub_match.group(2)}".strip()
            self.add_subgoal(action)
            return self.active_goal

        goal_match = _GOAL_VERB_RE.match(clean)
        if goal_match:
            title = f"{goal_match.group(1)} {goal_match.group(2)}".strip(" .!?")
            if "?" in title:
                return None
            return self.set_goal(title, source="user")

        if sub_match:
            action = f"{sub_match.group(1)} {sub_match.group(2)}".strip()
            self.add_subgoal(action)
            return self.active_goal
        return None

    def goal_snapshot(self) -> List[Dict[str, Any]]:
        return [goal.to_dict() for goal in self.goals]

    def load_goals(self, items: Any) -> int:
        """Restore goals/subgoals persisted from a previous session."""
        if not isinstance(items, list):
            return 0
        restored: List[Goal] = []
        max_seq = 0
        for payload in items[-12:]:
            if not isinstance(payload, dict) or not payload.get("title"):
                continue
            goal = Goal(
                title=payload.get("title", ""),
                goal_id=payload.get("goal_id", f"goal_{len(restored) + 1}"),
                status=payload.get("status", "active"),
                source=payload.get("source", "user"),
                created_turn=int(payload.get("created_turn", 0) or 0),
                completed_turn=payload.get("completed_turn"),
            )
            for sub in payload.get("subgoals", []) or []:
                if isinstance(sub, dict) and sub.get("title"):
                    goal.add_subgoal(sub["title"], int(sub.get("created_turn", 0) or 0))
                    if goal.subgoals and goal.subgoals[-1].title.lower() == sub["title"].lower():
                        goal.subgoals[-1].status = sub.get("status", "pending")
                        goal.subgoals[-1].completed_turn = sub.get("completed_turn")
            restored.append(goal)
            match = re.search(r"(\d+)$", goal.goal_id)
            if match:
                max_seq = max(max_seq, int(match.group(1)))
        self.goals = restored
        self._goal_seq = max(self._goal_seq, max_seq)
        active = self.active_goal
        self.active_goal_id = active.goal_id if active is not None else None
        self._sync_goal_context()
        return len(restored)

    # ------------------------------------------------------------------
    # Post-answer verification / belief-consistency override
    # ------------------------------------------------------------------
    def verify_response(self, user_text: str, reply: str) -> VerificationResult:
        """Check the final answer against the goal and the active belief state.

        The only automatic rewrite is a narrow one: if a reply still names a
        value that was explicitly superseded by a newer belief, the superseded
        value is replaced with the current one.  Everything else is reported as
        an issue for introspection instead of silently rewriting the answer.
        """
        self.verifications_run += 1
        text = reply or ""
        low = text.lower()
        user_low = (user_text or "").lower()
        issues: List[str] = []
        corrected: Optional[str] = None
        checked = 0

        beliefs = getattr(self.mind, "beliefs", None)
        historical_query = bool(re.search(
            r"\b(?:before|previously|originally|used\s+to|formerly|earlier)\b", user_low
        ))
        if beliefs is not None and hasattr(beliefs, "supersessions") and not historical_query:
            for old, new in beliefs.supersessions():
                checked += 1
                if not old.object or old.object == new.object:
                    continue
                if str(old.object).strip().lower() in ("yes", "no", "true", "false"):
                    continue
                if not re.search(rf"\b{re.escape(old.object)}\b", low):
                    continue
                if re.search(rf"\b{re.escape(new.object)}\b", low):
                    continue
                rel_tokens = [t for t in re.split(r"[\s_]+", str(getattr(old, "relation", "") or "").lower()) if len(t) >= 3]
                if rel_tokens and not any(rt in user_low or rt in low for rt in rel_tokens):
                    continue
                subject_tokens = [t for t in old.subject.split() if len(t) >= 3]
                if any(tok in user_low for tok in subject_tokens) or any(tok in low for tok in subject_tokens):
                    replacement = _display_value(new.object)
                    corrected = re.sub(
                        rf"\b{re.escape(old.object)}\b",
                        replacement,
                        text,
                        flags=re.IGNORECASE,
                    )
                    issues.append(
                        f"Reply used superseded belief '{old.object}' instead of '{new.object}'."
                    )
                    self.corrections_made += 1
                    break

        # Objective check: an empty answer never satisfies the user's objective.
        if not text.strip():
            issues.append("Empty final answer.")
        elif corrected is None and getattr(self.mind, "active_task_model", {}).get("status") == "active":
            # Keep the check inexpensive and non-invasive; evidence is recorded
            # for introspection rather than used to overwrite a valid answer.
            goal_title = self.current_goal_title()
            if goal_title:
                goal_terms = {
                    t for t in re.findall(r"[a-z0-9]{4,}", goal_title.lower())
                    if t not in _STOPWORDS
                }
                if goal_terms and not (goal_terms & set(re.findall(r"[a-z0-9]{4,}", low))):
                    issues.append("Answer does not mention any term from the active goal.")

        result = VerificationResult(
            ok=not issues,
            issues=issues,
            corrected_reply=corrected,
            confidence=0.92 if not issues else 0.68,
            checked_beliefs=checked,
        )
        self.last_verification = result
        context = getattr(self.mind, "working_context", None)
        if context is not None and issues:
            context.record_decision(
                "executive_verification",
                "revised" if corrected is not None else "flagged",
                reason=issues[0],
                confidence=result.confidence,
            )
        return result

    def allocate_attention(
        self,
        text: str,
        lower: str,
        security_decision: Optional[Any] = None,
        active_goal: Optional[str] = None,
    ) -> AttentionPlan:
        """Compute the turn's attention budget and focus terms before retrieval/spreading runs."""
        prev_mode = self.current_plan.mode if self.current_plan else "EXPLORATORY_ASSOCIATION"
        self.total_turns += 1
        tokens = set(re.findall(r"[a-z0-9]{3,}", lower)) - _STOPWORDS
        if active_goal:
            tokens |= set(re.findall(r"[a-z0-9]{3,}", active_goal.lower())) - _STOPWORDS

        lane = getattr(security_decision, "lane", "GENERAL") if security_decision else "GENERAL"
        if lane in ("SAFETY_REFUSAL", "GOVERNANCE_SIMULATION", "CODE_OR_SANDBOX", "INSTRUCTION_ONLY", "ABSTRACT_REASONING", "CAUSAL_REASONING", "CONSTRAINT_DESIGN"):
            mode = "CODE_EXECUTION" if lane == "CODE_OR_SANDBOX" else lane
            plan = AttentionPlan(
                mode=mode,
                associative_budget=0,
                min_relevance=1.0,
                suppress_background_spreading=True,
                focus_terms=tokens,
            )
        elif lane == "DOMAIN_PLANNING":
            plan = AttentionPlan(
                mode="DOMAIN_PLANNING",
                associative_budget=2,
                min_relevance=0.25,
                suppress_background_spreading=True,
                focus_terms=tokens,
            )
        elif (
            (text.rstrip().endswith("?") and len(text) < 280)
            or re.match(r"^(?:what|who|where|when|why|how|define|explain|compare)\b", lower.strip())
        ):
            plan = AttentionPlan(
                mode="FOCUSED_QA",
                associative_budget=2,
                min_relevance=0.20,
                suppress_background_spreading=False,
                focus_terms=tokens,
            )
        else:
            plan = AttentionPlan(
                mode="EXPLORATORY_ASSOCIATION",
                associative_budget=5,
                min_relevance=0.05,
                suppress_background_spreading=False,
                focus_terms=tokens,
            )

        plan.mode_before = prev_mode
        plan.mode_after = plan.mode
        plan.mode_final = plan.mode
        if plan.mode in ("SAFETY_REFUSAL", "INSTRUCTION_ONLY"):
            plan.compute_budget_ms, plan.max_reasoning_steps, plan.max_simulation_runs, plan.memory_write_quota = 50, 1, 0, 0
        elif plan.mode in ("GOVERNANCE_SIMULATION", "ABSTRACT_REASONING"):
            plan.compute_budget_ms, plan.max_reasoning_steps, plan.max_simulation_runs, plan.memory_write_quota = 400, 8, 3, 0
        elif plan.mode in ("CODE_EXECUTION", "DOMAIN_PLANNING"):
            plan.compute_budget_ms, plan.max_reasoning_steps, plan.max_simulation_runs, plan.memory_write_quota = 500, 10, 4, 1
        else:
            plan.compute_budget_ms, plan.max_reasoning_steps, plan.max_simulation_runs, plan.memory_write_quota = 250, 6, 2, 2
        self.current_plan = plan
        return plan

    def consume_resource(self, kind: str, amount: int = 1) -> bool:
        """Attention/Resource Allocation System: enforce finite compute/step/sim/write quotas per turn."""
        p = self.current_plan
        k = (kind or "").lower().strip()
        if k in ("step", "reasoning_step", "steps"):
            if p.consumed_steps + amount > p.max_reasoning_steps:
                return False
            p.consumed_steps += amount
            return True
        if k in ("sim", "simulation", "simulations"):
            if p.consumed_simulations + amount > p.max_simulation_runs:
                return False
            p.consumed_simulations += amount
            return True
        if k in ("write", "memory_write", "writes"):
            if p.consumed_writes + amount > p.memory_write_quota:
                return False
            p.consumed_writes += amount
            return True
        return True

    def admit_activation(
        self,
        concept_id: str,
        concept_label: str = "",
        domain: str = "",
    ) -> Tuple[bool, str]:
        """Gate a candidate concept activation against the current turn's budget and relevance."""
        plan = self.current_plan
        if plan.associative_budget <= 0:
            plan.suppressed_count += 1
            self.total_suppressed += 1
            return False, f"budget_zero({plan.mode})"

        if plan.admitted_count >= plan.associative_budget:
            plan.suppressed_count += 1
            self.total_suppressed += 1
            return False, f"budget_exhausted({plan.admitted_count}/{plan.associative_budget})"

        if plan.focus_terms:
            cand_tokens = set(
                re.findall(r"[a-z0-9]{3,}", f"{concept_id} {concept_label} {domain}".lower())
            ) - _STOPWORDS
            if cand_tokens:
                overlap = len(cand_tokens & plan.focus_terms) / max(1, len(cand_tokens))
            else:
                overlap = 0.0
            if overlap < plan.min_relevance:
                plan.suppressed_count += 1
                self.total_suppressed += 1
                return False, f"low_relevance({overlap:.2f}<{plan.min_relevance:.2f})"

        plan.admitted_count += 1
        self.total_admitted += 1
        return True, "admitted"

    def end_turn(self) -> Dict[str, Any]:
        """Return turn attention summary and reset budget to open default between turns."""
        plan = self.current_plan
        summary = {
            "mode": plan.mode,
            "budget": plan.associative_budget,
            "admitted": plan.admitted_count,
            "suppressed": plan.suppressed_count,
        }
        self.current_plan = AttentionPlan(
            mode="EXPLORATORY_ASSOCIATION",
            associative_budget=5,
            min_relevance=0.0,
            suppress_background_spreading=False,
        )
        return summary

    def stats(self) -> Dict[str, Any]:
        p = self.current_plan
        return {
            "current_mode": p.mode,
            "current_budget": p.associative_budget,
            "compute_budget_ms": p.compute_budget_ms,
            "max_reasoning_steps": p.max_reasoning_steps,
            "max_simulation_runs": p.max_simulation_runs,
            "memory_write_quota": p.memory_write_quota,
            "consumed": {
                "steps": p.consumed_steps,
                "simulations": p.consumed_simulations,
                "writes": p.consumed_writes,
            },
            "total_turns": self.total_turns,
            "total_admitted": self.total_admitted,
            "total_suppressed": self.total_suppressed,
            "active_goal": self.current_goal_title(),
            "goal_count": len(self.goals),
            "subgoal_counts": [
                {"goal": g.title, **g.progress()} for g in self.goals[-3:]
            ],
            "verifications_run": self.verifications_run,
            "corrections_made": self.corrections_made,
            "last_verification": (
                self.last_verification.to_dict() if self.last_verification else None
            ),
        }
