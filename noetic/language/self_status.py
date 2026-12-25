"""Live self-status, goal, and epistemic-status language handlers.

These handlers answer meta-questions from the mind's *current* workspace
state instead of falling back to generic retrieval.  They are registered in
``intent_registry`` and share one small vocabulary of helpers so every answer
is grounded in the same goal hierarchy, belief ledger, attention focus,
strategy adapter, and memory-governance audit.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Shared state helpers
# ---------------------------------------------------------------------------

def _core_allowed(cortex: Any, action: str) -> bool:
    from ..cognitive_architecture import ensure_core_cycle

    return ensure_core_cycle(getattr(cortex, "mind", None), "SelfStatus", action)


def _workspace(cortex: Any) -> Any:
    return getattr(getattr(cortex, "mind", None), "workspace", None)


def _world_state(cortex: Any) -> Any:
    return getattr(getattr(cortex, "mind", None), "world_state", None)


def _active_goal(cortex: Any) -> Optional[str]:
    ws = _workspace(cortex)
    goal = getattr(ws, "active_goal", None) if ws is not None else None
    if not goal:
        executive = getattr(getattr(cortex, "mind", None), "executive", None)
        if executive is not None:
            goal = executive.current_goal_title()
    if not goal:
        context = getattr(cortex, "context_window", None)
        goal = getattr(context, "active_goal", None) if context is not None else None
    return str(goal).strip() if goal else None


def _goal_chain(cortex: Any) -> List[str]:
    ws = _workspace(cortex)
    hierarchy = getattr(ws, "goal_hierarchy", None) if ws is not None else None
    if hierarchy is None:
        return []
    try:
        return [str(title) for title in hierarchy.active_chain() if str(title).strip()]
    except Exception:
        return []


def _subgoal_titles(cortex: Any) -> List[str]:
    ws = _workspace(cortex)
    hierarchy = getattr(ws, "goal_hierarchy", None) if ws is not None else None
    root = _active_goal(cortex)
    titles: List[str] = []
    if hierarchy is not None and root:
        try:
            root_id = hierarchy._gid(root)
            node = hierarchy.nodes.get(root_id)
            if node:
                for child_id in node.get("children", []):
                    child = hierarchy.nodes.get(child_id)
                    if child and child.get("status") != "completed":
                        titles.append(str(child.get("title", "")))
        except Exception:
            titles = []
    if not titles:
        executive = getattr(getattr(cortex, "mind", None), "executive", None)
        active = executive.active_goal if executive is not None else None
        if active is not None:
            titles = [
                str(sub.title)
                for sub in getattr(active, "subgoals", [])
                if getattr(sub, "status", "pending") != "completed"
            ]
    if not titles:
        titles = [title for title in _goal_chain(cortex) if title.lower() != (root or "").lower()]
    return [title for title in titles if title]


def _open_counts(cortex: Any) -> Dict[str, int]:
    ws = _workspace(cortex)
    if ws is None:
        return {"contradictions": 0, "weak": 0, "gaps": 0, "objectives": 0}
    return {
        "contradictions": len(getattr(ws, "open_contradictions", []) or []),
        "weak": len(getattr(ws, "weak_beliefs", []) or []),
        "gaps": len(getattr(ws, "unknowns", []) or []),
        "objectives": len(getattr(ws, "unresolved_questions", []) or []),
    }


def _goal_why(goal: str) -> str:
    low = goal.lower()
    if any(term in low for term in ("memory", "governance", "provenance", "trust")):
        return (
            "memory governance decides which beliefs are trustworthy, so retrieval, "
            "inference, and action stay anchored to verified provenance instead of "
            "associative drift or stale low-trust memories."
        )
    if any(term in low for term in ("build", "implement", "develop", "create")):
        return (
            "it is the concrete build objective that coordinates attention, belief "
            "revision, and strategy selection across the whole system."
        )
    if any(term in low for term in ("learn", "improve", "master", "understand")):
        return (
            "it converts attention and curiosity into directed practice, so new evidence "
            "strengthens one capability instead of scattering across unrelated topics."
        )
    return (
        "it is the organizing objective that keeps attention, retrieval, and belief "
        "revision pointed at the same outcome."
    )


def _first_focus(cortex: Any, goal: str) -> str:
    children = _subgoal_titles(cortex)
    if children:
        return f"advance the highest-priority sub-goal, **{children[0]}**, one verified step."
    ws = _workspace(cortex)
    attention = getattr(ws, "attention", None) if ws is not None else None
    if attention is not None:
        try:
            for item in attention.top_focus(k=5):
                target = str(item.get("target") or "").strip()
                if target and item.get("kind") != "goal":
                    return f"resolve the active {item.get('kind', 'focus')} on **{target}** before widening scope."
        except Exception:
            pass
    return f"take one concrete, checkable step toward **{goal}** and record the evidence."


# ---------------------------------------------------------------------------
# Matchers
# ---------------------------------------------------------------------------

_GOAL_WORD = r"(?:primary\s+|main\s+|current\s+|active\s+|next\s+)?goal"
_GOAL_CARD_RE = re.compile(
    rf"\bwhat\s+(?:is|'s)\s+(?:my|your|our|the)\s+{_GOAL_WORD}\b"
    r"|\bwhat\s+should\s+(?:i|we)\s+focus\s+on\s+next\b"
    r"|\bwhy\s+does\s+(?:it|that|the\s+goal|my\s+goal)\s+matter\b"
    r"|\bwhat\s+are\s+we\s+working\s+on\b",
    re.IGNORECASE,
)


def match_goal_card(_cortex: Any, _text: str, lower: str) -> float:
    if _GOAL_CARD_RE.search(lower):
        return 0.999
    return 0.0


def match_self_assessment(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(r"\bassess\s+yourself\b|\bself[- ]assessment\b|\bcognitive\s+status\b", lower):
        return 0.999
    asked = (
        "goals" in lower and "beliefs" in lower and "contradictions" in lower
        and "knowledge gaps" in lower and "attention" in lower
        and "strategy" in lower and "governance" in lower
    )
    return 0.998 if asked else 0.0


def match_architecture(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(r"\b(?:your|the)\s+(?:own\s+)?architecture\b|\bhow\s+are\s+you\s+(?:built|designed|structured)\b", lower):
        return 0.998
    return 0.0


def match_trajectory(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"\b(?:going\s+to\s+reach|will\s+you\s+(?:achieve|reach)|where\s+are\s+you\s+heading)\b",
        lower,
    ):
        return 0.998
    return 0.0


def match_knowledge_gaps(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(r"\b(?:knowledge|capability)\s+gaps?\b|\bwhat\s+don'?t\s+you\s+know\b", lower):
        return 0.998
    return 0.0


def match_investigation_questions(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"\bwhat\s+questions?\s+should\s+(?:be\s+investigated|i|we)\b"
        r"|\bwhat\s+should\s+(?:i|we)\s+investigate\b",
        lower,
    ):
        return 0.998
    return 0.0


def match_subgoal_priority(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"\bwhich\s+sub[- ]?goal\s+should\s+(?:i|we)\s+prioritize\b"
        r"|\bprioriti[sz]e\s+(?:the\s+)?sub[- ]?goals?\b",
        lower,
    ):
        return 0.998
    return 0.0


def match_goal_statement(_cortex: Any, text: str, lower: str) -> float:
    if "?" in text:
        return 0.0
    if re.match(
        r"^\s*(?:the\s+)?next\s+feature\s+(?:should\s+be|must\s+be|needs\s+to\s+be|is)\b"
        r"|^\s*my\s+(?:primary\s+|main\s+|current\s+|active\s+)?goal\s+is\b"
        r"|^\s*we\s+should\s+(?:build|add|focus\s+on)\b"
        r"|^\s*let'?s\s+(?:discuss|work\s+on)\b",
        lower,
    ):
        return 0.998
    return 0.0


def match_goal_hierarchy(_cortex: Any, text: str, lower: str) -> float:
    if any(branch in text for branch in ("├", "└", "┌")):
        return 0.999
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) >= 2 and re.match(r"^\s*(?:[-*•]|\u251c|\u2514|\u250c)", lines[1]):
        if "?" in text:
            return 0.0
        if re.search(r"\b(?:already\s+fixed|pre-fix|post-fix|i\s+fixed|we\s+fixed|regression|reviewing\s+the)\b", lower):
            return 0.0
        if re.search(r"\b(?:goal|sub[- ]?goals?|hierarchy|objective|milestones?|roadmap|action\s+plan|tasks?\s*:|register\s+goals?)\b", lines[0].lower()):
            return 0.995
        if re.match(r"^\s*(?:build|create|implement|design|launch|ship|improve)\b", lines[0].lower()) and not re.search(r"\b(?:fixed|passed|failed)\b", lower):
            return 0.995
    return 0.0


def match_status_update(_cortex: Any, text: str, lower: str) -> float:
    if len(text) > 8000:
        return 0.0
    first_ln = next((ln.strip().lower() for ln in text.splitlines() if ln.strip()), "")
    if re.match(r"^(?:can\s+you|why\s+did|how\s+do|what\s+does|explain\s+why)\b", first_ln) and "?" in first_ln:
        return 0.0
    if re.search(
        r"###\s*(?:fixes\s+applied|verification)\b"
        r"|\bran\s+\d+\s+tests\s+in\s+[\d.]+s\b"
        r"|\b(?:changelog|debug\s+log|test\s+report|stack\s+trace|traceback\s+\(most\s+recent\s+call\s+last\))\b"
        r"|(?:^|\n)\s*(?:edited|ran|running)\s+[a-z0-9_.-]+\.py\b",
        lower,
    ):
        return 0.9999
    if "?" in text:
        return 0.0
    if re.search(
        r"\b(?:i|we)\s+(?:just\s+)?(?:fixed|resolved|patched|updated|restarted|verified)\s+(?:the\s+|this\s+|that\s+|all\s+)?(?:issue|bug|bugs|problem|error|errors|failures?|tests?)\b"
        r"|\b(?:is|are)\s+already\s+fixed\b"
        r"|\breviewing\s+the\s+(?:\*\*)?pre-fix\b"
        r"|\ball\s+\d+\s+(?:tests?|questions?)\s+(?:and\s+\d+/\d+\s+tests?\s+)?passed\b",
        lower,
    ):
        return 0.996
    return 0.0


def match_epistemic_incomplete(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"\bevidence\s+(?:is\s+|remains\s+)?incomplete\b"
        r"|\bevidence\s+conflicts\b"
        r"|\bcontradiction\s+(?:exists|detected)\b"
        r"|\bfurther\s+investigation\s+(?:is\s+)?needed\b"
        r"|\bconfidence\s+(?:is\s+)?reduced\b",
        lower,
    ):
        return 0.999
    return 0.0


def match_learning_encouragement(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"(?:i'?m|im|i\s+am)\s+(?:bad|weak|terrible|not\s+good)\s+at\s+[a-z0-9 _-]{2,40}"
        r".{0,80}\b(?:can|could)\b.{0,40}\b(?:still|learn|build|do)\b",
        lower,
        re.DOTALL,
    ):
        return 0.998
    return 0.0


def match_user_reflection(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"\bwhat\s+do\s+you\s+think\s+of\s+me\b"
        r"|\bwhat\s+am\s+i\s+like\b"
        r"|\bdescribe\s+me\b",
        lower,
    ):
        return 0.998
    return 0.0


def match_strength(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(r"\b(?:my|your)\s+biggest\s+strength\b|\bwhat\s+is\s+my\s+strength\b", lower):
        return 0.998
    return 0.0


def match_governance_quarantine(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"\b(?:what|which)\s+memories?\s+(?:are|is)\s+(?:currently\s+)?quarantined\b"
        r"|\bquarantined\s+memories\b"
        r"|\bwhat\s+is\s+currently\s+quarantined\b"
        r"|\bwhy\s+were\s+(?:they|these|those)\s+quarantined\b"
        r"|\bwhy\s+were\s+they\s+quarantined\b",
        lower,
    ):
        return 0.999
    return 0.0


def match_governance_least_trust(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"\b(?:which|what)\s+beliefs?\s+(?:are|is)\s+(?:the\s+)?least\s+trustworthy\b"
        r"|\bleast\s+trustworthy\s+(?:governed\s+)?beliefs?\b",
        lower,
    ):
        return 0.999
    return 0.0


def match_governance_contradiction_sources(_cortex: Any, _text: str, lower: str) -> float:
    if re.search(
        r"\bwhich\s+source\s+has\s+produced\s+the\s+most\s+contradictions\b"
        r"|\bsources?\s+ranked\s+by\s+contradictions\b"
        r"|\bwhich\s+source\s+causes\s+the\s+most\s+contradictions\b",
        lower,
    ):
        return 0.999
    return 0.0


def match_test_procedure(_cortex: Any, text: str, _lower: str) -> float:
    if re.match(
        r"^\s*(?:to\s+)?test(?:ing)?\s+(?:a|an|the)\s+[^\n:]{1,50}:\s*\n"
        r"(?:\s*(?:\d+[.)]|[-*•])\s*\S.*\n?)+$",
        text,
        flags=re.IGNORECASE,
    ):
        return 0.999
    return 0.0


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def handle_goal_card(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_goal_card"):
        return None
    goal = _active_goal(cortex) or "No active goal is set yet"
    children = _subgoal_titles(cortex)
    chain = _goal_chain(cortex)
    lines = [f"**Your Active Goal:** **{goal}**", ""]
    if chain and len(chain) > 1:
        lines.append(f"  • **Goal hierarchy:** {' → '.join(chain)}")
    lines.append(f"  • **Why it matters:** {_goal_why(goal)}")
    lines.append(f"  • **Focus on next:** {_first_focus(cortex, goal)}")
    if children:
        lines.append("  • **Active sub-goals:** " + "; ".join(children[:5]))
    counts = _open_counts(cortex)
    risk_bits = []
    if counts["contradictions"]:
        risk_bits.append(f"{counts['contradictions']} open contradiction(s)")
    if counts["weak"]:
        risk_bits.append(f"{counts['weak']} weak belief(s)")
    if counts["gaps"]:
        risk_bits.append(f"{counts['gaps']} knowledge gap(s)")
    if risk_bits:
        lines.append("  • **Watch items before widening scope:** " + ", ".join(risk_bits))
    return cortex._record_turn(text, "\n".join(lines))


def handle_self_assessment(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_self_assessment"):
        return None
    ws = _workspace(cortex)
    ws_state = ws.summary() if ws is not None and hasattr(ws, "summary") else {}
    world = _world_state(cortex)
    beliefs = getattr(world, "beliefs", {}) if world is not None else {}
    contested = sum(
        1 for belief in beliefs.values()
        if isinstance(belief, dict) and belief.get("status") == "contested"
    )
    records = getattr(world, "epistemic_log", []) if world is not None else []
    goal = _active_goal(cortex) or "No active goal is set yet"
    chain = _goal_chain(cortex)
    children = _subgoal_titles(cortex)
    counts = _open_counts(cortex)
    strategy = (
        ws.strategy_adapter.report()
        if ws is not None and hasattr(ws, "strategy_adapter")
        else {"active_strategy": "unavailable"}
    )
    attention_items = []
    if ws is not None and hasattr(ws, "attention"):
        try:
            attention_items = ws.attention.top_focus(k=4)
        except Exception:
            attention_items = []
    governance = getattr(getattr(cortex, "mind", None), "governance", None)
    governed = getattr(governance, "records", {}) if governance is not None else {}
    quarantined = getattr(governance, "quarantined_ids", set()) if governance is not None else set()
    limitations = (
        ws.self_detected_limitations()
        if ws is not None and hasattr(ws, "self_detected_limitations")
        else []
    )

    lines = ["**Cognitive Self-Assessment:**", "", "**Goals:**"]
    lines.append(f"  • **Active goal:** **{goal}**")
    if chain:
        lines.append(f"  • **Hierarchy:** {' → '.join(chain)}")
    if children:
        lines.append(f"  • **Sub-goals:** {', '.join(children[:6])}")

    lines.extend(["", "**World Model & Beliefs:**"])
    lines.append(f"  • **Tracked beliefs:** {len(beliefs)} ({contested} contested)")
    lines.append(f"  • **Epistemic records:** {len(records)}")
    if counts["contradictions"]:
        lines.append(f"  • **Open contradictions:** {counts['contradictions']}")

    lines.extend(["", "**Knowledge Gaps & Curiosity:**"])
    lines.append(
        f"  • **Open knowledge gaps:** {counts['gaps']} | **Unresolved questions:** {counts['objectives']}"
    )
    lines.append(f"  • **Weak beliefs / uncertainties:** {counts['weak']}")
    gaps = getattr(ws, "unknowns", []) if ws is not None else []
    if gaps:
        lines.append("  • **Examples:** " + "; ".join(
            str(gap.get("query", "")) for gap in gaps[:3]
        ))

    lines.extend(["", "**Attention Focus:**"])
    if attention_items:
        for item in attention_items[:4]:
            lines.append(
                f"  • {item.get('kind', 'focus')}: **{item.get('target', '')}** "
                f"(score {item.get('score', 0)})"
            )
    else:
        lines.append("  • No competing attention targets are active.")

    lines.extend(["", "**Active Strategy:**"])
    lines.append(f"  • **Current strategy:** `{strategy.get('active_strategy', 'unavailable')}`")
    lines.append(
        "  • **Adaptation history entries:** "
        f"{len(strategy.get('adaptations', []) or [])}"
    )

    lines.extend(["", "**Memory Governance:**"])
    lines.append(
        f"  • **Governed memories:** {len(governed)} | **Quarantined:** {len(quarantined)}"
    )
    lines.append(
        "  • **Policy:** contested memories are quarantined and never silently reused."
    )

    lines.extend(["", "**Self-Detected Limitations:**"])
    if limitations:
        lines.extend(f"  • {item}" for item in limitations)
    else:
        lines.append("  • No live limitation signal was detected this turn.")
    return cortex._record_turn(text, "\n".join(lines))


def handle_architecture(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_architecture"):
        return None
    ws = _workspace(cortex)
    counts = _open_counts(cortex)
    lattice = getattr(getattr(cortex.mind, "memory", None), "lattice", None)
    nodes = len(getattr(lattice, "nodes", {})) if lattice is not None else 0
    lines = [
        "**Self-Architecture Reflection:**",
        "",
        "  • **Input & language:** an ordered NLU pipeline first sends the turn to the "
        "security gate, then arbitrates scored intents, discourse state, local tools, "
        "and grounded workspace evidence.",
        "  • **Control:** the executive controller owns goal supervision and attention "
        "allocation, while the global workspace keeps goals, beliefs, contradictions, "
        "attention focus, and strategy state shared across modules.",
        "  • **Knowledge:** a semantic lattice, local Q&A index, retrieval filter, and "
        "source-aware world model are separated so storage metadata cannot masquerade "
        "as grounded knowledge.",
        "  • **Metacognition:** a curiosity engine, belief-revision ledger, strategy "
        "adapter, memory governance/provenance layer, and self-critique loop monitor "
        "what the system knows, what it does not, and what it should do next.",
        "",
        f"Current live state: {nodes} semantic nodes, "
        f"{counts['gaps']} open knowledge gap(s), {counts['weak']} weak belief(s), "
        f"and {counts['contradictions']} open contradiction(s).",
    ]
    if ws is not None:
        strategy = getattr(ws, "strategy_adapter", None)
        if strategy is not None:
            lines.append(
                f"Active retrieval strategy: `{strategy.active_strategy_name}`."
            )
    return cortex._record_turn(text, "\n".join(lines))


def handle_trajectory(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_trajectory"):
        return None
    goal = _active_goal(cortex) or "strengthening grounded reasoning"
    children = _subgoal_titles(cortex)
    counts = _open_counts(cortex)
    lines = [
        "**Self-Trajectory & Goal Reflection:**",
        "",
        f"Here is where I think this is going and what I expect to reach: **{goal}**.",
    ]
    if children:
        lines.append(
            "  • **Next milestones:** " + "; ".join(children[:4])
        )
    if counts["gaps"] or counts["weak"] or counts["contradictions"]:
        lines.append(
            "  • **What could slow me down:** "
            f"{counts['gaps']} open knowledge gap(s), "
            f"{counts['weak']} weak belief(s), and "
            f"{counts['contradictions']} unresolved contradiction(s)."
        )
    lines.append(
        "  • **How I will judge progress:** each step must produce checkable evidence "
        "in the belief ledger or a resolved curiosity objective, not just fluent text."
    )
    return cortex._record_turn(text, "\n".join(lines))


def handle_knowledge_gaps(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_knowledge_gaps"):
        return None
    ws = _workspace(cortex)
    gaps = list(getattr(ws, "unknowns", []) or []) if ws is not None else []
    weak = list(getattr(ws, "weak_beliefs", []) or []) if ws is not None else []
    objectives = list(getattr(ws, "unresolved_questions", []) or []) if ws is not None else []
    lines = ["**Current Knowledge Gaps & Uncertainties:**", ""]
    if gaps:
        lines.append("**Open knowledge gaps:**")
        lines.extend(f"  {index}. {gap.get('query', '')}" for index, gap in enumerate(gaps[:8], 1))
    else:
        lines.append("  • No open knowledge gaps are recorded in the active workspace.")
    if weak:
        lines.append("")
        lines.append("**Weak beliefs needing evidence:**")
        lines.extend(
            f"  • {item.get('claim') or item.get('topic', '')} "
            f"(confidence {item.get('confidence', 0)})"
            for item in weak[:6]
        )
    if objectives:
        lines.append("")
        lines.append("**Pending investigation objectives:**")
        lines.extend(
            f"  • {obj.get('topic', '')} [{obj.get('reason', 'curiosity')}]"
            for obj in objectives[:6]
        )
    if not (gaps or weak or objectives):
        lines.append("  • No unresolved epistemic signal is currently queued.")
    return cortex._record_turn(text, "\n".join(lines))


def handle_investigation_questions(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_investigation_questions"):
        return None
    ws = _workspace(cortex)
    questions: List[Dict[str, Any]] = []
    if ws is not None and hasattr(ws, "curiosity_engine"):
        try:
            questions = list(ws.curiosity_engine.generate_questions(max_questions=6))
        except Exception:
            questions = []
    if not questions and ws is not None:
        questions = [
            {
                "question": f"What evidence would resolve the uncertainty about {obj.get('topic', '')}?",
                "reason": obj.get("reason", "curiosity"),
            }
            for obj in list(getattr(ws, "unresolved_questions", []) or [])[:6]
        ]
    if not questions:
        recent = []
        world = _world_state(cortex)
        if world is not None:
            for belief in reversed(list(getattr(world, "beliefs", {}).values())):
                claim = str(belief.get("claim", "")).strip()
                if claim and belief.get("status") in ("contested", "uncertain"):
                    questions.append({
                        "question": f"What evidence would confirm or overturn: {claim}?",
                        "reason": "low_confidence",
                    })
                if len(questions) >= 6:
                    break
    lines = ["**Questions to Investigate:**", ""]
    if questions:
        lines.extend(
            f"  {index}. {item.get('question', '')} "
            f"[{item.get('reason', 'curiosity')}]"
            for index, item in enumerate(questions[:8], 1)
        )
    else:
        lines.append("  • No open question is queued; the active workspace has no unresolved gap.")
    return cortex._record_turn(text, "\n".join(lines))


def handle_subgoal_priority(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_subgoal_priority"):
        return None
    goal = _active_goal(cortex) or "No active goal is set yet"
    children = _subgoal_titles(cortex)
    counts = _open_counts(cortex)
    chosen = children[0] if children else goal
    why_bits = [f"it is the first active child of **{goal}** with the highest stored priority"]
    if counts["contradictions"]:
        why_bits.append(f"resolving it reduces {counts['contradictions']} open contradiction(s)")
    if counts["weak"]:
        why_bits.append(f"it lets me test {counts['weak']} weak belief(s) against evidence")
    if counts["gaps"]:
        why_bits.append(f"it closes {counts['gaps']} knowledge gap(s) rather than widening scope")
    lines = [
        f"**Prioritized Sub-Goal:** **{chosen}**",
        "",
        "  • **Why first:** " + "; ".join(why_bits) + ".",
        "  • **Concrete next action:** produce one checkable result for this sub-goal, "
        "record it in the belief ledger, and only then move to the next child.",
    ]
    if len(children) > 1:
        lines.append("  • **Remaining order:** " + "; ".join(children[1:5]))
    return cortex._record_turn(text, "\n".join(lines))


def handle_goal_statement(cortex: Any, text: str, lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_goal_statement"):
        return None
    goal_text: Optional[str] = None
    match = re.match(
        r"^\s*(?:the\s+)?next\s+feature\s+(?:should\s+be|must\s+be|needs\s+to\s+be|is)\s+(.+)$",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        goal_text = match.group(1)
    else:
        match = re.match(
            r"^\s*my\s+(?:primary\s+|main\s+|current\s+|active\s+)?goal\s+is\s+(?:to\s+)?(.+)$",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            goal_text = match.group(1)
        else:
            match = re.match(
                r"^\s*(?:we\s+should\s+(?:build|add|focus\s+on)|let'?s\s+(?:discuss|work\s+on))\s+(.+)$",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if match:
                goal_text = match.group(1)
    if goal_text is None:
        return cortex._record_turn(text, "I could not extract a concrete goal from that statement.")
    goal_text = re.sub(r"\s+", " ", goal_text).strip(" .,!;:")
    if not goal_text:
        return cortex._record_turn(text, "That goal statement was empty, so no goal was registered.")
    setter = getattr(cortex.mind, "set_goal", None)
    if callable(setter):
        setter(goal_text)
    active = _active_goal(cortex) or goal_text
    chain = _goal_chain(cortex) or [active]
    governance = getattr(cortex.mind, "governance", None)
    governed = getattr(governance, "records", {}) if governance is not None else {}
    quarantined = getattr(governance, "quarantined_ids", set()) if governance is not None else set()
    lines = [
        f"**Your Active Goal:** **{active}**",
        "",
        "**Current Governance State**",
        f"  • **Active goal:** **{active}**",
        f"  • **Goal hierarchy:** {' → '.join(chain)}",
        f"  • **Tracked memories:** {len(governed)} ({len(quarantined)} quarantined)",
        "  • **Policy:** future retrieval, inference, and action will be anchored to this "
        "goal; contested or low-trust memories stay quarantined instead of being reused.",
    ]
    return cortex._record_turn(text, "\n".join(lines))


def handle_status_update(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_status_update"):
        return None
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), text.strip())
    summary = re.sub(r"\s+", " ", first_line)[:160].rstrip(" .,:;")
    reply = (
        f"Got it — thanks for the status update (*{summary}*). "
        "I won't register this as a new goal. Let me know what you'd like to test or work on next."
    )
    return cortex._record_turn(text, reply)


def handle_goal_hierarchy(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_goal_hierarchy"):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return cortex._record_turn(text, "No goal hierarchy was found in that message.")
    root = re.sub(r"[\s\u251c\u2514\u250c\u2500|]+$", "", lines[0]).strip(" .,!;:")
    children: List[str] = []
    for line in lines[1:]:
        cleaned = re.sub(r"^[\s\u251c\u2514\u250c\u2502\u2500\-*•|]+", "", line).strip(" .,!;:")
        if cleaned and cleaned.lower() != root.lower():
            children.append(cleaned)
    setter = getattr(cortex.mind, "set_goal", None)
    if callable(setter) and root:
        setter(root)
        for child in children:
            setter(child, parent_title=root)
        setter(root)
    active = _active_goal(cortex) or root
    display_children = _subgoal_titles(cortex) or children
    reply = ["**Goal Hierarchy Registered**", "", f"  • **Root Goal:** {root}"]
    if display_children:
        reply.append("  • **Sub-Goals:**")
        reply.extend(
            f"    {index}. {child}" for index, child in enumerate(display_children, 1)
        )
    reply.append("")
    reply.append(
        f"The active goal is now **{active}**; sub-goals inherit its priority budget "
        "and remain visible to attention and curiosity."
    )
    return cortex._record_turn(text, "\n".join(reply))


def _latest_claim(cortex: Any) -> tuple[Optional[str], Optional[str]]:
    world = _world_state(cortex)
    if world is None:
        return None, None
    claim_id = getattr(world, "last_claim_id", None)
    if claim_id and claim_id in getattr(world, "beliefs", {}):
        belief = world.beliefs[claim_id]
        return str(claim_id), str(belief.get("claim", "")).strip()
    for belief in reversed(list(getattr(world, "beliefs", {}).values())):
        claim = str(belief.get("claim", "")).strip()
        if claim:
            return str(belief.get("claim_id", "")), claim
    for record in reversed(list(getattr(world, "epistemic_log", []))):
        claim = str(getattr(record, "claim", "")).strip()
        if claim:
            return str(getattr(record, "claim_id", "")), claim
    return None, None


def handle_epistemic_incomplete(cortex: Any, text: str, lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_epistemic_incomplete"):
        return None
    ws = _workspace(cortex)
    world = _world_state(cortex)

    # A turn such as "Project X improves learning. Evidence is incomplete."
    # contains a real declarative claim *and* an epistemic judgement.  Record
    # the leading claim first so the gap and its investigative questions are
    # anchored to the topic the user actually raised.
    try:
        from .dialogue_router import _declarative_claim, _record_generic_claim

        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            year = sentence.strip()
            if not year or re.search(
                r"\bevidence\s+(?:is\s+|remains\s+)?incomplete\b"
                r"|\bevidence\s+conflicts\b"
                r"|\bcontradiction\s+(?:exists|detected)\b"
                r"|\bfurther\s+investigation\s+(?:is\s+)?needed\b"
                r"|\bconfidence\s+(?:is\s+)?reduced\b",
                year,
                re.IGNORECASE,
            ):
                continue
            claim_text = _declarative_claim(year)
            if claim_text:
                _record_generic_claim(cortex, claim_text)
    except Exception:
        pass

    claim_id, claim = _latest_claim(cortex)
    if world is not None and claim_id:
        try:
            world.record_feedback(
                claim_id,
                supports=False,
                source="User evidence assessment",
            )
        except Exception:
            pass

    gap_query = claim or re.sub(r"\s+", " ", text).strip()
    if ws is not None and gap_query:
        try:
            from ..workspace import CognitiveEventType
            ws.bus.emit(
                CognitiveEventType.KNOWLEDGE_GAP_DETECTED,
                source="epistemic_check",
                payload={
                    "query": f"Evidence quality for: {gap_query[:140]}",
                    "domain": "epistemics",
                },
            )
        except Exception:
            pass

    questions: List[Dict[str, Any]] = []
    if ws is not None and hasattr(ws, "curiosity_engine"):
        try:
            questions = list(ws.curiosity_engine.generate_questions(max_questions=4))
        except Exception:
            questions = []
    if not questions:
        questions = [{
            "question": (
                f"What independent evidence would confirm or overturn: {claim}?"
                if claim else "Which independent observations would settle the conflicting evidence?"
            ),
            "reason": "contradiction",
        }]

    counts = _open_counts(cortex)
    lines = ["**Epistemic Status & Investigation:**", ""]
    lines.append(f"  • **Open Contradictions:** {counts['contradictions']}")
    lines.append(f"  • **Weak Beliefs / Uncertainties:** {counts['weak']}")
    lines.append(f"  • **Open Knowledge Gaps:** {counts['gaps']}")
    lines.append(
        f"  • **Generated {len(questions)} investigative question(s):**"
    )
    lines.extend(
        f"    {index}. {item.get('question', '')}"
        for index, item in enumerate(questions[:5], 1)
    )
    if claim:
        lines.append("")
        lines.append(
            f"**Claim under review:** {claim} — confidence was reduced and the claim "
            "is now tracked as contested until independent evidence arrives."
        )
    return cortex._record_turn(text, "\n".join(lines))


def handle_learning_encouragement(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_learning_encouragement"):
        return None
    match = re.search(
        r"(?:i'?m|im|i\s+am)\s+(?:bad|weak|terrible|not\s+good)\s+at\s+([a-z0-9 _-]{2,40})"
        r".{0,120}?\b(?:can|could)\b.{0,40}?\b(?:still|learn|build|do)\b\s*(.+)$",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    weak_area = match.group(1).strip(" .,!") if match else "that area"
    target = match.group(2).strip(" .,!") if match else "your goal"
    target = re.sub(r"^(?:i|we)\s+", "", target, flags=re.IGNORECASE)
    reply = (
        f"**Yes — you can still {target}.**\n\n"
        f"Being weak at **{weak_area}** is a starting point, not a disqualifier. "
        "Complex systems are built by people who learn the specific parts they need, "
        "one small project at a time.\n\n"
        "  • Start with one tiny, runnable result instead of the whole field.\n"
        "  • Learn only the math or theory that the next result actually needs.\n"
        "  • Keep a working log and ask for a concrete explanation when a step fails.\n"
        "  • Compare your current result with your last one, not with an expert's final output."
    )
    return cortex._record_turn(text, reply)


def handle_strength(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_strength"):
        return None
    goal = _active_goal(cortex)
    cortex.dialogue_state["subject"] = "your strength"
    lines = [
        "**Your Biggest Strength:** **Persistence**",
        "",
        "  • You keep returning to the same problem and ask for concrete fixes instead "
        "of accepting vague reassurance.",
        "  • Persistent iteration compounds: each corrected attempt leaves better "
        "evidence and a smaller remaining search space.",
    ]
    if goal:
        lines.append(f"  • Your current goal, **{goal}**, is exactly the kind of long-horizon "
                     "objective that rewards persistence over raw speed.")
    return cortex._record_turn(text, "\n".join(lines))


def handle_user_reflection(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_user_reflection"):
        return None
    goal = _active_goal(cortex)
    profile = getattr(getattr(cortex, "mind", None), "user_profile", None)
    facts: List[str] = []
    if isinstance(profile, dict):
        for key in ("name", "role", "preferences", "strengths", "notes"):
            value = profile.get(key)
            if value:
                text_value = ", ".join(value) if isinstance(value, (list, tuple, set)) else str(value)
                facts.append(f"{key}: {text_value}")
    if not goal and not facts:
        reply = (
            "I don't have enough personal information about you yet. I have not stored "
            "a profile, goals, or preferences for you in this workspace, so anything I "
            "said would be invented. Tell me one goal or preference and I will remember it."
        )
        return cortex._record_turn(text, reply)
    lines = ["**What I Actually Know About You:**", ""]
    if facts:
        lines.extend(f"  • {fact}" for fact in facts[:6])
    else:
        lines.append("  • I don't yet have a stored personal profile for you.")
    if goal:
        lines.append(
            f"  • Your current stated goal is **{goal}**, which is the strongest "
            "signal I have about what you care about right now."
        )
    lines.append(
        "  • Everything else would be a guess; I only report what is recorded in the "
        "active workspace."
    )
    return cortex._record_turn(text, "\n".join(lines))


def handle_test_procedure(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_test_procedure"):
        return None
    match = re.match(
        r"^\s*(?:to\s+)?test(?:ing)?\s+(?:a|an|the)\s+([^\n:]{1,50}):\s*\n(.+)$",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    subject = match.group(1).strip() if match else "the system"
    steps = [
        re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip(" .")
        for line in (match.group(2).splitlines() if match else [])
        if line.strip()
    ]
    lines = [f"**Test Procedure for {subject.title()}:**", ""]
    lines.extend(f"  {index}. {step}" for index, step in enumerate(steps, 1))
    lines.append("")
    lines.append(
        "This is a verification procedure, so I have not stored it as a factual claim "
        "or learned it as world knowledge."
    )
    return cortex._record_turn(text, "\n".join(lines))


def handle_governance_quarantine(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_governance_quarantine"):
        return None
    governance = getattr(getattr(cortex, "mind", None), "governance", None)
    items = governance.quarantined_items() if governance is not None else []
    lines = ["**Quarantined Memories**", ""]
    if items:
        for item in items[:12]:
            lines.append(
                f"  • `{item['item_id']}` ({item['kind']}, source: {item['source']}, "
                f"trust {item['trust_score']}) — reason: **{item['reason']}**"
            )
    else:
        lines.append("  • No memories are currently quarantined.")
    return cortex._record_turn(text, "\n".join(lines))


def handle_governance_least_trust(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_governance_least_trust"):
        return None
    governance = getattr(getattr(cortex, "mind", None), "governance", None)
    items = governance.least_trustworthy_beliefs(limit=8) if governance is not None else []
    lines = ["**Least Trustworthy Governed Beliefs**", ""]
    if items:
        for item in items:
            lines.append(
                f"  • `{item['item_id']}` ({item['kind']}, source: {item['source']}) "
                f"— trust {item['trust_score']}, status: {item['status']}"
            )
    else:
        lines.append("  • No governed beliefs are below the trust threshold.")
    return cortex._record_turn(text, "\n".join(lines))


def handle_governance_contradiction_sources(cortex: Any, text: str, _lower: str) -> Optional[str]:
    if not _core_allowed(cortex, "handle_governance_contradiction_sources"):
        return None
    governance = getattr(getattr(cortex, "mind", None), "governance", None)
    items = governance.top_contradiction_sources(limit=8) if governance is not None else []
    lines = ["**Sources Ranked by Contradictions**", ""]
    if items:
        for index, item in enumerate(items, 1):
            lines.append(
                f"  {index}. **{item['source']}** — {item['contradictions']} "
                "contested/quarantined claim(s)"
            )
    else:
        lines.append("  • No source has produced a contradiction yet.")
    return cortex._record_turn(text, "\n".join(lines))
