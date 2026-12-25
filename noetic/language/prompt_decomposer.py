"""
Prompt Decomposition Stage for NoeticMind.

Breaks large, compound, or multi-sentence requests into independent reasoning
sub-tasks with optional shared context, task roles, dependency flags, and
complexity estimates before routing and reasoning.
Connected to Core, ExecutiveController, SemanticFrameExtractor, CausalReasoningEngine,
GoalPlannerEngine, HumanLanguageVerbalizer, NLU, CognitiveCritic, and GlobalWorkspace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional


@dataclass
class SubPrompt:
    index: int
    text: str
    role: str  # causal | counterfactual | decision | abstraction | factual | clarification
    frame_type: str = "GENERAL_QUERY"
    independent: bool = True


@dataclass
class DecomposedPrompt:
    raw_text: str
    shared_context: str
    sub_prompts: List[SubPrompt] = field(default_factory=list)
    is_multi_part: bool = False
    independent_count: int = 0
    complexity_score: float = 0.25


class PromptDecomposer:
    """Breaks large requests into independent reasoning tasks with shared-context isolation."""

    _TASK_VERB_RE = re.compile(
        r"^(?:write|create|build|implement|explain|analyze|analyse|compare|predict|evaluate|rank|trace|describe|summarize|identify|check|determine|assess|why|what|how|should|did|do|does|is|are|can|could)\b",
        re.IGNORECASE,
    )

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self._frame_extractor: Any = None
        self._causal_engine: Any = None
        self._executive: Any = None
        self._workspace: Any = None
        self._nlu: Any = None
        self._verbalizer: Any = None
        self._goal_planner: Any = None
        self._critic: Any = None
        self.decomposed_count: int = 0
        self.last_decomposed: Optional[DecomposedPrompt] = None
        self.task_history: List[Dict[str, Any]] = []

    @staticmethod
    def _classify_sub_role(sub: str) -> str:
        low = (sub or "").lower()
        if any(k in low for k in ("cause", "causal", "why", "contributed", "rank them", "confounder")):
            return "causal"
        if any(k in low for k in ("had not", "without", "if ")):
            return "counterfactual"
        if any(k in low for k in ("should ", "option ", "abandon", "reduce ")):
            return "decision"
        if any(k in low for k in ("tradeoff", "like ", "complex systems", "connects", "relationship between", "deeper principle")):
            return "abstraction"
        return "factual"

    @staticmethod
    def _split_compound_clauses(body: str) -> List[str]:
        """Split a large request on blank-line paragraphs, task headers, numbered items, or distinct task sentences."""
        # 0. Blank-line-separated independent paragraphs/questions (keep each scenario + its question intact!)
        raw_para_blocks = [b.strip() for b in re.split(r"\n\s*\n+", (body or "").strip()) if b.strip()]
        # Drop standalone label headers ("Question 1", "Part 2:") and merge "Prompt ending with:" + following block
        para_blocks: List[str] = []
        i_blk = 0
        while i_blk < len(raw_para_blocks):
            blk = raw_para_blocks[i_blk]
            if re.match(r"^(?:question|part|task|problem)\s*\d+\s*[:.)]*$", blk, flags=re.IGNORECASE):
                i_blk += 1
                continue
            if blk.endswith(":") and i_blk + 1 < len(raw_para_blocks):
                nxt = raw_para_blocks[i_blk + 1]
                if not re.match(r"^(?:question|part|task|problem)\s*\d+\s*[:.)]*$", nxt, flags=re.IGNORECASE):
                    para_blocks.append(f"{blk}\n{nxt}")
                    i_blk += 2
                    continue
            para_blocks.append(blk)
            i_blk += 1
        if len(para_blocks) >= 2:
            if sum(1 for b in para_blocks if re.match(r"^\s*\d+[.)]\s+", b)) >= 2:
                return para_blocks
            # Group preceding premise paragraphs with their following question paragraph,
            # keeping explicit reset cues ("Now forget that example.") as separate turns.
            grouped: List[str] = []
            pending_para: List[str] = []
            for b in para_blocks:
                b_low = b.lower().strip()
                if re.match(r"^(?:now\s+)?(?:forget|ignore|clear)\s+(?:that|the\s+previous)\b", b_low):
                    if pending_para:
                        grouped.append(" ".join(pending_para))
                        pending_para.clear()
                    grouped.append(b)
                elif "?" in b or (PromptDecomposer._TASK_VERB_RE.match(b) and len(b.split()) >= 5):
                    if pending_para:
                        grouped.append("\n".join(pending_para + [b]))
                        pending_para.clear()
                    else:
                        grouped.append(b)
                else:
                    pending_para.append(b)
            if pending_para:
                grouped.append(" ".join(pending_para))
            q_or_task_blocks = [
                b for b in grouped
                if "?" in b or (PromptDecomposer._TASK_VERB_RE.match(b) and len(b.split()) >= 5)
            ]
            if len(q_or_task_blocks) >= 2:
                return grouped

        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]

        # 1. Explicit numbered/task headers ("1.", "1)", "Task 1:", "Part 1:", "- Explain...")
        task_hdr_indices = [
            i for i, ln in enumerate(lines)
            if re.match(r"^(?:\d+[.)]\s+|(?:task|part|step|question)\s*\d+\s*[:.)]\s+)", ln, flags=re.IGNORECASE)
        ]
        if len(task_hdr_indices) >= 2:
            return [
                re.sub(r"^(?:\d+[.)]\s+|(?:task|part|step|question)\s*\d+\s*[:.)]\s+)", "", lines[i], flags=re.IGNORECASE).strip()
                for i in task_hdr_indices
            ]

        # 2. Bulleted imperatives ("- Explain ...", "- Predict ...")
        bullet_tasks = [
            ln.lstrip("-•* ").strip()
            for ln in lines
            if re.match(r"^[-•*]\s+", ln) and PromptDecomposer._TASK_VERB_RE.match(ln.lstrip("-•* ").strip())
        ]
        if len(bullet_tasks) >= 2:
            return bullet_tasks

        # Merge "Then explain:\n- item1\n- item2" into a single clause before splitting
        merged_body = re.sub(
            r":\s*\n((?:\s*[-•*]\s+[^\n]+\n?)+)",
            lambda m: ": " + ", ".join(
                ln.strip().lstrip("-•* ").strip() for ln in m.group(1).splitlines() if ln.strip()
            ) + "\n",
            body,
        )
        # 3. Sentence & discourse splitting ("First, ... Then, ... Finally, ... Also, ...", or multiple question lines)
        raw_clauses = re.split(
            r"(?<=[.!?])\s+|\n+|;\s+|\b(?:then|finally|additionally|furthermore|secondly|thirdly|next|moreover)\s*,\s*|\b(?:and\s+also|and\s+finally)\s+",
            merged_body,
            flags=re.IGNORECASE,
        )
        # If multiple lines are separate questions (e.g. a 10-30 question batch), split by line first when >= 2 question lines exist
        q_lines = [ln.strip() for ln in body.splitlines() if ln.strip() and "?" in ln]
        if len(q_lines) >= 2 and len(q_lines) == len([ln for ln in body.splitlines() if ln.strip()]):
            return q_lines
        cleaned: List[str] = []
        for cl in raw_clauses:
            c = re.sub(r"^(?:(?:first|second|third|also)\s*,\s*|then\s+)", "", cl.strip(), flags=re.IGNORECASE).strip()
            if not c:
                continue
            # Split ", and <task_verb> ..." when both sides are independent reasoning tasks
            sub_and = re.split(
                r",\s+and\s+(?=(?:explain|analyze|analyse|compare|predict|evaluate|rank|trace|why|what|how|should)\b)",
                c,
                flags=re.IGNORECASE,
            )
            for s in sub_and:
                s = s.strip()
                if len(s.split()) >= 3 or "?" in s:
                    cleaned.append(s)

        # Attach preceding declarative premise sentences to the next question/task instead of dropping them
        task_clauses: List[str] = []
        pending_premises: List[str] = []
        for c in cleaned:
            if "?" in c or PromptDecomposer._TASK_VERB_RE.match(c):
                if pending_premises:
                    task_clauses.append(" ".join(pending_premises + [c]))
                    pending_premises.clear()
                else:
                    task_clauses.append(c)
            else:
                pending_premises.append(c)
        if pending_premises and len(task_clauses) >= 1:
            # Any declarative clauses left after the final task are constraints or
            # continuation of that task (e.g. "If amount <= 0, raise ValueError.",
            # "Rules and edge cases: ..."). They must stay attached to it: dropping
            # them here or promoting them to independent sub-tasks loses requirements
            # before code generation.
            task_clauses[-1] = " ".join([task_clauses[-1]] + pending_premises)
        return task_clauses if len(task_clauses) >= 2 else [body]

    def decompose(self, text: str) -> DecomposedPrompt:
        raw = (text or "").strip()
        orig_raw = raw
        if not raw:
            dp = DecomposedPrompt(raw_text="", shared_context="", sub_prompts=[], is_multi_part=False, independent_count=0, complexity_score=0.0)
            self.last_decomposed = dp
            return dp

        low_raw = raw.lower()
        # Strip standalone intro headers like "Remember this:" before decomposing
        raw_clean = re.sub(r"(?im)^(?:remember(?:\s+this)?|note(?:\s+this)?|please\s+remember)\s*:\s*\n+", "", raw).strip()
        if raw_clean != raw:
            raw = raw_clean
            low_raw = raw.lower()

        q_cnt = len(re.findall(r"\?", raw))
        has_facts_meta = "what facts did you use" in low_raw or "what facts" in low_raw
        is_syllogism_block = bool(
            (q_cnt <= 1 or (q_cnt <= 2 and has_facts_meta))
            and re.search(r"\b(?:all|every|some|no)\s+[a-z0-9_-]+\s+(?:is|are)\b", low_raw)
            and re.search(
                r"\b(?:(?:can|does)\s+(?:(?:any|a|an|every|some|the)\s+)?[a-z0-9_-]+[^?\n]{1,35}\?|what\s+can\s+be\s+inferred|does\s+that\s+mean\b|what\s+is\s+(?:a|an|the)?\s*[a-z0-9_-]+\?)",
                low_raw,
            )
        )
        is_comparative_block = bool(
            re.search(
                r"\b(?:older|younger|taller|shorter|larger|bigger|smaller|faster|slower|heavier|lighter|higher|lower)\s+than\b",
                low_raw,
            )
            and re.search(r"\b(?:tallest|shortest|oldest|youngest|largest|smallest|biggest|fastest|slowest|heaviest|lightest|highest|lowest)\b", low_raw)
        )
        is_multi_audience_explain = bool(
            re.match(r"^\s*(?:explain|describe|teach)\s+.+?\s+(?:to|for)\s*:\s*\n", low_raw)
        )
        is_premise_plus_single_goal = bool(
            "\n" in raw
            and len(re.findall(r"\?", raw)) <= 1
            and not re.search(r"(?im)^\s*\d+[.)]\s+", raw)
            and re.search(
                r"(?:^|\n)\s*(?:why\s+might|why\s+did|why\s+would|when\s+(?:she|he|they)\s+came\s+back|what\s+would\s+(?:she|he|they)\s+(?:most\s+likely\s+)?find|create\s+(?:a|an)\s+(?:realistic\s+)?(?:[\w-]+\s+){0,2}plan|give\s+\d+\s+useful\s+(?:ways|survival\s+uses|uses)|how\s+can)\b",
                low_raw,
            )
        )

        from ..reasoning.constraint_design import ConstraintDesignEngine
        para_blocks = [b.strip() for b in re.split(r"\n\s*\n+", raw) if b.strip()]
        has_multi_para_questions = len(para_blocks) >= 2 and sum(1 for b in para_blocks if "?" in b) >= 2
        is_single_constraint = (
            not has_multi_para_questions
            and ConstraintDesignEngine.is_constraint_problem(raw)
            and len(ConstraintDesignEngine._split_scenarios(raw)) <= 1
        )

        raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        is_multiline_question_batch = (
            len(raw_lines) >= 3
            and sum(1 for ln in raw_lines if ln.rstrip().endswith("?")) == len(raw_lines)
        )
        is_numbered_question_batch = is_multiline_question_batch or (
            len(re.findall(r"(?:^|\s)\d+[.)]\s+", raw)) >= 2
            and len(re.findall(r"\?", raw)) >= 2
        )

        # Keep single unified specialized scenarios intact (Option A/B/C matrix, single Causal Graph, syllogisms, constraint problems, or premise+goal)
        is_single_specialized = (not is_numbered_question_batch) and (
            ("option a" in low_raw and "option b" in low_raw)
            or ("causal graph" in low_raw and len(re.findall(r"\?", raw)) <= 1)
            or is_syllogism_block
            or is_comparative_block
            or is_multi_audience_explain
            or is_premise_plus_single_goal
            or is_single_constraint
            or any(k in low_raw for k in ("without retrieving", "do not retrieve", "deepest abstract pattern", "stored facts", "launch failed", "pilot failed", "what lesson should be stored", "reevaluate", "following properties", "properties:", "specifications:"))
        )

        shared_context = ""
        body = raw
        q_split = re.split(r"\bquestion\s*:\s*", raw, maxsplit=1, flags=re.IGNORECASE)
        if len(q_split) == 2:
            shared_context = q_split[0].strip()
            body = q_split[1].strip()
        else:
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            first_task_idx = next(
                (i for i, ln in enumerate(lines) if re.match(r"^(?:\d+[.)]\s+|(?:task|part|step)\s*\d+\s*[:.)]\s+)", ln, flags=re.IGNORECASE)),
                None,
            )
            if first_task_idx is not None and first_task_idx > 0:
                shared_context = "\n".join(lines[:first_task_idx]).strip()
                body = "\n".join(lines[first_task_idx:]).strip()
            else:
                m_inline = re.search(r"(?:^|\s)(?=\d+[.)]\s+)", raw)
                if m_inline and m_inline.start() > 0 and is_numbered_question_batch:
                    shared_context = raw[:m_inline.start()].strip()
                    body = raw[m_inline.start():].strip()

        parts = (
            raw_lines if is_multiline_question_batch
            else ([body] if is_single_specialized else self._split_compound_clauses(body))
        )

        # Merge tiny trailing "Explain." / "Explain your reasoning." into the preceding question if it's not an independent task
        merged_parts: List[str] = []
        for p in parts:
            if re.match(r"^(?:remember(?:\s+this)?|note(?:\s+this)?|please\s+remember|here\s+are\s+(?:the|my)\s+\w+)\s*:\s*$", p.strip(), flags=re.IGNORECASE):
                continue
            if merged_parts and re.match(r"^(?:explain(?:\s+your\s+reasoning)?|justify|elaborate)[.!?]*$", p.strip(), flags=re.IGNORECASE):
                merged_parts[-1] = f"{merged_parts[-1]} {p}".strip()
            else:
                merged_parts.append(p)
        parts = merged_parts

        # A single-line prompt whose own sentences supply the premises for a
        # question/comparison is one coherent reasoning turn.  Splitting
        # "A believes X. B observes Y. What happens?" into fragments strips
        # the premise from the question before any engine sees it.  Explicit
        # numbered/bulleted task lists and multi-line batches still decompose.
        from .retrieval_filter import is_self_contained_reasoning
        _has_task_structure = bool(
            len([ln for ln in raw.splitlines() if ln.strip()]) > 1
            or re.search(r"(?im)^\s*(?:\d+[.)]|[-*•])\s+", raw)
            or re.search(r"\b(?:first|second|third|then|finally)\s*,\s*", low_raw)
        )
        if (
            not is_numbered_question_batch
            and not _has_task_structure
            and len(parts) > 1
            and is_self_contained_reasoning(raw)
        ):
            parts = [raw]

        sub_prompts: List[SubPrompt] = []
        for idx, p in enumerate(parts, 1):
            role = self._classify_sub_role(p)
            ft = role.upper()
            if self._frame_extractor is not None and hasattr(self._frame_extractor, "extract"):
                ft = self._frame_extractor.extract(p, emit_event=False).frame_type
            # A sub-task is independent if there is no shared_context or it has its own self-contained subject
            is_indep = (not shared_context) or len(p.split()) >= 5
            sub_prompts.append(SubPrompt(index=idx, text=p, role=role, frame_type=ft, independent=is_indep))

        distinct_roles = {sp.role for sp in sub_prompts}
        distinct_frames = {sp.frame_type for sp in sub_prompts}
        # Multi-part when we have >=2 independent reasoning tasks (and not a single-scenario Question: block with same causal focus)
        is_multi_part = (
            not is_single_specialized
            and len(sub_prompts) >= 2
            and (
                not shared_context
                or len(distinct_roles) >= 2
                or len(distinct_frames) >= 2
                or q_cnt >= 2
                or any(k in low_raw for k in ("task 1", "part 1", "1)", "2)", "first,", "then,", "finally,", "also,"))
            )
        )
        independent_count = sum(1 for sp in sub_prompts if sp.independent)
        complexity = min(1.0, round(0.20 + 0.15 * len(sub_prompts) + (0.20 if shared_context else 0.0), 3))

        dp = DecomposedPrompt(
            raw_text=orig_raw,
            shared_context=shared_context,
            sub_prompts=sub_prompts,
            is_multi_part=is_multi_part,
            independent_count=independent_count,
            complexity_score=complexity,
        )
        self.decomposed_count += 1
        self.last_decomposed = dp
        self.task_history.append({"parts": len(sub_prompts), "independent": independent_count, "multi_part": is_multi_part})
        self.task_history = self.task_history[-50:]

        ws = self._workspace or getattr(self.mind, "workspace", None)
        if ws is not None:
            from ..workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "PROMPT_DECOMPOSED", None)
            if evt is not None:
                ws.bus.emit(
                    evt,
                    source="prompt_decomposer",
                    payload={
                        "parts": len(sub_prompts),
                        "independent": independent_count,
                        "roles": sorted(distinct_roles),
                        "complexity": complexity,
                        "multi_part": is_multi_part,
                    },
                )
        return dp

    def stats(self) -> Dict[str, Any]:
        return {
            "decomposed_count": self.decomposed_count,
            "last_parts": len(self.last_decomposed.sub_prompts) if self.last_decomposed else 0,
            "last_independent": self.last_decomposed.independent_count if self.last_decomposed else 0,
            "last_complexity": self.last_decomposed.complexity_score if self.last_decomposed else 0.0,
            "connected_to_core": self.mind is not None,
        }
