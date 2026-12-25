"""Unified planner for bounded desktop action workflows.

The planner turns an ordered natural-language request into known action steps,
executes them through the existing Noetic dispatcher, verifies each result, and
stops when a step fails or cannot be verified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional


@dataclass
class PlannedAction:
    command: str
    kind: str
    target: str = ""
    requires_approval: bool = False


@dataclass
class ActionPlan:
    goal: str
    steps: List[PlannedAction] = field(default_factory=list)
    experience_count: int = 0


class UnifiedActionPlanner:
    """Plan and execute short workflows using registered deterministic actions."""

    _SENSITIVE = re.compile(
        r"\b(send|delete|remove|purchase|buy|pay|checkout|submit|confirm)\b",
        re.IGNORECASE,
    )

    def __init__(self, dispatcher: Any) -> None:
        self.dispatcher = dispatcher

    @staticmethod
    def _clean(text: str) -> str:
        clean = str(text or "").strip()
        clean = re.sub(
            r"^(?:(?:hey\s+noetic|noetic)[,\s]+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?",
            "",
            clean,
            flags=re.IGNORECASE,
        )
        return re.sub(r"\s+please[.!?]*$", "", clean, flags=re.IGNORECASE).strip().strip(" .!?")

    def plan(self, request: str) -> Optional[ActionPlan]:
        """Return a complete plan only when all steps use known action grammar."""
        goal = self._clean(request)
        if not goal:
            return None
        commands = [
            part.strip(" ,.!?")
            for part in re.split(r"\s+(?:and then|then|after that)\s+", goal, flags=re.IGNORECASE)
        ]
        if len(commands) > 8 or not all(self.dispatcher.supports_desktop_command(part) for part in commands):
            return None
        steps = [self._step(command) for command in commands]
        for index, step in enumerate(steps):
            if step.kind == "key" and step.target.lower() in {"enter", "return"} and index > 0 and steps[index - 1].kind == "type":
                step.requires_approval = True
        plan = ActionPlan(goal=goal, steps=steps)
        experience = self.dispatcher.find_action_experience(goal)
        plan.experience_count = int(experience.get("success_count", 0)) if experience else 0
        return plan

    def _step(self, command: str) -> PlannedAction:
        value = command.strip()
        low = value.lower()
        kind = "desktop_action"
        target = ""
        if re.search(r"\b(?:read|look at|describe|what(?:'s| is) on)\b.*\bscreen\b", low):
            kind = "read_screen"
        elif re.match(r"(?:click|tap)\b", low):
            kind = "click"
            target = re.sub(r"^(?:click|tap)\s+(?:on\s+)?(?:the\s+)?", "", value, flags=re.IGNORECASE).strip(" .!?")
        elif re.match(r"type\b", low):
            kind = "type"
        elif re.match(r"press\b", low):
            kind = "key"
            target = re.sub(r"^press\s+", "", value, flags=re.IGNORECASE).strip(" .!?")
        elif re.search(r"\b(?:email|mail|inbox)\b", low):
            kind = "email"
        elif re.search(r"\b(?:play|watch|video)\b", low):
            kind = "video"
        return PlannedAction(
            command=value,
            kind=kind,
            target=target,
            requires_approval=bool(
                re.match(r"^(?:send|delete|remove|purchase|buy|pay|checkout|submit|confirm)\b", value, re.IGNORECASE)
                or (kind == "click" and self._SENSITIVE.search(target))
            ),
        )

    def execute(
        self,
        plan: ActionPlan,
        run_step: Callable[[str], Optional[str]],
    ) -> Dict[str, Any]:
        """Run ordered steps, verify each against the screen, then retain outcome."""
        results: List[Dict[str, Any]] = []
        success = True
        for index, step in enumerate(plan.steps, 1):
            if step.requires_approval:
                approval = self.dispatcher.request_action_approval(step.command)
                results.append({"step": index, "command": step.command, "status": "approval_required", "approval": approval})
                success = False
                break

            before = self.dispatcher.read_screen()
            response = run_step(step.command)
            action_result = getattr(self.dispatcher, "last_action_result", None)
            after = self.dispatcher.read_screen()
            verification = self.dispatcher.verify_action_result(step, action_result, before, after)
            step_ok = bool(response) and not (action_result or {}).get("error") and verification["verified"]
            results.append({
                "step": index,
                "command": step.command,
                "status": "verified" if step_ok else "verification_failed",
                "response": response,
                "verification": verification,
            })
            if not step_ok:
                success = False
                break

        self.dispatcher.record_action_experience(plan.goal, plan.steps, results, success)
        return {"success": success, "results": results, "experience_count": plan.experience_count}
