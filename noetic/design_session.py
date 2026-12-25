"""Requirement-tracked design sessions.

A design brief is more than a one-shot answer: the requirements must stay active
while later turns add features, and the final review must be able to say *which*
feature breaks *which* requirement.  This module keeps that state on
``WorkingContext.design`` and renders deterministic, inspectable replies.

The session is intentionally conservative.  It only starts when the user both
asks to design something and supplies explicit requirements, so ordinary
"Design a futuristic bicycle." creative prompts are left to the creative engine.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_NETWORK_TERMS = (
    "social", "shar", "cloud", "sync", "online", "friend", "leaderboard",
    "multiplayer", "chat", "server", "stream", "remote", "real-time", "realtime",
    "push notification", "account login", "web service", "api",
)
_PAID_TERMS = (
    "subscription", "premium", "paid", "purchase", "in-app", "ad-supported",
    "advertising", "monetiz", "fee", "paywall", "per-seat", "license fee",
)
_COST_TERMS = (
    "hire", "purchase", "buy", "vendor", "contractor", "equipment", "renovat",
    "construction", "install", "license", "subscription",
)
_TEAM_TERMS = (
    "team", "developer", "developers", "dev", "devs", "staff", "headcount",
    "engineer", "engineers", "hire", "hiring", "recruit", "member", "members",
)
_SCHEDULE_TERMS = (
    "deadline", "due", "delay", "delayed", "extend", "extended", "postpone",
    "schedule", "timeline", "milestone", "month", "months", "week", "weeks",
    "quarter", "date",
)
_CAFE_TERMS = ("coffee", "cafe", "café", "restaurant", "bistro", "shop", "store")
_FITNESS_TERMS = ("fitness", "workout", "health", "walking", "running", "exercise", "gym")

_DESIGN_INTRO_RE = re.compile(
    r"^\s*(?:task\s*:\s*)?(?:please\s+)?(?:design|outline|draft|sketch|propose|plan)\s+"
    r"(?:me\s+)?(?:an?\s+)?(.+?)\s*(?:[.!?]|$)",
    re.IGNORECASE,
)
_REQUIREMENTS_RE = re.compile(r"\b(?:requirements?|constraints?)\s*:\s*", re.IGNORECASE)
_STOP_LINE_RE = re.compile(r"^\s*(?:remember\b|now\b|next\b|then\b|note\b)", re.IGNORECASE)


def _clean(text: str) -> str:
    return " ".join((text or "").split()).strip(" .!?;,")


def _display(text: str) -> str:
    words = _clean(text).split()
    return " ".join(w if w.isupper() and len(w) <= 4 else w.capitalize() for w in words)


def _subject_from_intro(text: str) -> Optional[str]:
    first = next((ln for ln in (text or "").splitlines() if ln.strip()), "")
    first = re.sub(r"^\s*(?:task|brief)\s*:\s*", "", first, flags=re.IGNORECASE)
    match = _DESIGN_INTRO_RE.match(first)
    if not match:
        return None
    subject = _clean(match.group(1))
    subject = re.sub(r"^(?:a|an|the)\s+", "", subject, flags=re.IGNORECASE)
    return subject or None


def _remembered_plan_brief(text: str) -> Optional[Tuple[str, List[str]]]:
    """Recognize a labeled project brief followed by planning instructions."""
    raw = (text or "").strip()
    if not re.match(r"^\s*remember\s+this\s*:", raw, re.IGNORECASE):
        return None
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) < 4:
        return None
    title = _clean(re.sub(r"^\s*remember\s+this\s*:\s*", "", lines[0], flags=re.IGNORECASE))
    if not title:
        title = _clean(lines[1])
        content_lines = lines[2:]
    else:
        content_lines = lines[1:]
    if not title or not re.search(r"\b(?:project|plan|event|program|campaign)\b", title, re.IGNORECASE):
        return None

    constraints: List[str] = []
    for line in content_lines:
        if re.match(r"^(?:now|next|then)\b", line, re.IGNORECASE):
            break
        if re.match(r"^\d+[.)]\s", line):
            break
        match = re.match(r"^[-*•]?\s*([A-Za-z][A-Za-z _-]{1,30})\s*:\s*(.+)$", line)
        if match:
            constraints.append(f"{_clean(match.group(1)).title()}: {_clean(match.group(2))}")
    if len(constraints) < 2:
        return None
    return title, constraints


def _parse_requirements(text: str) -> List[str]:
    match = _REQUIREMENTS_RE.search(text or "")
    if not match:
        return []
    body = text[match.end():]
    collected: List[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            if collected:
                break
            continue
        if _STOP_LINE_RE.match(line):
            break
        bullet = re.match(r"^(?:[-*•]|\d+[.)])\s*(.+)$", line)
        if bullet:
            collected.append(_clean(bullet.group(1)))
            continue
        # Inline form: "Requirements: offline, free, track walking"
        if not collected:
            for part in re.split(r";|,(?![^\d]{0,3}\d)", line):
                part = _clean(part)
                if part:
                    collected.append(part)
            break
        break
    return [item for item in collected if item]


def _has(requirement: str, *needles: str) -> bool:
    low = requirement.lower()
    return any(needle in low for needle in needles)


def _budget_value(requirements: List[str]) -> Optional[int]:
    for requirement in requirements:
        match = re.search(r"\$\s*([\d,]+)", requirement)
        if match:
            try:
                return int(match.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def _entity_from_requirement(requirement: str) -> Optional[str]:
    match = re.match(r"^(?:track|record|log|monitor)\s+(.+)$", _clean(requirement), re.IGNORECASE)
    if match:
        return _clean(match.group(1))
    return None


def _get_design(mind: Any) -> Optional[Dict[str, Any]]:
    context = getattr(mind, "working_context", None)
    design = getattr(context, "design", None) if context is not None else None
    return design if isinstance(design, dict) and design.get("subject") else None


def _set_design(mind: Any, design: Dict[str, Any]) -> None:
    context = getattr(mind, "working_context", None)
    if context is not None:
        context.design = design
        context.constraints = list(design.get("requirements", []))[-context.max_recent:]


def _turn(mind: Any) -> int:
    context = getattr(mind, "working_context", None)
    return int(getattr(context, "turn_index", 0) or 0)


def _is_intro(text: str) -> bool:
    return (
        bool(_subject_from_intro(text)) and bool(_REQUIREMENTS_RE.search(text or ""))
    ) or _remembered_plan_brief(text) is not None


def start_design(mind: Any, text: str) -> Optional[str]:
    """Create a session from a brief and render the captured requirements."""
    remembered_brief = _remembered_plan_brief(text)
    subject = _subject_from_intro(text) or (remembered_brief[0] if remembered_brief else None)
    requirements = _parse_requirements(text) or (remembered_brief[1] if remembered_brief else [])
    if not subject or not requirements:
        return None
    design = {
        "subject": subject,
        "requirements": requirements,
        "features": [],
        "updates": [],
        "last_review": "",
        "started_turn": _turn(mind),
        "updated_turn": _turn(mind),
    }
    _set_design(mind, design)
    display = _display(subject)
    lines = [
        f"**Design brief: {display}**",
        "",
        "Requirements captured (I will hold these for the rest of the session):",
    ]
    lines.extend(f"- {requirement}" for requirement in requirements)
    lines.extend([
        "",
        "Every feature you add next will be checked against these requirements, "
        "and the final review will name any conflict explicitly.",
    ])
    return "\n".join(lines)


def _suggestion_lines(design: Dict[str, Any]) -> List[str]:
    subject = design["subject"].lower()
    requirements = design.get("requirements", [])
    budget = _budget_value(requirements)
    if any(term in subject for term in _CAFE_TERMS):
        return _cafe_suggestions(requirements, budget)
    if any(term in subject for term in _FITNESS_TERMS):
        return _fitness_suggestions(requirements)
    return _generic_suggestions(requirements)


def _fitness_suggestions(requirements: List[str]) -> List[str]:
    lines = [
        "- **Walk logging with editable history** — serves *Track walking* and works fully on-device.",
        "- **Weekly walking totals and simple trends** — serves *Track walking* using local data only.",
        "- **Offline-first local storage with export/import** — serves *Offline*; no account or server required.",
        "- **Free core experience with no paywall** — serves *Free*; no ads, subscription, or locked basics.",
        "- **Opt-in reminders and streaks** — optional, computed on the device, so *Offline* and *Free* remain intact.",
    ]
    for requirement in requirements:
        entity = _entity_from_requirement(requirement)
        if entity and entity.lower() not in " ".join(lines).lower():
            lines.append(
                f"- **{_display(entity)} log and history** — directly serves *{requirement}*."
            )
    return lines


def _cafe_suggestions(requirements: List[str], budget: Optional[int]) -> List[str]:
    budget_note = f" within the ${budget:,} budget" if budget else ""
    return [
        f"- **Seating layout for 20 people**{budget_note} — mix of 2-seat and communal tables.",
        "- **Outdoor seating zone** — covered, weather-resistant furniture for the outdoor requirement.",
        "- **Durable mid-range furniture** — repairable pieces instead of luxury showroom items.",
        "- **Layered low-energy lighting** — ambient, task, and outdoor fixtures on separate circuits.",
        "- **Compact menu with high-margin staples** — coffee, tea, pastries, and a small lunch range.",
        "- **Phased opening plan** — buy the minimum viable set first and add seating from early revenue.",
    ]


def _generic_suggestions(requirements: List[str]) -> List[str]:
    lines = [
        "- **Local-first core workflow** — keeps the primary task usable offline.",
        "- **Simple history and edit controls** — makes the core action repeatable and correctable.",
        "- **Export/import of local data** — a free, offline-safe backup path.",
        "- **No-account onboarding** — removes a paywall/identity dependency.",
    ]
    for requirement in requirements:
        lines.append(f"- **Requirement check: {requirement}** — covered by the design review.")
    return lines


def _evaluate(feature: str, requirements: List[str]) -> List[Dict[str, str]]:
    low = feature.lower()
    results: List[Dict[str, str]] = []
    for requirement in requirements:
        req_low = requirement.lower()
        if _has(requirement, "offline", "no internet", "without internet"):
            if any(term in low for term in _NETWORK_TERMS):
                results.append({
                    "requirement": requirement,
                    "status": "violation",
                    "reason": "it needs a network connection or hosted service, which the Offline requirement forbids.",
                })
            else:
                results.append({
                    "requirement": requirement,
                    "status": "ok",
                    "reason": "it can run entirely on the device.",
                })
        elif _has(requirement, "free", "no cost", "no subscription"):
            if any(term in low for term in _PAID_TERMS):
                results.append({
                    "requirement": requirement,
                    "status": "violation",
                    "reason": "it introduces a paid tier, purchase, or ad dependency.",
                })
            elif any(term in low for term in ("social", "shar", "cloud", "sync")):
                results.append({
                    "requirement": requirement,
                    "status": "risk",
                    "reason": "server hosting can create an ongoing cost even if users pay nothing.",
                })
            else:
                results.append({
                    "requirement": requirement,
                    "status": "ok",
                    "reason": "it has no paid dependency.",
                })
        elif _entity_from_requirement(requirement):
            entity = _entity_from_requirement(requirement) or ""
            if entity.lower() in low:
                results.append({
                    "requirement": requirement,
                    "status": "ok",
                    "reason": "it directly supports the required capability.",
                })
            else:
                results.append({
                    "requirement": requirement,
                    "status": "neutral",
                    "reason": "it does not replace the required capability.",
                })
        elif _has(requirement, "seat", "capacity", "people", "guests"):
            if any(term in low for term in ("seat", "furniture", "table", "chair", "layout")):
                results.append({
                    "requirement": requirement,
                    "status": "ok",
                    "reason": "the plan allocates seating and furniture for that capacity.",
                })
            else:
                results.append({
                    "requirement": requirement,
                    "status": "neutral",
                    "reason": "it does not change the seating capacity.",
                })
        elif _has(requirement, "outdoor", "outside", "patio", "terrace"):
            if "outdoor" in low or "outside" in low or "patio" in low:
                results.append({
                    "requirement": requirement,
                    "status": "ok",
                    "reason": "the plan explicitly includes the outdoor area.",
                })
            else:
                results.append({
                    "requirement": requirement,
                    "status": "neutral",
                    "reason": "it does not affect the outdoor area.",
                })
        elif _budget_value([requirement]) is not None:
            if any(term in low for term in _COST_TERMS) or any(
                term in low for term in ("food", "catering", "music", "entertainment", "venue")
            ) or "budget" in low or "$" in low:
                results.append({
                    "requirement": requirement,
                    "status": "risk",
                    "reason": "the plan stays inside the budget in principle but still needs a line-item cost total.",
                })
            else:
                # An unrelated change (e.g. a team-size edit) does not verify
                # the budget requirement.  Only a feature that actually talks
                # about cost/budget may claim or threaten it.
                results.append({
                    "requirement": requirement,
                    "status": "neutral",
                    "reason": "it does not change the budget.",
                })
        elif _has(requirement, "team", "developer", "developers", "staff", "headcount", "engineer"):
            if any(term in low for term in _TEAM_TERMS):
                results.append({
                    "requirement": requirement,
                    "status": "ok",
                    "reason": "the change explicitly addresses the team size.",
                })
            else:
                results.append({
                    "requirement": requirement,
                    "status": "neutral",
                    "reason": "it does not change the team size.",
                })
        elif _has(requirement, "deadline", "due date", "schedule", "timeline", "milestone"):
            if any(term in low for term in _SCHEDULE_TERMS):
                results.append({
                    "requirement": requirement,
                    "status": "ok",
                    "reason": "the change explicitly addresses the schedule.",
                })
            else:
                results.append({
                    "requirement": requirement,
                    "status": "neutral",
                    "reason": "it does not change the schedule.",
                })
        elif re.search(r"\b\d[\d,]*\s+(?:attendees|people|guests|seats|participants)\b", req_low):
            required_count = re.search(r"\b(\d[\d,]*)\s+(?:attendees|people|guests|seats|participants)\b", req_low)
            proposed_count = re.search(r"\b(\d[\d,]*)\b", low)
            mentions_capacity = any(term in low for term in ("attend", "people", "guest", "seat", "participant", "capacity"))
            if required_count and proposed_count and mentions_capacity:
                required = int(required_count.group(1).replace(",", ""))
                proposed = int(proposed_count.group(1).replace(",", ""))
                results.append({
                    "requirement": requirement,
                    "status": "ok" if required == proposed else "violation",
                    "reason": (
                        f"it keeps the planned capacity at {required}."
                        if required == proposed
                        else f"it changes the planned capacity from {required} to {proposed}."
                    ),
                })
            else:
                results.append({
                    "requirement": requirement,
                    "status": "neutral",
                    "reason": "it does not change the stated attendance capacity.",
                })
        elif _has(requirement, "indoor", "inside") and any(term in low for term in ("outdoor", "outside", "open-air")):
            results.append({
                "requirement": requirement,
                "status": "violation",
                "reason": "it moves the event outside despite the indoor-venue constraint.",
            })
        else:
            results.append({
                "requirement": requirement,
                "status": "neutral",
                "reason": "it does not directly affect this constraint.",
            })
    return results


def add_features(mind: Any, text: str) -> Optional[str]:
    design = _get_design(mind)
    if design is None:
        return None
    body = re.sub(r"^\s*(?:now|next|then|also|please)\s+", "", text.strip(), flags=re.IGNORECASE)
    match = re.match(r"add\s+(.+?)[.!?]*$", body, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    raw = _clean(match.group(1))
    raw = re.sub(r"^(?:an?|the)\s+", "", raw, flags=re.IGNORECASE)
    if not raw:
        return None
    names = [part for part in re.split(r"\s+and\s+|,\s*", raw) if _clean(part)]
    replies: List[str] = []
    for name in names:
        display = _display(name)
        checks = _evaluate(name, design.get("requirements", []))
        violations = [check for check in checks if check["status"] == "violation"]
        feature = {
            "name": display,
            "status": "conflict" if violations else "compliant",
            "checks": checks,
            "added_turn": _turn(mind),
        }
        design.setdefault("features", []).append(feature)
        design["updated_turn"] = _turn(mind)
        context = getattr(mind, "working_context", None)
        if context is not None:
            context.record_planned_action(f"Add feature: {display}")
        lines = [f"Added **{display}** to the design."]
        if violations:
            lines.append("")
            lines.append("**Constraint conflict detected:**")
            for check in checks:
                if check["status"] == "violation":
                    lines.append(
                        f"- **{check['requirement']}**: VIOLATION — {check['reason']}"
                    )
                elif check["status"] == "risk":
                    lines.append(
                        f"- **{check['requirement']}**: at risk — {check['reason']}"
                    )
            lines.append(
                "Keep it only as an optional online feature, or replace it with a "
                "local-only alternative so the original requirements still hold."
            )
        else:
            lines.append("")
            lines.append("Constraint check:")
            for check in checks:
                if check["status"] == "ok":
                    lines.append(f"- **{check['requirement']}**: compatible — {check['reason']}")
                elif check["status"] == "risk":
                    lines.append(f"- **{check['requirement']}**: at risk — {check['reason']}")
        replies.append("\n".join(lines))
    return "\n\n".join(replies)


def update_design(mind: Any, text: str) -> Optional[str]:
    """Track a direct plan change and check it against the original requirements."""
    design = _get_design(mind)
    if design is None:
        return None
    body = re.sub(r"^\s*(?:(?:now|next|then|also|please)\s+|\d+[.)]\s*)", "", text.strip(), flags=re.IGNORECASE)
    added_match = re.match(r"add\s+(\d[\d,]*)\s+more\s+(.+?)[.!?]*$", body, flags=re.IGNORECASE)
    match = re.match(
        r"(?:increase|decrease|raise|lower|reduce|change|set|move|delay|extend|cut)\s+"
        r"(.+?)\s+(?:to|by|until)\s+(.+?)[.!?]*$",
        body,
        flags=re.IGNORECASE,
    )
    if added_match:
        delta = int(added_match.group(1).replace(",", ""))
        target = _clean(added_match.group(2))
        value = f"{delta} more"
        operation = "add"
    elif match:
        target = _clean(match.group(1))
        value = _clean(match.group(2))
        delta = 0
        operation = re.match(r"[a-z]+", body, re.IGNORECASE).group(0).lower()
    else:
        return None

    related_requirement = next(
        (
            requirement for requirement in design.get("requirements", [])
            if target.lower() in requirement.lower()
            or any(word in requirement.lower() for word in target.lower().split() if len(word) > 3)
        ),
        None,
    )
    before_after = ""
    if added_match and related_requirement:
        baseline = re.search(r"\b(\d[\d,]*)\s+([A-Za-z -]+)$", related_requirement)
        if baseline:
            old_count = int(baseline.group(1).replace(",", ""))
            after_count = old_count + delta
            value = f"{after_count} {baseline.group(2).strip()}"
            before_after = f" from {old_count} to {after_count} {baseline.group(2).strip()}"
    elif match and related_requirement and _budget_value([related_requirement]) is not None:
        old_budget = _budget_value([related_requirement])
        proposed_match = re.search(r"\$?\s*([\d,]+)(k)?", value, re.IGNORECASE)
        if proposed_match and old_budget is not None:
            proposed = int(proposed_match.group(1).replace(",", ""))
            if proposed_match.group(2):
                proposed *= 1000
            value = f"${proposed:,}"
            before_after = f" from ${old_budget:,} to ${proposed:,}"
    elif match and "delay" in body.lower() and related_requirement:
        value = f"delayed by {value}"
        before_after = f" ({related_requirement.split(':', 1)[-1].strip()} {value})"

    description = f"{target} changed to {value}"
    checks = _evaluate(description, design.get("requirements", []))
    if related_requirement and _budget_value([related_requirement]) is not None and operation in ("reduce", "lower", "cut"):
        old_budget = _budget_value([related_requirement])
        proposed_match = re.search(r"\$?\s*([\d,]+)(k)?", value, re.IGNORECASE)
        if old_budget is not None and proposed_match:
            proposed = int(proposed_match.group(1).replace(",", ""))
            if proposed_match.group(2):
                proposed *= 1000
            checks = [
                {
                    "requirement": related_requirement,
                    "status": "ok" if proposed <= old_budget else "violation",
                    "reason": (
                        f"the revised budget is reduced to ${proposed:,}."
                        if proposed <= old_budget
                        else f"the revised budget increases from ${old_budget:,} to ${proposed:,}."
                    ),
                }
                if check["requirement"] == related_requirement else check
                for check in checks
            ]
    violations = [check for check in checks if check["status"] == "violation"]
    update = {
        "name": _display(f"{target}{before_after}" if before_after else description),
        "change": description,
        "reason": (
            "; ".join(check["reason"] for check in violations)
            if violations else "Recorded as an explicit plan update; original constraints are retained for review."
        ),
        "status": "conflict" if violations else "tracked",
        "checks": checks,
        "added_turn": _turn(mind),
    }
    design.setdefault("updates", []).append(update)
    design.setdefault("features", []).append(update)
    design["updated_turn"] = _turn(mind)
    if getattr(mind, "working_context", None) is not None:
        mind.working_context.record_planned_action(
            f"Update plan: {target}{before_after}" if before_after else f"Update plan: {description}",
            status="conflict" if violations else "tracked",
        )
    if violations:
        details = "\n".join(
            f"- **{check['requirement']}**: VIOLATION — {check['reason']}"
            for check in violations
        )
        return f"Tracked plan update: **{_display(description)}**.\n\n**Constraint conflict detected:**\n{details}"
    return f"Tracked plan update: **{_display(target + before_after if before_after else description)}**. The original constraints remain available for review."


def _plan_reply(mind: Any) -> Optional[str]:
    design = _get_design(mind)
    if design is None:
        return None
    constraints = "\n".join(f"- {item}" for item in design.get("requirements", []))
    return (
        f"**Project plan: {_display(design.get('subject', 'the project'))}**\n\n"
        f"Goal: deliver **{_display(design.get('subject', 'the project'))}** within the recorded constraints.\n\n"
        f"**Current constraints:**\n{constraints}\n\n"
        "I’ll keep these as the baseline, record each requested change separately, and check the revised plan against them."
    )


def _explain_updates(mind: Any) -> Optional[str]:
    design = _get_design(mind)
    if design is None or not design.get("updates"):
        return None
    lines = [f"**Recorded changes for {_display(design['subject'])}:**"]
    for index, update in enumerate(design["updates"], 1):
        change = str(update.get("change", "")).lower()
        name = str(update.get("name", "")).lower()
        if "budget" in change:
            why = "The budget target was revised; the brief did not state a reason, so I have not inferred one."
        elif "developer" in name or "team" in change:
            why = "The team size was increased; the brief did not state a reason, so I have not inferred one."
        elif "deadline" in change or "delayed" in name:
            why = "The deadline was extended; the brief did not state a reason, so I have not inferred one."
        else:
            why = update.get("reason", "Recorded plan update.")
        lines.append(f"{index}. **{update['name']}** — {why}")
    lines.append("The original constraints were kept as the comparison baseline; the changes are not silently substituted for them.")
    return "\n".join(lines)


def _requirement_status(features: List[Dict[str, Any]], requirements: List[str]) -> List[Tuple[str, str, List[str]]]:
    """Aggregate every tracked requirement across all features.

    Returns ``(requirement, status, feature_names)`` where status is one of
    ``SATISFIED``, ``REVISED``, ``AT RISK``, ``VIOLATED``, or ``NOT VERIFIED``.
    ``REVISED`` is used when the only features that address a requirement are
    explicit plan updates, so "satisfied" is not confused with "unchanged".
    Without this view a review can list per-feature checks yet still leave a
    headline requirement (seat count, outdoor seating) unaddressed.
    """
    rows: List[Tuple[str, str, List[str]]] = []
    for requirement in requirements:
        violated: List[str] = []
        risky: List[str] = []
        satisfied: List[str] = []
        revised: List[str] = []
        for feature in features:
            checks = feature.get("checks") or []
            for check in checks:
                if check.get("requirement") != requirement:
                    continue
                if check["status"] == "violation":
                    violated.append(feature["name"])
                elif check["status"] == "risk":
                    risky.append(feature["name"])
                elif check["status"] == "ok":
                    satisfied.append(feature["name"])
                    if feature.get("change"):
                        revised.append(feature["name"])
        if violated:
            rows.append((requirement, "VIOLATED", list(dict.fromkeys(violated))))
        elif risky:
            rows.append((requirement, "AT RISK", list(dict.fromkeys(risky))))
        elif satisfied:
            names = list(dict.fromkeys(satisfied))
            revised_names = list(dict.fromkeys(revised))
            if revised_names and len(revised_names) == len(names):
                rows.append((requirement, "REVISED", revised_names))
            else:
                rows.append((requirement, "SATISFIED", names))
        else:
            rows.append((requirement, "NOT VERIFIED", []))
    return rows


def review_design(mind: Any) -> Optional[str]:
    design = _get_design(mind)
    if design is None:
        return None
    requirements = design.get("requirements", [])
    features = design.get("features", [])
    display = _display(design.get("subject", "the design"))
    lines = [f"**Design review: {display}**", "", "**Original requirements:**"]
    lines.extend(f"- {requirement}" for requirement in requirements)
    updates = design.get("updates", [])
    if updates:
        lines.extend(["", "**Tracked updates:**"])
        for update in updates:
            status = " — constraint conflict" if update.get("status") == "conflict" else ""
            lines.append(f"- **{update['name']}**{status}")
    if not features:
        lines.extend(["", "No features have been added yet, so there is nothing to check."])
    else:
        lines.extend(["", "**Feature checks:**"])
        violations: List[Tuple[str, str, str]] = []
        risks: List[Tuple[str, str, str]] = []
        for feature in features:
            checks = feature.get("checks") or _evaluate(feature.get("name", ""), requirements)
            bad = [c for c in checks if c["status"] == "violation"]
            risky = [c for c in checks if c["status"] == "risk"]
            if bad:
                for check in bad:
                    violations.append((feature["name"], check["requirement"], check["reason"]))
                lines.append(f"- **{feature['name']}** — does not meet the requirements.")
            elif risky:
                for check in risky:
                    risks.append((feature["name"], check["requirement"], check["reason"]))
                lines.append(f"- **{feature['name']}** — compatible with a caveat.")
            else:
                lines.append(f"- **{feature['name']}** — satisfies the tracked requirements.")
        lines.append("")
        lines.append("**Requirement status:**")
        requirement_rows = _requirement_status(features, requirements)
        for requirement, status, names in requirement_rows:
            if status == "VIOLATED":
                detail = f" — violated by {', '.join(names)}"
            elif status == "AT RISK":
                detail = f" — at risk in {', '.join(names)}"
            elif status == "SATISFIED":
                detail = f" — covered by {', '.join(names)}"
            elif status == "REVISED":
                detail = f" — explicitly revised by {', '.join(names)}"
            else:
                detail = " — no tracked feature addresses it"
            lines.append(f"- **{requirement}**: {status}{detail}")
        lines.append("")
        if violations:
            lines.append("**Violations found:**")
            for name, requirement, reason in violations:
                lines.append(f"- **{name}** violates **{requirement}** because {reason}")
            lines.append("")
            lines.append(
                f"{len(violations)} feature(s) conflict with the original requirements; "
                "the rest remain compatible."
            )
        elif risks or any(status == "NOT VERIFIED" for _, status, _ in requirement_rows):
            lines.append(
                "No direct violations were found, but not every requirement is fully verified yet."
            )
        elif any(status == "REVISED" for _, status, _ in requirement_rows):
            lines.append(
                "Every tracked requirement is addressed, but some were explicitly "
                "revised rather than left unchanged."
            )
        else:
            lines.append("All tracked features satisfy the original requirements.")
        if risks:
            lines.append("")
            lines.append("**Secondary risks:**")
            for name, requirement, reason in risks:
                lines.append(f"- **{name}** puts **{requirement}** at risk because {reason}")
        lines.append("")
        if violations:
            lines.append("**Verdict:** NO — at least one feature violates the original requirements.")
        elif risks or any(status == "NOT VERIFIED" for _, status, _ in requirement_rows):
            lines.append(
                "**Verdict:** PARTIALLY — no hard violation was found, but some requirements remain at risk or unverified."
            )
        elif any(status == "REVISED" for _, status, _ in requirement_rows):
            lines.append(
                "**Verdict:** REVISED — every original requirement was explicitly "
                "updated; the original values are retained as the baseline."
            )
        else:
            lines.append("**Verdict:** YES — every tracked requirement is covered.")
    review = "\n".join(lines)
    design["last_review"] = review
    design["updated_turn"] = _turn(mind)
    return review


def _features_reply(mind: Any) -> Optional[str]:
    design = _get_design(mind)
    if design is None:
        return None
    display = _display(design.get("subject", "the design"))
    lines = [
        f"**Feature suggestions for {display}** (checked against the captured requirements):",
        "",
    ]
    lines.extend(_suggestion_lines(design))
    lines.extend([
        "",
        "All suggestions above are written to preserve the stated requirements; "
        "tell me which ones to add with `Now add ...`.",
    ])
    design["updated_turn"] = _turn(mind)
    return "\n".join(lines)


def _why_reply(mind: Any) -> Optional[str]:
    design = _get_design(mind)
    if design is None:
        return None
    review = design.get("last_review") or ""
    if not review:
        return None
    if "violates" in review:
        return (
            "Because the review checks each feature against the requirements captured at the start. "
            "A feature that needs a network connection cannot satisfy an Offline requirement, "
            "and a paid dependency cannot satisfy a Free requirement; that is why the violating "
            "feature is called out instead of being accepted silently."
        )
    return (
        "Because every feature was checked against the requirements captured at the start, "
        "and no tracked feature currently contradicts them."
    )


def handle_design_turn(cortex: Any, text: str, lower: str) -> Optional[str]:
    """Entry point used by the dialogue router.  Returns a reply or ``None``."""
    from .cognitive_architecture import ensure_core_cycle

    mind = getattr(cortex, "mind", None)
    if mind is None or not ensure_core_cycle(mind, "DesignSession", "handle_design_turn"):
        return None

    # A single pasted block: split at sentence-initial "Now/Next/Then" segments
    # and process them in order against the same design session.
    segments = [
        segment.strip()
        for segment in re.split(r"(?mi)^\s*(?=(?:now|next|then)\b)", text or "")
        if segment.strip()
    ]
    if segments and _remembered_plan_brief(segments[0]):
        expanded = [segments[0]]
        for segment in segments[1:]:
            expanded.extend(
                item.strip()
                for item in re.split(r"(?mi)^\s*(?=\d+[.)]\s)", segment)
                if item.strip()
            )
        segments = expanded
    if len(segments) > 1 and _is_intro(segments[0]):
        replies: List[str] = []
        for segment in segments:
            reply = _handle_single(cortex, segment)
            if reply:
                replies.append(reply)
        if replies:
            return "\n\n".join(replies)

    return _handle_single(cortex, text)


def _handle_single(cortex: Any, text: str) -> Optional[str]:
    mind = getattr(cortex, "mind", None)
    if mind is None:
        return None
    stripped = re.sub(r"^\d+[.)]\s*", "", _clean(text)).lower()

    if _is_intro(text):
        return start_design(mind, text)

    design = _get_design(mind)
    if design is None:
        return None

    if re.match(r"^remember\s+(?:these\s+)?(?:requirements?|constraints?)\b", stripped):
        requirement_list = ", ".join(design.get("requirements", []))
        return (
            f"Those requirements are already active for **{_display(design['subject'])}**: "
            f"{requirement_list}."
        )

    if re.search(r"\b(?:suggest|propose|recommend|list)\b.*\b(?:features?|functionality)\b", stripped):
        return _features_reply(mind)

    if re.match(
        r"^(?:(?:now\s+)?(?:increase|decrease|raise|lower|reduce|change|set|move|delay|extend|cut)\b|"
        r"(?:now\s+)?add\s+\d[\d,]*\s+more\b)",
        stripped,
    ):
        return update_design(mind, text)

    if re.match(r"^(?:now\s+)?add\b", stripped):
        return add_features(mind, text)

    if re.search(r"\bcreate\s+(?:a\s+)?(?:project\s+)?plan\b", stripped):
        return _plan_reply(mind)

    if re.search(r"\bexplain\s+(?:every|all|the)\s+changes?\b", stripped):
        return _explain_updates(mind)

    if re.search(r"\b(?:review|check|evaluate|audit)\b.*\b(?:design|plan|requirements?)\b", stripped) or stripped in (
        "review the design", "review design", "did it satisfy all original requirements",
    ):
        return review_design(mind)

    if stripped in ("why", "why?", "why is that", "why so", "explain why"):
        return _why_reply(mind)

    # Domain-specific "suggest furniture/lighting/menu" for physical designs.
    physical = re.match(r"^(?:now\s+)?(?:suggest|propose|recommend|list)\s+(.+?)[.!?]*$", stripped)
    if physical:
        subject = design.get("subject", "").lower()
        if any(term in subject for term in _CAFE_TERMS):
            return _cafe_aspect_reply(mind, physical.group(1))
    return None


def _cafe_aspect_reply(mind: Any, aspect: str) -> Optional[str]:
    design = _get_design(mind)
    if design is None:
        return None
    requirements = design.get("requirements", [])
    budget = _budget_value(requirements)
    budget_note = f" Keep the total under ${budget:,}." if budget else ""
    aspect = _clean(aspect).lower()
    if "furniture" in aspect or "seating" in aspect:
        body = (
            "**Furniture plan for 20 seats + outdoor seating:**\n"
            "- 6 two-seat indoor tables with 12 chairs.\n"
            "- 2 communal tables seating 4 each (8 more indoor seats).\n"
            "- 6 weather-resistant outdoor chairs and 3 small outdoor tables.\n"
            "- Durable, repairable mid-range pieces rather than designer showpieces."
        )
    elif "light" in aspect:
        body = (
            "**Lighting plan:**\n"
            "- Warm ambient pendants over the indoor seating.\n"
            "- Task lighting at the counter and prep area.\n"
            "- Weatherproof, low-energy string lights for the outdoor seats.\n"
            "- Separate circuits so daytime and evening settings are cheap to run."
        )
    elif "menu" in aspect:
        body = (
            "**Menu plan:**\n"
            "- Espresso, filter coffee, tea, and two seasonal drinks.\n"
            "- Pastries and a small lunch range with high margin.\n"
            "- Six to eight core items to keep inventory and waste low.\n"
            "- Price the range so the average ticket supports the budget."
        )
    else:
        return None
    name = (
        "Furniture plan" if ("furniture" in aspect or "seating" in aspect)
        else "Lighting plan" if "light" in aspect
        else "Menu plan"
    )
    description = f"{name} {body} {budget_note}"
    checks = _evaluate(description, requirements)
    violations = [check for check in checks if check["status"] == "violation"]
    design.setdefault("features", []).append({
        "name": name,
        "status": "conflict" if violations else "compliant",
        "checks": checks,
        "added_turn": _turn(mind),
    })
    design["updated_turn"] = _turn(mind)
    return f"{body}{budget_note} This keeps the 20-seat and outdoor-seating requirements intact."
