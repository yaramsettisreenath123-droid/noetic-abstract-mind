"""Bounded personal travel planning.

A travel question is a constraint problem about *the traveller*, not a product
design brief.  This module keeps that distinction explicit: it extracts the
passport, budget, and arrival constraints, then returns the next action and the
tradeoff instead of a generic business plan.
"""

from __future__ import annotations

import re
from typing import Optional

_TRAVEL_RE = re.compile(r"\b(?:travel|trip|flight|fly|visa|passport|itinerary|abroad)\b", re.IGNORECASE)


def is_travel_question(text: str) -> bool:
    raw = (text or "").strip()
    if not raw or not _TRAVEL_RE.search(raw):
        return False
    low = raw.lower()
    if "plan a budget app" in low:
        return False
    has_intl_or_flight = bool(
        re.search(r"\b(?:passport|visa|flight|fly|abroad|airport|airline|hotel)\b", low)
        or re.search(r"\bfrom\s+[a-z][a-z\s-]{1,30}\s+to\s+[a-z][a-z\s-]{1,30}\b", low)
    )
    if not has_intl_or_flight and re.search(
        r"\b(?:kilometers?|km|miles?|bicycle|bike|no\s+fuel|out\s+of\s+gas|walking)\b", low
    ):
        return False
    # A bare passport mention is usually object location ("my passport is in the
    # blue bag"), not travel planning.  Require a route, a visa/validity issue,
    # an explicit trip ask, or a passport action such as renewal/expiry.
    return bool(
        re.search(r"\bfrom\s+[a-z][a-z\s-]{1,30}\s+to\s+[a-z][a-z\s-]{1,30}\b", low)
        or re.search(r"\bvisa\b|\bitinerary\b|\babroad\b", low)
        or re.search(r"\b(?:i|we)\s+(?:need|want|have)\s+to\s+(?:travel|go|fly)\b", low)
        or re.search(
            r"\bpassport\b[^.\n]{0,40}\b(?:expires?|expiring|validity|renew|renewal|apply|application)\b",
            low,
        )
    )


def _money(low: str) -> Optional[int]:
    match = re.search(r"\$\s*([\d,]+)", low)
    if not match:
        match = re.search(r"\b([\d,]{3,})\s*(?:usd|dollars)\b", low)
    if not match:
        return None
    try:
        return int(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _passport_months(low: str) -> Optional[int]:
    match = re.search(r"passport[^.\n]{0,40}?(?:expires?|expiring|valid)[^.\n]{0,20}?(?:in\s+)?(\d+)\s*months?", low)
    if not match:
        match = re.search(r"passport[^.\n]{0,30}?(\d+)\s*months?", low)
    return int(match.group(1)) if match else None


def _arrival_weeks(low: str) -> Optional[int]:
    match = re.search(r"(?:arrive|arrival|there|travel)[^.\n]{0,30}?within\s+(\d+)\s*weeks?", low)
    if not match:
        match = re.search(r"within\s+(\d+)\s*weeks?", low)
    return int(match.group(1)) if match else None


def plan_travel(text: str, mind: Any = None) -> Optional[str]:
    from ..cognitive_architecture import ensure_core_cycle

    if mind is None or not ensure_core_cycle(mind, "TravelPlanner", "plan_travel"):
        return None
    if not is_travel_question(text):
        return None
    low = (text or "").lower()
    route = re.search(r"\bfrom\s+([a-z][a-z\s-]{1,30}?)\s+to\s+([a-z][a-z\s-]{1,30}?)(?:[.?!\n]|$)", low)
    origin = route.group(1).strip().title() if route else None
    destination = route.group(2).strip().title() if route else None
    budget = _money(low)
    months = _passport_months(low)
    weeks = _arrival_weeks(low)

    lines = ["**First step: do not book the flight yet.**"]
    if months is not None and months <= 3:
        lines.append(
            f"Your passport expires in **{months} month{'s' if months != 1 else ''}**. "
            "Many countries require 3–6 months of validity beyond your planned arrival, "
            "so this is a likely entry blocker. Start a passport renewal or emergency "
            "appointment today and confirm the destination's exact validity rule before "
            "paying for anything non-refundable."
        )
    elif re.search(r"\bpassport\b|\bvisa\b", low):
        lines.append(
            "Check the destination's passport-validity and visa rules before booking. "
            "Entry rules, not airfare, are the usual reason a trip fails at the last minute."
        )
    else:
        lines.append(
            "Confirm entry requirements (passport validity and visa) before booking anything non-refundable."
        )

    if origin and destination:
        lines.append(f"**Route:** {origin} → {destination}.")

    if budget is not None:
        lines.append(
            f"**Budget:** about **${budget:,}**. Reserve passport/visa fees and a refundable "
            "flight first; keep a contingency for a date change or an overnight stay."
        )

    if weeks is not None:
        lines.append(
            f"**Timeline:** you want to arrive within **{weeks} weeks**. That is tight for a "
            "passport renewal. If the renewal cannot be completed in time, the realistic choice "
            "is to move the arrival date rather than buy a ticket you cannot use."
        )

    lines.append(
        "**Order of operations:** (1) passport/visa check and renewal, (2) refundable flight "
        "hold or award search, (3) accommodation, (4) ground transport and insurance."
    )
    return "\n\n".join(lines)
