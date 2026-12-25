"""Transparent Fermi-style estimation for "how many X are in Y?" questions.

The goal is not a memorized answer.  The answer is a chain of explicit
assumptions, a numeric range, and a self-critique of the weakest assumptions.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

_POPULATION = {
    "london": 9_000_000,
    "new york": 8_300_000,
    "new york city": 8_300_000,
    "paris": 2_100_000,
    "tokyo": 14_000_000,
    "delhi": 32_000_000,
    "mumbai": 21_000_000,
    "hyderabad": 10_000_000,
    "los angeles": 3_900_000,
    "chicago": 2_700_000,
}

_ESTIMATE_RE = re.compile(
    r"\bestimate\s+(?:how\s+many|the\s+number\s+of)\s+(?P<target>.+?)\s+"
    r"(?:are\s+)?(?:in|within|across)\s+(?P<place>[a-z][a-z\s-]{1,40}?)[?.!]",
    flags=re.IGNORECASE,
)


def parse_estimate_query(text: str) -> Optional[Tuple[str, str]]:
    match = _ESTIMATE_RE.search((text or "").strip())
    if not match:
        return None
    target = re.sub(r"^(?:the\s+)?(?:number\s+of\s+)?", "", match.group("target").strip(), flags=re.IGNORECASE)
    place = match.group("place").strip()
    return target, place


def _population(place: str) -> Tuple[int, str]:
    key = place.lower().strip()
    if key in _POPULATION:
        return _POPULATION[key], f"assume about {_POPULATION[key]:,} people in {place.title()}"
    return 5_000_000, f"assume about 5,000,000 people in {place.title()} (no local population figure is stored)"


def estimate(text: str, mind: Any = None) -> Optional[str]:
    from ..cognitive_architecture import ensure_core_cycle

    if mind is None or not ensure_core_cycle(mind, "EstimationEngine", "estimate"):
        return None
    parsed = parse_estimate_query(text)
    if not parsed:
        return None
    target, place = parsed
    low_target = target.lower()
    population, population_note = _population(place)

    if "piano" in low_target and "tuner" in low_target:
        households = population / 2.5
        pianos = households / 20
        tunings_per_year = 1.0
        jobs_per_tuner_year = 4 * 250
        central = pianos * tunings_per_year / jobs_per_tuner_year
        low = central * 0.67
        high = central * 1.33
        lines: List[str] = [
            f"**Estimate: piano tuners in {place.title()}**",
            "",
            f"1. **Population:** {population_note}.",
            f"2. **Households:** {population:,} ÷ 2.5 people per household ≈ {households:,.0f}.",
            f"3. **Pianos:** assume 1 in 20 households owns a piano ≈ {pianos:,.0f} pianos.",
            f"4. **Demand:** assume each piano is tuned about once a year ≈ {pianos:,.0f} tunings/year.",
            f"5. **Capacity:** assume a tuner does 4 jobs/day × 250 working days ≈ {jobs_per_tuner_year:,} tunings/year.",
            f"6. **Result:** {pianos:,.0f} ÷ {jobs_per_tuner_year:,} ≈ **{central:,.0f} piano tuners**.",
            "",
            f"**Range:** roughly **{low:,.0f}–{high:,.0f}** depending on piano ownership and how full tuners' schedules are.",
            "",
            "**Weakest assumptions:** the 1-in-20 piano-ownership rate and the 1,000 tunings/year capacity. "
            "A city with many schools, concert halls, or older apartments could support more; a city with fewer "
            "acoustic pianos or more part-time tuners could support fewer. The estimate should be treated as an "
            "order-of-magnitude anchor, not a census count.",
        ]
        return "\n".join(lines)

    # Generic service-demand estimate.  The rates are stated assumptions rather
    # than hidden constants, so the answer remains auditable.
    service_population = 250
    annual_jobs_per_provider = 750
    providers = population / service_population
    low = providers * 0.6
    high = providers * 1.5
    return (
        f"**Estimate: {target} in {place.title()}**\n\n"
        f"1. **Population:** {population_note}.\n"
        f"2. **One provider per ~{service_population} people:** {population:,} ÷ {service_population} ≈ {providers:,.0f} providers.\n"
        f"3. **Sanity check:** at ~{annual_jobs_per_provider} jobs/provider/year, that implies about "
        f"{providers * annual_jobs_per_provider:,.0f} jobs/year for the whole city.\n\n"
        f"**Range:** roughly **{low:,.0f}–{high:,.0f}**.\n\n"
        "**Weakest assumptions:** the provider-to-population ratio and annual workload are generic defaults, "
        "not measured local data. Replace them with local employment or demand figures before treating the "
        "number as more than an order-of-magnitude estimate."
    )
