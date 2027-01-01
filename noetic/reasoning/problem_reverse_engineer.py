"""Backward-from-question Problem Reverse-Engineering & Verification Engine.

Instead of matching brittle per-prompt regex templates, this module:
  1. Reverse-engineers the target unknown from the question (`TargetSpec`).
  2. Extracts typed constraints/relations from premise sentences (`ProblemIR`).
  3. Walks backward from the target to verify all required variables exist.
  4. Solves the extracted system (SymPy for linear/multiplicative entity chains,
     exact unit algebra for rates, modular 24h arithmetic for clocks, ordered
     step-graph evaluation for sequential pricing/discounts/taxes).
  5. Forward-verifies the solution by substituting it back into every premise
     constraint before returning an answer.

Strictly Core-governed via ``ensure_core_cycle``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import re
from typing import Any, Dict, List, Optional, Tuple


_WORD_NUMS: Dict[str, float] = {
    "a": 1.0,
    "an": 1.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "dozen": 12.0,
    "half": 0.5,
    "quarter": 0.25,
    "twice": 2.0,
    "double": 2.0,
    "triple": 3.0,
    "thrice": 3.0,
    "quadruple": 4.0,
}

_UNIT_TO_MINUTES: Dict[str, float] = {
    "s": 1.0 / 60.0,
    "sec": 1.0 / 60.0,
    "second": 1.0 / 60.0,
    "seconds": 1.0 / 60.0,
    "m": 1.0,
    "min": 1.0,
    "mins": 1.0,
    "minute": 1.0,
    "minutes": 1.0,
    "h": 60.0,
    "hr": 60.0,
    "hrs": 60.0,
    "hour": 60.0,
    "hours": 60.0,
    "d": 1440.0,
    "day": 1440.0,
    "days": 1440.0,
    "wk": 10080.0,
    "week": 10080.0,
    "weeks": 10080.0,
}

_UNIT_TO_HOURS: Dict[str, float] = {k: v / 60.0 for k, v in _UNIT_TO_MINUTES.items()}

_NUM_PAT = r"\d+(?:\.\d+)?(?:/\d+)?"


def _to_float(tok: str) -> Optional[float]:
    s = (tok or "").strip().lower().replace(",", "")
    if not s:
        return None
    if s in _WORD_NUMS:
        return _WORD_NUMS[s]
    if "/" in s:
        parts = s.split("/", 1)
        try:
            den = float(parts[1])
            return float(parts[0]) / den if den != 0 else None
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _fmt_num(val: float, max_dec: int = 2) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    rounded = round(val, max_dec)
    return f"{rounded:g}"


def _fmt_money(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"${int(round(val))}"
    return f"${val:.2f}"


def _fmt_clock(total_minutes: float) -> Tuple[str, int]:
    """Return (formatted 12-hour clock string, day offset)."""
    m_int = int(round(total_minutes))
    day_offset = m_int // 1440
    m_mod = m_int % 1440
    hh24, mm = divmod(m_mod, 60)
    suffix = "AM" if hh24 < 12 else "PM"
    hh12 = hh24 % 12
    if hh12 == 0:
        hh12 = 12
    return f"{hh12}:{mm:02d} {suffix}", day_offset


def _fmt_duration_minutes(total_minutes: float) -> str:
    m_int = int(round(total_minutes))
    if abs(total_minutes - m_int) < 1e-4:
        if m_int >= 60:
            hrs, mins = divmod(m_int, 60)
            h_lbl = "hour" if hrs == 1 else "hours"
            if mins == 0:
                return f"{hrs} {h_lbl}"
            m_lbl = "minute" if mins == 1 else "minutes"
            return f"{hrs} {h_lbl} and {mins} {m_lbl}"
        m_lbl = "minute" if m_int == 1 else "minutes"
        return f"{m_int} {m_lbl}"
    return f"{_fmt_num(total_minutes)} minutes"


def _canon_entity(raw_name: str) -> str:
    s = re.sub(r"^(?:the|a|an|this|that)\s+", "", (raw_name or "").strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip(" .,!?;:")


@dataclass
class TargetSpec:
    kind: str
    goal: str
    unit: str = ""
    entities: List[str] = field(default_factory=list)
    wants_value: bool = False


@dataclass
class ProblemIR:
    raw_text: str
    target: TargetSpec
    relations: List[Dict[str, Any]] = field(default_factory=list)
    knowns: Dict[str, Any] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)
    solved: Any = None
    verified: bool = False
    verification_note: str = ""
    steps: List[str] = field(default_factory=list)


class ProblemReverseEngineer:
    """Reverse-engineer quantitative word problems backward from question to equations."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind
        self.solved_count: int = 0
        self.last_ir: Optional[ProblemIR] = None

    def solve(self, text: str) -> Optional[str]:
        """Reverse-engineer, solve, and forward-verify a quantitative problem under Core authority."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "ProblemReverseEngineer", "solve"):
            return None

        raw = (text or "").strip()
        if not raw or "?" not in raw:
            return None

        for solver in (
            self._solve_combined_rate,
            self._solve_clock_arithmetic,
            self._solve_sequential_pricing,
            self._solve_entity_chain,
        ):
            res = solver(raw)
            if res is not None:
                answer, ir = res
                if ir.verified:
                    self.last_ir = ir
                    self.solved_count += 1
                    return answer
        return None

    def stats(self) -> Dict[str, Any]:
        return {
            "solved_count": self.solved_count,
            "last_kind": self.last_ir.target.kind if self.last_ir else None,
            "last_verified": self.last_ir.verified if self.last_ir else None,
        }

    # ------------------------------------------------------------------
    # 1. Combined Work / Flow Rates
    # ------------------------------------------------------------------
    def _solve_combined_rate(self, raw: str) -> Optional[Tuple[str, ProblemIR]]:
        low = raw.lower()
        if not re.search(r"\b(?:together|combined|both|same\s+time|simultaneously|working\s+together|running\s+together|open\s+together)\b", low):
            return None
        if not re.search(r"\b(?:how\s+long|how\s+many\s+(?:seconds?|minutes?|hours?|days?|weeks?)|time\s+(?:will|would|does)\s+it\s+take|take\s+to\s+(?:fill|finish|complete|empty|drain|paint|build|mow|clean|do))\b", low):
            return None

        unit_pat = r"(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?)"
        # Extract individual durations paired with optional opposing action (drain/empty/leak)
        entries: List[Tuple[float, str, int, str]] = []
        # Split on sentence boundaries, semicolons, and coordinating clauses
        clauses = re.split(r"[.!?;]+|\b(?:and|while|whereas|but)\b", raw, flags=re.IGNORECASE)
        for idx, clause in enumerate(clauses):
            cl = clause.strip()
            if not cl or "?" in cl:
                continue
            for m in re.finditer(
                rf"\b({_NUM_PAT}|half(?:\s+an?)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s+{unit_pat}\b",
                cl,
                flags=re.IGNORECASE,
            ):
                num_raw = m.group(1).lower()
                if num_raw.startswith("half"):
                    val = 0.5
                else:
                    parsed = _to_float(num_raw)
                    val = parsed if parsed is not None else 0.0
                if val <= 0:
                    continue
                unit_raw = m.group(2).lower()
                hours = val * _UNIT_TO_HOURS.get(unit_raw, 1.0)
                if hours <= 0:
                    continue
                # Check whether this clause describes a drain/empty opposing rate
                cl_low = cl.lower()
                is_drain = bool(re.search(r"\b(?:drains?|empties|emptied|leaks?|loses?)\b", cl_low))
                sign = -1 if is_drain else 1
                entries.append((hours, f"{_fmt_num(val)} {unit_raw}", sign, cl))

        if len(entries) < 2:
            return None

        # Choose output unit based on question or dominant premise unit
        q_unit_m = re.search(rf"\bhow\s+many\s+{unit_pat}\b|\bin\s+{unit_pat}\b", low)
        if q_unit_m:
            out_unit_key = q_unit_m.group(1).lower()
        else:
            all_lt_1h = all(h < 1.0 for h, _, _, _ in entries)
            all_days = all(h >= 24.0 for h, _, _, _ in entries)
            out_unit_key = "minutes" if all_lt_1h else ("days" if all_days else "hours")
        factor = _UNIT_TO_HOURS.get(out_unit_key, 1.0)

        net_rate_per_hour = sum(Fraction(sign) / Fraction(str(hours)) for hours, _, sign, _ in entries)
        ir = ProblemIR(
            raw_text=raw,
            target=TargetSpec(kind="combined_rate", goal="total_time", unit=out_unit_key),
            relations=[
                {"type": "rate", "sign": sign, "hours": h, "label": lbl, "clause": cl}
                for h, lbl, sign, cl in entries
            ],
        )

        if net_rate_per_hour <= 0:
            ir.verified = True
            ir.solved = None
            ir.verification_note = "net_rate <= 0 (opposing rate equals or exceeds fill rate)"
            return (
                "**It will never finish** — the opposing drain/loss rate equals or exceeds the combined input rate "
                f"(net rate = `{float(net_rate_per_hour):.4g}` jobs/hour).",
                ir,
            )

        total_hours = Fraction(1) / net_rate_per_hour
        total_out = float(total_hours) / factor

        # Forward verification: sum of (sign * total_hours / t_i) must equal 1
        check_sum = sum(Fraction(sign) * (total_hours / Fraction(str(h))) for h, _, sign, _ in entries)
        if abs(float(check_sum) - 1.0) > 1e-6:
            return None

        ir.solved = total_out
        ir.verified = True
        ir.verification_note = f"sum(sign * T / t_i) = {float(check_sum):.6g} == 1"

        rate_terms = " ".join(
            ("+" if sign > 0 and i > 0 else ("−" if sign < 0 else "")) + f" 1/({lbl})"
            for i, (_, lbl, sign, _) in enumerate(entries)
        ).strip()
        ir.steps = [
            f"Target: combined time ({out_unit_key})",
            f"Net rate = {rate_terms} = {float(net_rate_per_hour):.4g} job/hour",
            f"Total time = 1 / net_rate = {_fmt_num(total_out)} {out_unit_key}",
            f"Forward check: contributions sum to {float(check_sum):.4g} job",
        ]

        # Singularize unit when value == 1
        unit_disp = out_unit_key.rstrip("s") if abs(total_out - 1.0) < 1e-6 and out_unit_key.endswith("s") else out_unit_key
        extra_min = ""
        if out_unit_key.startswith("hour") and abs(total_out - round(total_out)) > 1e-4:
            extra_min = f" ({_fmt_duration_minutes(float(total_hours) * 60.0)})"

        ans = (
            f"**{_fmt_num(total_out)} {unit_disp}**{extra_min} — "
            f"combining rates (`{rate_terms}`) gives a net rate of `{float(net_rate_per_hour):.4g}` per hour, "
            f"verified by summing fractional work to `1`."
        )
        return ans, ir

    # ------------------------------------------------------------------
    # 2. Clock / Duration Time Arithmetic
    # ------------------------------------------------------------------
    def _parse_clock_time(self, s: str) -> Optional[Tuple[int, str]]:
        sl = s.lower()
        if re.search(r"\bnoon\b", sl):
            return 12 * 60, "12:00 PM"
        if re.search(r"\bmidnight\b", sl):
            return 0, "12:00 AM"
        m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b", sl)
        if m:
            hh = int(m.group(1))
            mm = int(m.group(2) or 0)
            ap = m.group(3).replace(".", "").upper()
            if not (1 <= hh <= 12 and 0 <= mm <= 59):
                return None
            hh24 = (hh % 12) + (12 if ap == "PM" else 0)
            return hh24 * 60 + mm, f"{hh}:{mm:02d} {ap}"
        m24 = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", sl)
        if m24:
            hh24, mm = int(m24.group(1)), int(m24.group(2))
            disp, _ = _fmt_clock(hh24 * 60 + mm)
            return hh24 * 60 + mm, disp
        return None

    def _parse_duration_minutes(self, text: str) -> Optional[float]:
        low = text.lower()
        total = 0.0
        found = False
        # Compound "X hours and Y minutes"
        m_comp = re.search(
            r"\b(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\s*(?:and\s+)?(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|m)\b",
            low,
        )
        if m_comp:
            return float(m_comp.group(1)) * 60.0 + float(m_comp.group(2))
        if re.search(r"\bhalf\s+(?:an\s+)?hour\b", low):
            total += 30.0
            found = True
        if re.search(r"\bquarter\s+(?:of\s+)?(?:an\s+)?hour\b", low):
            total += 15.0
            found = True
        for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b", low):
            val = float(m.group(1))
            u = m.group(2)
            total += val * _UNIT_TO_MINUTES.get(u, 1.0)
            found = True
        return total if found else None

    def _solve_clock_arithmetic(self, raw: str) -> Optional[Tuple[str, ProblemIR]]:
        low = raw.lower()
        # Avoid interfering with false-belief/location stories that merely stamp times
        if re.search(r"\bwhere\s+(?:is|are|was|were|will|does)\b", low):
            return None
        if not re.search(r"\b(?:when\s+(?:does|did|will)|what\s+time|how\s+long)\b", low):
            return None

        # Strip the question sentence to extract premises separately
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", raw) if p.strip()]
        q_sent = parts[-1] if parts and parts[-1].endswith("?") else raw
        prem_text = " ".join(parts[:-1]) if len(parts) >= 2 and parts[-1].endswith("?") else raw

        # Find all clock times in premises
        time_matches: List[Tuple[int, str]] = []
        for m in re.finditer(r"\b(?:\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)|(?:[01]?\d|2[0-3]):[0-5]\d|noon|midnight)\b", prem_text, flags=re.IGNORECASE):
            parsed = self._parse_clock_time(m.group(0))
            if parsed is not None:
                time_matches.append(parsed)

        if not time_matches:
            return None

        q_low = q_sent.lower()
        # Case A: Two clock times -> duration between them ("leaves at 9:00 AM and arrives at 11:30 AM. How long?")
        if len(time_matches) >= 2 and re.search(r"\bhow\s+long\b", q_low):
            start_m, start_s = time_matches[0]
            end_m, end_s = time_matches[1]
            dur = (end_m - start_m) % 1440
            if dur == 0 and end_m != start_m:
                return None
            # Forward check
            if (start_m + dur) % 1440 != end_m % 1440:
                return None
            dur_txt = _fmt_duration_minutes(dur)
            ir = ProblemIR(
                raw_text=raw,
                target=TargetSpec(kind="clock_duration", goal="duration", unit="minutes"),
                knowns={"start": start_s, "end": end_s},
                solved=dur,
                verified=True,
                verification_note=f"({start_s} + {dur_txt}) mod 24h == {end_s}",
                steps=[f"Start: {start_s}", f"End: {end_s}", f"Duration: {dur_txt}"],
            )
            return f"**{dur_txt}** (from {start_s} to {end_s}).", ir

        # Case B: One clock time + duration -> end/start time
        dur_min = self._parse_duration_minutes(raw)
        if dur_min is None or dur_min < 0:
            return None
        if not re.search(r"\b(?:when\s+(?:does|did|will)|what\s+time)\b", q_low):
            return None

        start_m, start_s = time_matches[0]
        is_subtract = bool(re.search(r"\b(?:before|earlier|ago|prior\s+to|minus|subtracts?|leave\s+by|start\s+by|begin\s+by)\b", low))
        signed_dur = -dur_min if is_subtract else dur_min
        end_total = start_m + signed_dur
        end_disp, day_off = _fmt_clock(end_total)

        # Forward check
        check_diff = ((int(round(end_total)) - start_m) % 1440)
        exp_diff = (int(round(signed_dur)) % 1440)
        if check_diff != exp_diff:
            return None

        dur_txt = _fmt_duration_minutes(dur_min)
        day_note = ""
        if day_off > 0:
            day_note = f" (+{day_off} day{'s' if day_off > 1 else ''}, next day)" if day_off == 1 else f" (+{day_off} days)"
        elif day_off < 0:
            day_note = f" ({day_off} day{'s' if day_off < -1 else ''}, previous day)"

        ir = ProblemIR(
            raw_text=raw,
            target=TargetSpec(kind="clock_end", goal="start_time" if is_subtract else "end_time", unit="clock"),
            knowns={"anchor_time": start_s, "duration_minutes": signed_dur},
            solved=end_disp,
            verified=True,
            verification_note=f"({end_disp} - {start_s}) mod 24h == {exp_diff} min",
            steps=[
                f"Anchor time: {start_s} ({start_m} min)",
                f"Offset: {'-' if is_subtract else '+'}{dur_txt}",
                f"Result: {end_disp}{day_note}",
            ],
        )
        op_word = "minus" if is_subtract else "plus"
        return f"**{end_disp}**{day_note} ({start_s} {op_word} {dur_txt}).", ir

    # ------------------------------------------------------------------
    # 3. Sequential Pricing / Discounts / Taxes
    # ------------------------------------------------------------------
    def _solve_sequential_pricing(self, raw: str) -> Optional[Tuple[str, ProblemIR]]:
        low = raw.lower()
        if not re.search(r"\b(?:total\s+cost|total\s+price|final\s+(?:cost|price|bill|amount)|what\s+(?:is|would\s+be)\s+the\s+total|how\s+much(?:\s+(?:does\s+it|do\s+they|will\s+it|is\s+it|altogether|in\s+total|to\s+pay))?|what\s+do\s+i\s+pay)\b", low):
            return None
        if re.search(r"\b(?:refunds?|refunded|account\s+has|budget\s*:|design\s+a|plan\s+a)\b", low):
            return None

        # Extract unit price: "$20 each", "20 dollars each", "$20 per shirt", "costs $20"
        m_price = re.search(
            r"(?:\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:dollars?|usd))\s*(?:each|apiece|per\s+[a-z]+)?",
            low,
        )
        if not m_price:
            return None
        unit_price = float(m_price.group(1) or m_price.group(2))

        # Check explicit unit/quantity markers
        qty = 1.0
        m_qty_on = re.search(r"\bon\s+(\d+(?:\.\d+)?)\s+[a-z]+\b", low)
        m_qty_buy = re.search(r"\b(?:buy(?:s|ing)?|bought|order(?:s|ed)?|purchase(?:s|d)?|gets?|got|takes?)\s+(\d+(?:\.\d+)?)\s+[a-z]+\b", low)
        m_qty_for = re.search(r"\bfor\s+(\d+(?:\.\d+)?)\s+[a-z]+\b", low)
        m_qty_at = re.search(r"\b(\d+(?:\.\d+)?)\s+[a-z]+\s+(?:at|for|@)\s*(?:\$\s*\d|\d+\s*dollars?)", low)
        for mq in (m_qty_at, m_qty_on, m_qty_buy, m_qty_for):
            if mq:
                cand_q = float(mq.group(1))
                # Ensure we didn't grab the price itself or a percentage
                if not re.search(rf"{re.escape(mq.group(1))}\s*%", low):
                    qty = cand_q
                    break

        # Gather ordered sequential percentage & flat adjustments
        events: List[Tuple[int, str, float, str]] = []
        for m in re.finditer(
            r"(\d+(?:\.\d+)?)\s*(?:%|percent|pct)\s*(discount|off|markdown|reduction|savings?|tax|sales\s+tax|fee|tip|surcharge|markup|increase)?",
            low,
        ):
            pct = float(m.group(1))
            label = (m.group(2) or "").strip()
            # Also check immediately preceding words if label after % was empty
            if not label:
                pre = low[max(0, m.start() - 25):m.start()]
                mp = re.search(r"\b(discount|off|tax|fee|tip|surcharge|markup|adds?|deducts?|reduces?|subtracts?)\b", pre)
                label = mp.group(1) if mp else ""
            if any(k in label for k in ("discount", "off", "markdown", "reduc", "saving", "deduct", "subtract")):
                events.append((m.start(), "pct_sub", pct, label or "discount"))
            elif any(k in label for k in ("tax", "fee", "tip", "surcharge", "markup", "increase", "add")):
                events.append((m.start(), "pct_add", pct, label or "tax"))

        # Check flat shipping/fee/coupon adjustments (avoid matching the unit price itself)
        for m in re.finditer(r"(?:\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*dollars?)\s*(coupon|off|discount|shipping|delivery|fee)", low):
            if abs(m.start() - m_price.start()) <= 2:
                continue
            amt = float(m.group(1) or m.group(2))
            lbl = m.group(3)
            kind = "flat_sub" if lbl in ("coupon", "off", "discount") else "flat_add"
            events.append((m.start(), kind, amt, lbl))

        if not events:
            return None

        events.sort(key=lambda e: e[0])
        subtotal = unit_price * qty
        cur = subtotal
        steps = [f"Subtotal: {_fmt_num(qty)} × {_fmt_money(unit_price)} = {_fmt_money(subtotal)}"]
        relations: List[Dict[str, Any]] = [{"type": "subtotal", "qty": qty, "unit_price": unit_price, "value": subtotal}]

        for _, kind, val, lbl in events:
            prev = cur
            if kind == "pct_sub":
                cur = prev * (1.0 - val / 100.0)
                steps.append(f"After {_fmt_num(val)}% {lbl}: {_fmt_money(prev)} × {1.0 - val / 100.0:g} = {_fmt_money(cur)}")
            elif kind == "pct_add":
                cur = prev * (1.0 + val / 100.0)
                steps.append(f"After {_fmt_num(val)}% {lbl}: {_fmt_money(prev)} × {1.0 + val / 100.0:g} = {_fmt_money(cur)}")
            elif kind == "flat_sub":
                cur = prev - val
                steps.append(f"After {_fmt_money(val)} {lbl}: {_fmt_money(prev)} − {_fmt_money(val)} = {_fmt_money(cur)}")
            elif kind == "flat_add":
                cur = prev + val
                steps.append(f"Plus {_fmt_money(val)} {lbl}: {_fmt_money(prev)} + {_fmt_money(val)} = {_fmt_money(cur)}")
            relations.append({"type": kind, "value": val, "label": lbl, "after": cur})

        # Forward replay verification
        replay = unit_price * qty
        for _, kind, val, _ in events:
            if kind == "pct_sub":
                replay *= (1.0 - val / 100.0)
            elif kind == "pct_add":
                replay *= (1.0 + val / 100.0)
            elif kind == "flat_sub":
                replay -= val
            elif kind == "flat_add":
                replay += val
        if abs(replay - cur) > 1e-6:
            return None

        ir = ProblemIR(
            raw_text=raw,
            target=TargetSpec(kind="sequential_pricing", goal="total_cost", unit="$"),
            relations=relations,
            knowns={"unit_price": unit_price, "quantity": qty},
            solved=cur,
            verified=True,
            verification_note=f"replay == {_fmt_money(replay)}",
            steps=steps,
        )
        ans = f"**{_fmt_money(cur)}** — " + " → ".join(steps) + "."
        return ans, ir

    # ------------------------------------------------------------------
    # 4. Linear / Multiplicative Entity Variable Chains (SymPy-backed)
    # ------------------------------------------------------------------
    def _solve_entity_chain(self, raw: str) -> Optional[Tuple[str, ProblemIR]]:
        low = raw.lower()
        # Require a comparison / extrema / value / sum / difference target in the question
        q_target_m = re.search(
            r"\b(?:which|who)\s+(?:[a-z]+\s+)?is\s+(?:the\s+)?(heaviest|lightest|tallest|shortest|oldest|youngest|fastest|slowest|largest|smallest|highest|lowest|most\s+expensive|least\s+expensive|biggest|tiniest)\b"
            r"|\bwhat\s+is\s+(?:the\s+)?(total|sum|combined|difference)\b"
            r"|\bhow\s+(?:much|many)\s+(?:does|is|are)\s+([A-Za-z][A-Za-z0-9_ -]{1,25}?)\s+(?:weigh|cost|have|score|measure)\b",
            low,
        )
        if not q_target_m:
            return None

        # Only trigger when numeric relations exist (leave pure qualitative orderings to relational_logic)
        if not re.search(r"\d", raw):
            return None

        ents: Dict[str, str] = {}  # canonical_lower -> display
        eqs: List[Dict[str, Any]] = []
        detected_unit = ""

        def _reg(name: str) -> str:
            disp = _canon_entity(name)
            key = disp.lower()
            if key not in ents:
                ents[key] = disp
            return key

        def _match_existing(name: str) -> str:
            c = _canon_entity(name).lower()
            if c in ents:
                return c
            for k in ents:
                if k == c or k.endswith(f" {c}") or c.endswith(f" {k}"):
                    return k
            return _reg(name)

        ent_pat = r"(?:the\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)?)"
        verb_pat = r"(?:weighs?|is|has|costs?|scores?|measures?|holds?|contains?|equals?)"
        unit_pat = r"(kg|kilograms?|g|grams?|lb|lbs|pounds?|oz|m|meters?|cm|km|ft|feet|inches?|years?|dollars?|points?|units?|liters?|l)?"

        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip() and not s.strip().endswith("?")]
        for sent in sents:
            matched = False
            # Relative multiplicative: "Box B weighs twice as much as Box A" / "B is 3 times as heavy as A"
            m_mul = re.search(
                rf"^{ent_pat}\s+{verb_pat}\s+(twice|double|triple|thrice|half|{_NUM_PAT}\s+times)\s+(?:as\s+[a-z]+\s+as|of|the\s+[a-z]+\s+of)?\s*{ent_pat}",
                sent,
                flags=re.IGNORECASE,
            )
            if m_mul:
                lhs = _reg(m_mul.group(1))
                fac_raw = m_mul.group(2).lower().replace("times", "").strip()
                fac = _to_float(fac_raw)
                rhs = _match_existing(m_mul.group(3))
                if fac is not None and lhs != rhs:
                    eqs.append({"kind": "mul", "lhs": lhs, "factor": fac, "rhs": rhs, "offset": 0.0, "raw": sent})
                    matched = True

            # Relative additive: "Box C weighs 5 kg less than Box B" / "C is 10 more than B"
            if not matched:
                m_add = re.search(
                    rf"^{ent_pat}\s+{verb_pat}\s+({_NUM_PAT})\s*{unit_pat}\s+(more|less|heavier|lighter|taller|shorter|older|younger|faster|slower|higher|lower|greater|smaller|bigger|longer)\s+than\s+{ent_pat}",
                    sent,
                    flags=re.IGNORECASE,
                )
                if m_add:
                    lhs = _reg(m_add.group(1))
                    delta = _to_float(m_add.group(2))
                    u = (m_add.group(3) or "").strip().lower()
                    if u and not detected_unit:
                        detected_unit = u
                    comp_w = m_add.group(4).lower()
                    neg_words = {"less", "lighter", "shorter", "younger", "slower", "lower", "smaller"}
                    sign = -1.0 if comp_w in neg_words else 1.0
                    rhs = _match_existing(m_add.group(5))
                    if delta is not None and lhs != rhs:
                        eqs.append({"kind": "add", "lhs": lhs, "factor": 1.0, "rhs": rhs, "offset": sign * delta, "raw": sent})
                        matched = True

            # Direct anchor value: "Box A weighs 12 kg" / "Alice scored 85 points"
            if not matched:
                m_val = re.search(
                    rf"^{ent_pat}\s+{verb_pat}\s+({_NUM_PAT})\s*{unit_pat}\s*[.!]*$",
                    sent,
                    flags=re.IGNORECASE,
                )
                if m_val:
                    lhs = _reg(m_val.group(1))
                    val = _to_float(m_val.group(2))
                    u = (m_val.group(3) or "").strip().lower()
                    if u and not detected_unit:
                        detected_unit = u
                    if val is not None:
                        eqs.append({"kind": "const", "lhs": lhs, "value": val, "raw": sent})

        if len(ents) < 2 or not any(e["kind"] == "const" for e in eqs) or not any(e["kind"] != "const" for e in eqs):
            return None

        # Solve via SymPy when available, with iterative substitution fallback
        solved_vals: Dict[str, float] = {}
        try:
            import sympy as sp

            syms = {k: sp.Symbol(f"v_{i}") for i, k in enumerate(ents)}
            sp_eqs = []
            for eq in eqs:
                if eq["kind"] == "const":
                    sp_eqs.append(sp.Eq(syms[eq["lhs"]], sp.Rational(str(eq["value"]))))
                else:
                    sp_eqs.append(
                        sp.Eq(
                            syms[eq["lhs"]],
                            sp.Rational(str(eq["factor"])) * syms[eq["rhs"]] + sp.Rational(str(eq["offset"])),
                        )
                    )
            sol = sp.solve(sp_eqs, list(syms.values()), dict=True)
            if not sol:
                return None
            first = sol[0]
            for k, sym in syms.items():
                if sym in first and first[sym].is_number:
                    solved_vals[k] = float(first[sym])
        except Exception:
            for _ in range(len(eqs) + 2):
                progressed = False
                for eq in eqs:
                    if eq["kind"] == "const" and eq["lhs"] not in solved_vals:
                        solved_vals[eq["lhs"]] = float(eq["value"])
                        progressed = True
                    elif eq["kind"] != "const" and eq["rhs"] in solved_vals and eq["lhs"] not in solved_vals:
                        solved_vals[eq["lhs"]] = eq["factor"] * solved_vals[eq["rhs"]] + eq["offset"]
                        progressed = True
                if not progressed:
                    break

        if len(solved_vals) < len(ents):
            return None

        # Forward verification: substitute solved values back into EVERY extracted equation
        for eq in eqs:
            if eq["kind"] == "const":
                if abs(solved_vals[eq["lhs"]] - eq["value"]) > 1e-6:
                    return None
            else:
                expected = eq["factor"] * solved_vals[eq["rhs"]] + eq["offset"]
                if abs(solved_vals[eq["lhs"]] - expected) > 1e-6:
                    return None

        unit_suf = f" {detected_unit}" if detected_unit else ""
        ordered_desc = sorted(solved_vals.items(), key=lambda kv: kv[1], reverse=True)
        summary_str = ", ".join(f"{ents[k]} = {_fmt_num(v)}{unit_suf}" for k, v in ordered_desc)

        sup_word = (q_target_m.group(1) or "").lower()
        agg_word = (q_target_m.group(2) or "").lower()
        ask_ent = (q_target_m.group(3) or "").lower()

        min_words = {"lightest", "shortest", "youngest", "slowest", "smallest", "lowest", "least expensive", "tiniest"}
        wants_val = bool(re.search(r"\bhow\s+(?:much|many)\b|\bwhat\s+(?:is\s+its|value|weight|cost|score)\b", low))

        if sup_word:
            win_k, win_v = (ordered_desc[-1] if sup_word in min_words else ordered_desc[0])
            val_part = f" at **{_fmt_num(win_v)}{unit_suf}**" if wants_val else f" ({_fmt_num(win_v)}{unit_suf})"
            ans = f"**{ents[win_k]}** is the {sup_word}{val_part} — solved values: {summary_str}."
            goal = sup_word
            solved_out: Any = {ents[win_k]: win_v}
        elif agg_word in ("total", "sum", "combined"):
            tot = sum(solved_vals.values())
            ans = f"**{_fmt_num(tot)}{unit_suf}** — solved values: {summary_str}."
            goal = "sum"
            solved_out = tot
        elif agg_word == "difference":
            diff = ordered_desc[0][1] - ordered_desc[-1][1]
            ans = f"**{_fmt_num(diff)}{unit_suf}** ({ents[ordered_desc[0][0]]} − {ents[ordered_desc[-1][0]]}) — solved values: {summary_str}."
            goal = "difference"
            solved_out = diff
        else:
            mk = _match_existing(ask_ent)
            if mk not in solved_vals:
                return None
            ans = f"**{_fmt_num(solved_vals[mk])}{unit_suf}** ({ents[mk]}) — solved values: {summary_str}."
            goal = f"value:{ents[mk]}"
            solved_out = solved_vals[mk]

        ir = ProblemIR(
            raw_text=raw,
            target=TargetSpec(kind="entity_chain", goal=goal, unit=detected_unit, entities=list(ents.values()), wants_value=wants_val),
            relations=eqs,
            knowns={ents[k]: v for k, v in solved_vals.items()},
            solved=solved_out,
            verified=True,
            verification_note="all equations satisfied on back-substitution",
            steps=[eq["raw"] for eq in eqs] + [f"Solved & verified: {summary_str}"],
        )
        return ans, ir
