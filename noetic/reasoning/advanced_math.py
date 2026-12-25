"""Advanced Mathematical Reasoning Engine for NoeticMind.

Provides general symbolic algebra & systems (SymPy), calculus, sequence/series
extrapolation (exact ratios & finite differences), probability & stochastic
certainty, clock/time duration, parallel-work rate scaling, unit conversion,
multi-item cost, and sequential balance reasoning.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _parse_time_minutes(time_str: str) -> Optional[int]:
    m = re.match(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$", time_str.strip(), re.IGNORECASE)
    if not m:
        return None
    hr = int(m.group(1))
    mn = int(m.group(2) or 0)
    ampm = (m.group(3) or "").lower()
    if ampm == "pm" and hr != 12:
        hr += 12
    elif ampm == "am" and hr == 12:
        hr = 0
    if not (0 <= hr <= 23 and 0 <= mn <= 59):
        return None
    return hr * 60 + mn


class AdvancedMathEngine:
    """Unified advanced math solver connected to NoeticMind Core."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind
        self.solved_count: int = 0

    def solve(self, text: str) -> Optional[Dict[str, Any]]:
        raw = (text or "").strip()
        if not raw:
            return None
        low = raw.lower()

        for handler in (
            self._solve_average_speed,
            self._solve_route_time_comparison,
            self._solve_two_draw_probability,
            self._solve_ordered_balance,
            self._solve_sequence,
            self._solve_numeric_comparison,
            self._solve_take_away_trick,
            self._solve_time_duration,
            self._solve_interval_fencepost,
            self._solve_parallel_work_rate,
            self._solve_proportional_scaling,
            self._solve_proportional_cost,
            self._solve_unit_rate,
            self._solve_multi_item_cost,
            self._solve_sequential_balance,
            self._solve_probability_choice,
            self._solve_stochastic_certainty,
            self._solve_symbolic_sympy,
        ):
            res = handler(raw, low)
            if res is not None:
                self.solved_count += 1
                return res
        return None

    def _solve_average_speed(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        """Compute total distance divided by total elapsed time."""
        low = self._normalize_number_words(low)
        if not re.search(r"\baverage\s+speed\b", low):
            return None
        pairs = re.findall(
            r"(\d+(?:\.\d+)?)\s*(km|kilometers?|miles?)\s*(?:in|over|for)\s*(\d+(?:\.\d+)?)\s*(hours?|hrs?|minutes?|mins?)\b",
            low,
        )
        if not pairs:
            return None
        distance_units = {"km" if p[1].startswith(("km", "kilometer")) else "mi" for p in pairs}
        if len(distance_units) != 1:
            return None
        distance = sum(float(d) for d, _, _, _ in pairs)
        hours = sum(float(t) / (60 if u.startswith(("minute", "min")) else 1) for _, _, t, u in pairs)
        if hours <= 0:
            return None
        unit = next(iter(distance_units)) + "/h"
        speed = distance / hours
        return {"kind": "average_speed", "answer": f"**{_fmt_num(speed)} {unit}** (total distance {_fmt_num(distance)} {next(iter(distance_units))} divided by {_fmt_num(hours)} hours)."}

    def _solve_route_time_comparison(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\b(?:route|option|trip)\s+[a-z]\b", low) or not re.search(r"\b(?:which|faster|shorter|less\s+time)\b", low):
            return None
        routes = re.findall(r"\b(?:route|option|trip)\s+([a-z])\D{0,30}?(\d+(?:\.\d+)?)\s*(minutes?|mins?|hours?|hrs?)\b([^.;!?]*)", low)
        if len(routes) < 2:
            return None
        _blocked_re = re.compile(r"\b(?:restricted|blocked|unsafe|forbidden|closed|prohibited|violates?)\b")
        safe_routes = [r for r in routes if not _blocked_re.search(r[3] or "")]
        if safe_routes and len(safe_routes) < len(routes):
            values = [(label.upper(), float(value) * (60 if unit.startswith(("hour", "hr")) else 1)) for label, value, unit, _ in safe_routes]
            winner, best = min(values, key=lambda item: item[1])
            excluded = ", ".join(r[0].upper() for r in routes if _blocked_re.search(r[3] or ""))
            return {
                "kind": "route_time_comparison",
                "answer": f"**Route {winner}** ({_fmt_num(best)} minutes) — Route {excluded} was excluded because it violates a safety/access constraint.",
            }
        values = [(label.upper(), float(value) * (60 if unit.startswith(("hour", "hr")) else 1)) for label, value, unit, _ in routes]
        winner, best = min(values, key=lambda item: item[1])
        details = ", ".join(f"{label}: {_fmt_num(minutes)} minutes" for label, minutes in values)
        return {"kind": "route_time_comparison", "answer": f"**Route {winner}** is fastest at {_fmt_num(best)} minutes ({details})."}

    def _solve_two_draw_probability(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\b(?:two|2)\s+(?:green|red|blue|black|white|yellow)\s+(?:balls?|marbles?|cards?)\b", low):
            return None
        if not re.search(r"\b(?:without\s+replacement|draw(?:ing)?\s+two|pick(?:ing)?\s+two|select(?:ing)?\s+two)\b", low):
            return None
        counts = {color: int(count) for count, color in re.findall(r"\b(\d+)\s+(green|red|blue|black|white|yellow)(?:\s+(?:balls?|marbles?|cards?))?\b", low)}
        target = re.search(r"\b(?:two|2)\s+(green|red|blue|black|white|yellow)\s+(?:balls?|marbles?|cards?)\b", low)
        if not target or sum(counts.values()) < 2:
            return None
        n = counts.get(target.group(1), 0)
        total = sum(counts.values())
        if n < 2:
            return {"kind": "two_draw_probability", "answer": "**0** — there are fewer than two target items to draw."}
        probability = Fraction(n, total) * Fraction(n - 1, total - 1)
        return {"kind": "two_draw_probability", "answer": f"**{probability.numerator}/{probability.denominator}** ({100 * float(probability):.2f}%), using {n}/{total} × {n-1}/{total-1} without replacement."}

    def _solve_ordered_balance(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        """Apply explicit quantity changes in their stated order."""
        # Normalize thousands separators inside numbers ("2,400" -> "2400").
        low = re.sub(r"(\d),(\d{3})\b", r"\1\2", low)
        if not re.search(
            r"\b(?:how\s+many|how\s+much|calculate|what\s+is|what\s+are)\b.{0,50}\b(?:left|remains?|now|have|final|current|balance|quantity|result|total|usable)\b"
            r"|\bwhat\s+quantity\s+remains?\b",
            low,
        ):
            return None
        # Leave hypothetical/future-projection clauses to StateTransitionEngine so
        # initial vs projected states remain isolated — unless the question asks
        # strictly for the current quantity/balance.
        asks_current_only = bool(
            re.search(r"\b(?:current|currently)\b", low)
            and not re.search(r"\b(?:after\s+the\s+plan|will\s+(?:he|she|it|they)\s+have|both)\b", low)
        )
        if re.search(r"\b(?:if|suppose)\b", low) or (re.search(r"\bplan(?:s|ning)?\s+to\b", low) and not asks_current_only):
            return None
        start = re.search(r"\b(?:has|have|contains?|holds?|starts?\s+with|begins?\s+with)\s+\$?(\d+(?:\.\d+)?)\s+([a-z]+)", low)
        if not start:
            return None
        value = Fraction(start.group(1)); item = start.group(2).rstrip("s")
        tail = low[start.end():]
        # Ignore future/scheduled/unarrived/planned clauses when computing current balance.
        tail = re.sub(r"[^.!?;,]*\b(?:plans?\s+to|planning\s+to|schedules?|scheduled|tomorrow|next\s+week|not\s+arrived|have\s+not\s+arrived)\b[^.!?;,]*", "", tail)
        # Support "discovers/finds N damaged/broken/defective" as a subtraction.
        tail = re.sub(r"\b(?:discovers?|finds?|found)\s+(\d+(?:\.\d+)?)\s+(?:damaged|broken|defective|spoiled|lost|missing)\b", r"loses \1", tail)
        # Support "receives a refund of N" as an inflow addition.
        tail = re.sub(r"\b(?:receives?|gets?)\s+(?:a\s+)?refund\s+of\s+\$?(\d+(?:\.\d+)?)\b", r"receives \1", tail)
        # Expand "remove 45 and 30" -> "remove 45, remove 30" (with separator so next verb isn't eaten as noun).
        tail = re.sub(r"\b(removes?|loses?|sells?|spends?|transfers?|pays?|gives?|drains?|releases?|deducts?|withdraws?|adds?|receives?|earns?|buys?|consumes?|collects?)\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\b", r"\1 \2, \1 \3", tail)
        operations = re.finditer(
            r"\b(sells?|spends?|pays?|uses?|gives?\s+(?:away\s+)?|donates?|loses?|removes?|consumes?|ships?|transfers?|drains?|pours?(?:\s+out)?|releases?|deducts?|withdraws?|empties?|spills?|buys?|gets?|receives?|earns?|adds?|gains?|collects?|deposits?|wins?)\s*(?:(one[- ]third|one[- ]quarter|one[- ]half|a\s+quarter|a\s+third|half|quarter|third|one|two|three|four|five)(?:\s+|(?=[,.;]))?\s*)?(?:another\s+)?\$?(\d+(?:\.\d+)?%?\s*)?(?:new\s+|more\s+|additional\s+|extra\s+)?([a-z]+)?",
            tail,
        )
        changed = False
        words = {"one": Fraction(1), "two": Fraction(2), "three": Fraction(3), "four": Fraction(4), "five": Fraction(5), "half": Fraction(1,2), "one-half": Fraction(1,2), "one half": Fraction(1,2), "quarter": Fraction(1,4), "one-quarter": Fraction(1,4), "one quarter": Fraction(1,4), "a quarter": Fraction(1,4), "third": Fraction(1,3), "one-third": Fraction(1,3), "one third": Fraction(1,3), "a third": Fraction(1,3)}
        for op in operations:
            verb, fraction_word, amount_s, noun = op.groups()
            is_pct = bool((amount_s and amount_s.strip().endswith("%")) or (noun and noun == "percent"))
            if not is_pct and noun and noun not in {"of", "the", "remaining", "remainder", "away", "more", "additional", "extra", "new", "to", "from", "into", "and", "another", "percent", "unit", "units", "through", "contents"} and noun.rstrip("s") != item:
                continue
            if fraction_word:
                amount = words[fraction_word]
                amount = value * amount if fraction_word not in {"one", "two", "three", "four", "five"} else amount
            elif amount_s:
                amt_clean = amount_s.strip()
                if amt_clean.endswith("%") or (noun and noun == "percent"):
                    amount = value * Fraction(amt_clean.rstrip("%")) / Fraction(100)
                else:
                    amount = Fraction(amt_clean)
            else:
                continue
            if verb.startswith(("sell", "spend", "pay", "use", "give", "donat", "lose", "remov", "consum", "ship", "transfer", "drain", "pour", "releas", "deduct", "withdraw", "empt", "spill")):
                value -= amount
            else:
                value += amount
            changed = True
        if not changed:
            return None
        result = _fmt_num(float(value))
        return {"kind": "ordered_balance", "answer": f"**{result} {item}{'' if value == 1 else 's'}** remain after applying each change in order."}

    # ------------------------------------------------------------------
    # 1. Symbolic Algebra, Systems of Equations & Calculus (SymPy)
    # ------------------------------------------------------------------
    def _solve_symbolic_sympy(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        is_solve = bool(re.match(r"^(?:solve|find\s+(?:the\s+)?roots?\s+of|what\s+is\s+x\s+(?:if|when))\b", low))
        is_calc = bool(re.match(r"^(?:differentiate|derivative\s+of|integrate|integral\s+of|factor|expand|simplify)\b", low))
        if not (is_solve or is_calc) and "=" not in raw:
            return None
        if not re.search(r"[a-zA-Z]", raw):
            return None
        # Avoid intercepting natural-language statements with '=' unless clearly math
        if "=" not in raw and not is_calc and not is_solve:
            return None
        try:
            import sympy as sp
            from sympy.parsing.sympy_parser import (
                implicit_multiplication_application,
                parse_expr,
                standard_transformations,
            )
            transforms = standard_transformations + (implicit_multiplication_application,)
        except Exception:
            return None

        if is_calc:
            m_c = re.match(
                r"^(differentiate|derivative\s+of|integrate|integral\s+of|factor|expand|simplify)\s+(.+?)[?!.]*$",
                raw,
                re.IGNORECASE,
            )
            if not m_c:
                return None
            op = m_c.group(1).lower()
            expr_str = m_c.group(2).strip().replace("^", "**")
            try:
                expr = parse_expr(expr_str, transformations=transforms)
                syms = sorted(expr.free_symbols, key=lambda s: s.name)
                var = syms[0] if syms else sp.Symbol("x")
                if "differentiate" in op or "derivative" in op:
                    out = sp.diff(expr, var)
                    lbl = f"Derivative with respect to `{var}`"
                elif "integrate" in op or "integral" in op:
                    out = sp.integrate(expr, var)
                    lbl = f"Indefinite integral with respect to `{var}`"
                elif op == "factor":
                    out = sp.factor(expr)
                    lbl = "Factored form"
                elif op == "expand":
                    out = sp.expand(expr)
                    lbl = "Expanded form"
                else:
                    out = sp.simplify(expr)
                    lbl = "Simplified form"
                return {"kind": "symbolic_calculus", "answer": f"**{lbl}:** `{out}`."}
            except Exception:
                return None

        # Equation(s) solving: "Solve x^2 - 5x + 6 = 0" or "Solve 2x + 3y = 13 and x - y = 4"
        body = re.sub(r"^(?:solve|find\s+(?:the\s+)?roots?\s+of|if)\s+", "", raw, flags=re.IGNORECASE).strip(" ?!.")
        eq_parts = [p.strip() for p in re.split(r"\s+and\s+|[,;]\s*", body, flags=re.IGNORECASE) if "=" in p]
        if not eq_parts:
            return None
        try:
            eqs = []
            free_syms = set()
            for ep in eq_parts:
                lhs_s, rhs_s = ep.split("=", 1)
                lhs = parse_expr(lhs_s.strip().replace("^", "**"), transformations=transforms)
                rhs = parse_expr(rhs_s.strip().replace("^", "**"), transformations=transforms)
                eqs.append(sp.Eq(lhs, rhs))
                free_syms.update(lhs.free_symbols | rhs.free_symbols)
            if not free_syms:
                return None
            syms_sorted = sorted(free_syms, key=lambda s: s.name)
            sol = sp.solve(eqs if len(eqs) > 1 else eqs[0], syms_sorted if len(syms_sorted) > 1 else syms_sorted[0], dict=True)
            if not sol:
                sol_raw = sp.solve(eqs if len(eqs) > 1 else eqs[0], syms_sorted if len(syms_sorted) > 1 else syms_sorted[0])
                if not sol_raw:
                    return {"kind": "symbolic_algebra", "answer": "**No solution** exists for that equation."}
                return {"kind": "symbolic_algebra", "answer": f"**Solution:** `{sol_raw}`."}
            formatted = []
            for sdict in sol[:4]:
                if isinstance(sdict, dict):
                    formatted.append(", ".join(f"{k} = {v}" for k, v in sdict.items()))
                else:
                    formatted.append(str(sdict))
            return {
                "kind": "symbolic_algebra",
                "answer": "**Solution:** " + "; ".join(f"`{f}`" for f in formatted) + ".",
            }
        except Exception:
            return None

    @staticmethod
    def _normalize_number_words(low: str) -> str:
        _nw = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
            "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
            "sixty": 60, "hundred": 100,
        }
        return re.sub(r"\b(" + "|".join(_nw) + r")\b", lambda m: str(_nw[m.group(1)]), low)

    # ------------------------------------------------------------------
    # 2. Sequence & Progression Solver (Ratio, Finite Diffs, Fibonacci, Letters)
    # ------------------------------------------------------------------
    def _solve_sequence(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        m_let = re.search(
            r"(?:next\s+(?:letter|term)|complete\s+the\s+sequence|continue\s+the\s+sequence|what\s+comes\s+next)[^:]*?:\s*([A-Za-z](?:\s*,\s*[A-Za-z]){2,})(?:\s*,\s*\?)?\s*\??$",
            raw.strip(),
            re.IGNORECASE,
        )
        if m_let:
            letters = [c.strip().upper() for c in m_let.group(1).split(",") if c.strip()]
            if len(letters) >= 3 and all(len(c) == 1 and "A" <= c <= "Z" for c in letters):
                ords = [ord(c) for c in letters]
                diffs_l = [ords[i + 1] - ords[i] for i in range(len(ords) - 1)]
                if len(set(diffs_l)) == 1:
                    nxt_ord = ords[-1] + diffs_l[0]
                    if ord("A") <= nxt_ord <= ord("Z"):
                        return {
                            "kind": "sequence_letter",
                            "answer": f"**{chr(nxt_ord)}** — letter sequence advancing by {diffs_l[0]} each step.",
                        }

        m_seq = re.search(
            r"(?:next\s+number|next\s+term|complete\s+the\s+sequence|continue\s+the\s+sequence|what\s+comes\s+next)[^:\d-]*[:\s]+([-\d.,\s]+?)(?:,\s*\?|\s*\?|$)",
            low,
        )
        if not m_seq:
            return None
        nums_str = [x.strip() for x in m_seq.group(1).split(",") if x.strip() and x.strip() != "?"]
        if len(nums_str) < 3:
            return None
        try:
            seq = [Fraction(x) for x in nums_str]
        except Exception:
            return None

        def _fmt_frac(f: Fraction) -> str:
            return str(f.numerator) if f.denominator == 1 else _fmt_num(float(f))

        # Check geometric progression (all nonzero, constant ratio)
        if all(x != 0 for x in seq):
            ratios = [seq[i + 1] / seq[i] for i in range(len(seq) - 1)]
            if len(set(ratios)) == 1:
                r = ratios[0]
                nxt = seq[-1] * r
                return {
                    "kind": "sequence_geometric",
                    "answer": f"**{_fmt_frac(nxt)}** — geometric progression with common ratio `r = {_fmt_frac(r)}`.",
                }

        # Check Fibonacci-like recurrence: a[n] = a[n-1] + a[n-2]
        if len(seq) >= 4 and all(seq[i] == seq[i - 1] + seq[i - 2] for i in range(2, len(seq))):
            nxt = seq[-1] + seq[-2]
            return {
                "kind": "sequence_fibonacci",
                "answer": f"**{_fmt_frac(nxt)}** — each term is the sum of the two preceding terms.",
            }

        # Polynomial finite differences up to order 4
        diffs: List[List[Fraction]] = [seq]
        for order in range(1, min(5, len(seq))):
            prev = diffs[-1]
            cur = [prev[i + 1] - prev[i] for i in range(len(prev) - 1)]
            diffs.append(cur)
            if cur and len(set(cur)) == 1:
                nxt = sum(layer[-1] for layer in diffs)
                rule_desc = (
                    f"arithmetic progression with common difference `{_fmt_frac(cur[0])}`"
                    if order == 1
                    else f"order-{order} polynomial sequence (constant difference `{_fmt_frac(cur[0])}`)"
                )
                return {
                    "kind": "sequence_polynomial",
                    "answer": f"**{_fmt_frac(nxt)}** — {rule_desc}.",
                }
        return None

    # ------------------------------------------------------------------
    # 2b. Numeric Comparison & Take-Away Perspective Puzzles
    # ------------------------------------------------------------------
    def _solve_numeric_comparison(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        m = re.search(
            r"\bwhich\s+(?:is|number\s+is)\s+(larger|bigger|greater|smaller|less)\s*:\s*(-?\d+(?:\.\d+)?)\s+or\s+(-?\d+(?:\.\d+)?)\??",
            low,
        )
        if not m:
            return None
        comp, a_s, b_s = m.group(1), m.group(2), m.group(3)
        a, b = Fraction(a_s), Fraction(b_s)
        want_smaller = comp in {"smaller", "less"}
        winner = (a_s if a < b else b_s) if want_smaller else (a_s if a > b else b_s)
        if a == b:
            return {"kind": "numeric_comparison", "answer": f"**They are equal** (`{a_s} = {b_s}`)."}
        op = "<" if want_smaller else ">"
        other = b_s if winner == a_s else a_s
        return {"kind": "numeric_comparison", "answer": f"**{winner}** is {comp} (`{winner} {op} {other}`)."}

    def _solve_take_away_trick(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        norm_l = self._normalize_number_words(low)
        m = re.search(
            r"\bhas\s+\d+(?:\.\d+)?\s+([a-z]+)\b.*?\byou\s+take\s+(?:away\s+)?(\d+(?:\.\d+)?)\s+\1\b.*?\bhow\s+many\s+\1\s+do\s+you\s+have\?",
            norm_l,
        )
        if not m:
            return None
        taken, item = m.group(2), m.group(1)
        return {
            "kind": "take_away_possession",
            "answer": f"**{taken} {item}** — you took {taken} {item}, so you have {taken}.",
        }

    # ------------------------------------------------------------------
    # 3. Time Duration & Clock Arithmetic
    # ------------------------------------------------------------------
    def _solve_time_duration(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        m_t = re.search(
            r"\b(?:leaves?|departs?|starts?|begins?)\b[^.\n]*?\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b"
            r"[^.\n]*?\b(?:arrives?|reaches?|ends?|finishes?)\b[^.\n]*?\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b",
            low,
        )
        if not m_t or not re.search(r"\b(?:how\s+long|duration|hours?|minutes?)\b", low):
            return None
        t1 = _parse_time_minutes(m_t.group(1))
        t2 = _parse_time_minutes(m_t.group(2))
        if t1 is None or t2 is None:
            return None
        diff = t2 - t1
        if diff <= 0:
            diff += 12 * 60 if diff + 12 * 60 > 0 else 24 * 60
        hrs, mins = divmod(diff, 60)
        if mins == 0:
            dur = f"**{hrs} hour{'s' if hrs != 1 else ''}**"
        elif hrs == 0:
            dur = f"**{mins} minute{'s' if mins != 1 else ''}**"
        else:
            dur = f"**{hrs} hour{'s' if hrs != 1 else ''} and {mins} minute{'s' if mins != 1 else ''}**"
        return {
            "kind": "time_duration",
            "answer": f"The journey/duration is {dur} (from {m_t.group(1).upper()} to {m_t.group(2).upper()}).",
        }

    # ------------------------------------------------------------------
    # 4. Parallel Work Rate Invariance, Interval Fencepost & Proportional Scaling
    # ------------------------------------------------------------------
    def _solve_interval_fencepost(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        norm_l = self._normalize_number_words(low)
        counts = [int(c) for c, _ in re.findall(r"\b(\d+)\s+(pills?|tablets?|doses?|posts?|trees?|chimes?|bells?|steps?)\b", norm_l)]
        m_every = re.search(r"\bevery\s+(?:(\d+(?:\.\d+)?)\s+)?(minutes?|hours?|seconds?|meters?|feet)\b", norm_l)
        if not (counts and m_every and re.search(r"\bhow\s+long\b", norm_l)):
            return None
        n = max(counts)
        step_str = m_every.group(1) or "1"
        step = Fraction(step_str)
        unit = m_every.group(2)
        if n < 2:
            return None
        total = (n - 1) * step
        total_str = str(total.numerator) if total.denominator == 1 else _fmt_num(float(total))
        return {
            "kind": "interval_fencepost",
            "answer": f"**{total_str} {unit}** — {n} items have {n - 1} intervals of {step_str} {unit} between the first and the last.",
        }

    def _solve_proportional_scaling(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        norm_l = self._normalize_number_words(low)
        m_each = re.search(
            r"\b(?:a|an|1|one)\s+([a-z]+)\s+has\s+(\d+(?:\.\d+)?)\s+([a-z]+)\b"
            r".*?\bhow\s+many\s+\3\s+do\s+(\d+(?:\.\d+)?)\s+[a-z]+\s+have\b",
            norm_l,
        )
        if m_each:
            per = Fraction(m_each.group(2))
            unit = m_each.group(3)
            count = Fraction(m_each.group(4))
            ans = per * count
            ans_str = str(ans.numerator) if ans.denominator == 1 else _fmt_num(float(ans))
            return {
                "kind": "proportional_scaling",
                "answer": f"**{ans_str} {unit}** ({_fmt_num(float(per))} × {_fmt_num(float(count))}).",
            }
        m_rec = re.search(
            r"\bneeds?\s+(\d+(?:\.\d+)?)\s+([a-z]+)\s+for\s+(\d+(?:\.\d+)?)\s+([a-z]+)\b"
            r".*?\bhow\s+many\s+\2\s+(?:are\s+needed\s+)?for\s+(\d+(?:\.\d+)?)\s+[a-z]+\b",
            norm_l,
        )
        if m_rec:
            a, unit, b, _item, c = (
                Fraction(m_rec.group(1)),
                m_rec.group(2),
                Fraction(m_rec.group(3)),
                m_rec.group(4),
                Fraction(m_rec.group(5)),
            )
            if b != 0:
                ans = a * c / b
                ans_str = str(ans.numerator) if ans.denominator == 1 else _fmt_num(float(ans))
                return {
                    "kind": "proportional_scaling",
                    "answer": f"**{ans_str} {unit}**.",
                }
        return None

    def _solve_parallel_work_rate(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        norm_l = self._normalize_number_words(low)
        m_pw = re.search(
            r"(?:\bif\s+)?\b(\d+(?:\.\d+)?)\s+([a-z]+)\s+([a-z]{3,16})\s+"
            r"(\d+(?:\.\d+)?)\s+([a-z]+)\s+in\s+(\d+(?:\.\d+)?)\s+(minutes?|hours?|seconds?|days?)\b"
            r".*?\bhow\s+long\s+(?:would|will|does|do)\s+(\d+(?:\.\d+)?)\s+\2\s+take\s+to\s+[a-z]{3,16}\s+(\d+(?:\.\d+)?)\s+\5\?",
            norm_l,
        )
        if not m_pw:
            return None
        n1, _ag, _v, k1, _item, t1, unit, n2, k2 = (
            Fraction(m_pw.group(1)),
            m_pw.group(2),
            m_pw.group(3),
            Fraction(m_pw.group(4)),
            m_pw.group(5),
            Fraction(m_pw.group(6)),
            m_pw.group(7),
            Fraction(m_pw.group(8)),
            Fraction(m_pw.group(9)),
        )
        if k1 == 0 or n2 == 0:
            return None
        # Each agent works at rate (k1 / (n1 * t1)) items per unit time => time = t1 * (k2 / k1) * (n1 / n2)
        ans_t = t1 * (k2 / k1) * (n1 / n2)
        ans_str = str(ans_t.numerator) if ans_t.denominator == 1 else _fmt_num(float(ans_t))
        return {
            "kind": "parallel_work_rate",
            "answer": f"**{ans_str} {unit}** — each {_ag.rstrip('s')} works in parallel at the same per-unit rate.",
        }

    def _solve_proportional_cost(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        _num_words = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12,
        }
        norm_l = re.sub(
            r"\b(" + "|".join(_num_words) + r")\b",
            lambda m: str(_num_words[m.group(1)]),
            low,
        )
        m_pc = re.search(
            r"\bif\s+(\d+(?:\.\d+)?)\s+([a-z]{2,20})\s+costs?\s*([₹$€£]?)\s*(\d+(?:\.\d+)?)\b"
            r"[^.?]*?\bhow\s+much\s+(?:do|does|will|would)\s+(\d+(?:\.\d+)?)\s+([a-z]{2,20})\s+cost\?",
            norm_l,
        )
        if not m_pc:
            return None
        q1, p1, sym, q2 = float(m_pc.group(1)), float(m_pc.group(4)), m_pc.group(3) or "", float(m_pc.group(5))
        if q1 == 0:
            return None
        total = (p1 / q1) * q2
        return {
            "kind": "proportional_cost",
            "answer": f"**{sym}{_fmt_num(total)}** (unit cost {sym}{_fmt_num(p1 / q1)} × {_fmt_num(q2)}).",
        }

    # ------------------------------------------------------------------
    # 5. Unit Rate Scaling ("There are 24 hours in a day. How many in 3 days?")
    # ------------------------------------------------------------------
    def _solve_unit_rate(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        m_ur = re.search(
            r"\bthere\s+(?:are|is)\s+(\d+(?:\.\d+)?)\s+([a-z]+)\s+in\s+(?:a|an|1|one)\s+([a-z]+)\b"
            r".*?\bhow\s+many\s+\2\s+are\s+(?:there\s+)?in\s+(\d+(?:\.\d+)?)\s+[a-z]+\?",
            low,
        )
        if not m_ur:
            return None
        per_unit = float(m_ur.group(1))
        small_u = m_ur.group(2)
        count = float(m_ur.group(4))
        total = per_unit * count
        return {
            "kind": "unit_rate",
            "answer": f"**{_fmt_num(total)} {small_u}** ({_fmt_num(per_unit)} × {_fmt_num(count)}).",
        }

    # ------------------------------------------------------------------
    # 6. Multi-Item Weighted Cost
    # ------------------------------------------------------------------
    def _solve_multi_item_cost(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        prices: Dict[str, Tuple[float, str]] = {}
        for m_p in re.finditer(
            r"\b(?:a|an|one)\s+([a-z]{2,20})\s+costs?\s*([₹$€£]?)\s*(\d+(?:\.\d+)?)\b",
            low,
        ):
            item = m_p.group(1).rstrip("s")
            prices[item] = (float(m_p.group(3)), m_p.group(2) or "")
        if len(prices) < 1 or not re.search(r"\b(?:total\s+cost|how\s+much\s+(?:does|will|in\s+total))\b", low):
            return None
        total = 0.0
        cur_sym = ""
        breakdown: List[str] = []
        for m_q in re.finditer(r"\b(\d+)\s+([a-z]{2,22})\b", low):
            qty = int(m_q.group(1))
            noun = m_q.group(2).rstrip("s")
            if noun in prices:
                p, sym = prices[noun]
                cur_sym = cur_sym or sym
                sub = qty * p
                total += sub
                breakdown.append(f"{qty} × {sym}{_fmt_num(p)}")
        if not breakdown:
            return None
        return {
            "kind": "multi_item_cost",
            "answer": f"**{cur_sym}{_fmt_num(total)}** ({' + '.join(breakdown)}).",
        }

    # ------------------------------------------------------------------
    # 7. Sequential Balance / Budget Arithmetic
    # ------------------------------------------------------------------
    def _solve_sequential_balance(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        m_init = re.search(r"\b(?:[a-z]+)\s+has\s+([₹$€£]?)\s*(\d+(?:\.\d+)?)\b", low)
        if not m_init or not re.search(r"\b(?:how\s+much\s+(?:remains|is\s+left|does\s+\w+\s+have\s+left))\b", low):
            return None
        sym = m_init.group(1) or ""
        bal = float(m_init.group(2))
        spends: List[float] = []
        for m_sp in re.finditer(r"\b(?:spends?|pays?|loses?|gives?\s+away)\s+([^.?]+)", low):
            spends.extend(float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", m_sp.group(1)))
        if not spends:
            return None
        rem = bal - sum(spends)
        return {
            "kind": "sequential_balance",
            "answer": f"**{sym}{_fmt_num(rem)}** remains ({sym}{_fmt_num(bal)} − {' − '.join(sym + _fmt_num(s) for s in spends)}).",
        }

    # ------------------------------------------------------------------
    # 8. Discrete Probability & Likelihood Comparison
    # ------------------------------------------------------------------
    def _solve_probability_choice(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\b(?:more\s+likely|most\s+likely|probability|chance)\b", low):
            return None
        counts: List[Tuple[int, str]] = []
        for m_c in re.finditer(r"\b(\d+)\s+([a-z]{2,20})\s+(?:balls?|marbles?|cards?|tokens?|candies|coins?|items?)\b", low):
            counts.append((int(m_c.group(1)), m_c.group(2)))
        if len(counts) < 2:
            return None
        total = sum(c for c, _ in counts)
        if total <= 0:
            return None
        counts_sorted = sorted(counts, key=lambda x: -x[0])
        top_c, top_lbl = counts_sorted[0]
        if len(counts_sorted) >= 2 and counts_sorted[0][0] == counts_sorted[1][0]:
            return {
                "kind": "probability_tie",
                "answer": f"**Equally likely** — each has {top_c}/{total} ({round(100 * top_c / total, 1)}%) probability.",
            }
        details = ", ".join(f"{lbl}: {c}/{total} ({round(100 * c / total, 1)}%)" for c, lbl in counts_sorted)
        return {
            "kind": "probability_comparison",
            "answer": f"**{top_lbl.title()}** is more likely ({details}).",
        }

    # ------------------------------------------------------------------
    # 9. Stochastic / Random Trial Certainty
    # ------------------------------------------------------------------
    def _solve_stochastic_certainty(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        if (
            re.search(r"\b(?:flipped|tossed|rolled|spun|random(?:ly)?)\b", low)
            and re.search(r"\b(?:for\s+certain|certainly|definitely|guaranteed)\b", low)
        ):
            return {
                "kind": "stochastic_uncertainty",
                "answer": "**No** — a fair random event (such as coin flips or die rolls) is probabilistic, so the exact final outcome cannot be known for certain in advance.",
            }
        return None
