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
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "_mind", None), "AdvancedMathEngine", "solve"):
            return None
        raw = (text or "").strip()
        if not raw:
            return None
        low = raw.lower()

        for handler in (
            self._solve_average_speed,
            self._solve_rate_change,
            self._solve_arrival_comparison,
            self._solve_expected_value_route,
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

    def _solve_rate_change(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        """Solve proportional production/flow rate problems with a speed/rate decrease or increase."""
        low_n = self._normalize_number_words(low)
        m_rate = re.search(
            r"\b(?:produces?|outputs?|manufactures?|makes?|processes?|generates?|builds?|assembles?|prints?|delivers?)\s+(\d+(?:\.\d+)?)\s+([a-z]+)\s+"
            r"(?:every|per|in)\s+(\d+(?:\.\d+)?)\s+(seconds?|minutes?|mins?|hours?|hrs?)\b",
            low_n,
        )
        m_chg = re.search(
            r"\b(?:(?:output|production|operating|running|work)\s+)?(?:speed|rate|output)\s+"
            r"(decreases?|drops?|falls?|reduces?|slows?|increases?|rises?|grows?)\s+by\s+"
            r"((?:one|two|three|four|five|a)[- ]+(?:half|third|thirds|quarter|quarters|fourth|fourths|fifth|fifths)|half|\d+(?:\.\d+)?\s*%|\d+(?:\.\d+)?/\d+(?:\.\d+)?)(?=\s|[.,;!?]|$)",
            low,
        )
        m_dur = re.search(
            r"\b(?:next|following|for\s+another)\s+(\d+(?:\.\d+)?)\s+(seconds?|minutes?|mins?|hours?|hrs?)\b",
            low_n,
        )
        if not (m_rate and m_chg and m_dur):
            return None
        base_qty = Fraction(m_rate.group(1))
        item = m_rate.group(2).rstrip("s")
        base_t = Fraction(m_rate.group(3))
        base_u = m_rate.group(4)
        next_t = Fraction(m_dur.group(1))
        next_u = m_dur.group(2)
        if base_u[:3] != next_u[:3]:
            return None
        base_rate = base_qty / base_t
        chg_verb = m_chg.group(1).lower()
        chg_raw = m_chg.group(2).strip().lower()
        _nw = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        _dw = {"half": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5}
        _ch_norm = re.sub(r"[- ]+", " ", chg_raw)
        if _ch_norm == "half":
            delta = Fraction(1, 2)
        elif len(_ch_norm.split()) == 2 and _ch_norm.split()[0] in _nw and _ch_norm.split()[1] in _dw:
            delta = Fraction(_nw[_ch_norm.split()[0]], _dw[_ch_norm.split()[1]])
        elif chg_raw.endswith("%"):
            delta = Fraction(chg_raw[:-1].strip()) / Fraction(100)
        else:
            delta = Fraction(chg_raw)
        is_dec = any(chg_verb.startswith(p) for p in ("decreas", "drop", "fall", "reduc", "slow"))
        new_rate = base_rate * (Fraction(1) - delta if is_dec else Fraction(1) + delta)
        total_out = new_rate * next_t
        res_s = _fmt_num(float(total_out))
        return {
            "kind": "rate_change",
            "answer": (
                f"**{res_s} {item}{'' if total_out == 1 else 's'}** — base rate is `{_fmt_num(float(base_rate))}/{base_u.rstrip('s')}`; "
                f"after adjusting by `{'-' if is_dec else '+'}{chg_raw}`, the new rate is `{_fmt_num(float(new_rate))}/{next_u.rstrip('s')}`, "
                f"yielding **`{res_s}`** in `{_fmt_num(float(next_t))}` {next_u}."
            ),
        }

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

    def _solve_arrival_comparison(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        """Compare departure time + travel duration for two schedules ('Which arrives first, and by how many minutes?')."""
        low_n = self._normalize_number_words(low)
        trips = re.findall(
            r"\bdeparts?\s+at\s+(\d{1,2}:\d{2}\s*(?:am|pm))\s+and\s+(?:travels?|runs?|takes?)\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*(minutes?|mins?|hours?|hrs?)\b",
            low_n,
        )
        if len(trips) < 2 or not re.search(r"\b(?:arrives?\s+first|earlier|before|difference|by\s+how\s+many\s+minutes)\b", low_n):
            return None
        arrivals: List[Tuple[int, int, str]] = []
        for idx, (dep_s, dur_s, unit) in enumerate(trips, 1):
            dep_min = _parse_time_minutes(dep_s)
            if dep_min is None:
                return None
            dur_min = float(dur_s) * (60.0 if unit.startswith(("hour", "hr")) else 1.0)
            arr_min = int(round(dep_min + dur_min))
            arr_hr_24, arr_m = divmod(arr_min % (24 * 60), 60)
            ampm = "AM" if arr_hr_24 < 12 else "PM"
            hr12 = arr_hr_24 % 12 or 12
            arrivals.append((arr_min, idx, f"{hr12}:{arr_m:02d} {ampm}"))
        arrivals_sorted = sorted(arrivals, key=lambda x: x[0])
        w_min, w_idx, w_str = arrivals_sorted[0]
        r_min, r_idx, r_str = arrivals_sorted[1]
        diff = r_min - w_min
        if diff == 0:
            return {"kind": "arrival_comparison", "answer": f"**Tie** — both arrive at **{w_str}**."}
        ordinal = "first" if w_idx == 1 else "second" if w_idx == 2 else f"#{w_idx}"
        return {
            "kind": "arrival_comparison",
            "answer": (
                f"**The {ordinal} train/schedule arrives first**, by **{diff} minute{'s' if diff != 1 else ''}** "
                f"(Schedule {w_idx} arrives at **{w_str}** vs Schedule {r_idx} at **{r_str}**)."
            ),
        }

    def _solve_expected_value_route(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        """Compute expected travel time/cost with probabilistic delays: E[X] = base + p * delay."""
        low_n = self._normalize_number_words(low)
        if not re.search(r"\bexpected\s+(?:travel\s+)?(?:time|duration|cost)\b", low_n) or "%" not in low_n:
            return None
        bases = re.findall(r"\b(?:route|option|path)\s+([a-z0-9]+)\s+(?:takes?|costs?|is)\s+(\d+(?:\.\d+)?)\s*(minutes?|mins?|hours?|hrs?|dollars?|\$)?\b", low_n)
        if len(bases) < 2:
            return None
        expected: Dict[str, Tuple[float, str, str]] = {}
        for lbl, b_str, unit in bases:
            b_val = float(b_str)
            u_disp = unit or "minutes"
            label_u = lbl.upper()
            # Check for explicit "% chance of an additional D" clause mentioning this route/option
            m_del = re.search(
                rf"\b(?:route|option|path)\s+{re.escape(lbl)}\s+has\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*%\s+chance\s+of\s+(?:an?\s+)?(?:additional|extra)?\s*(\d+(?:\.\d+)?)[-\s]+(minute|min|hour|hr)\b",
                low_n,
            )
            if m_del:
                p_del = float(m_del.group(1)) / 100.0
                d_val = float(m_del.group(2)) * (60.0 if m_del.group(3).startswith(("hour", "hr")) else 1.0)
                exp_v = b_val + p_del * d_val
                detail = f"{_fmt_num(b_val)} + {m_del.group(1)}% × {_fmt_num(d_val)} = **{_fmt_num(exp_v)} {u_disp}**"
            else:
                exp_v = b_val
                detail = f"**{_fmt_num(exp_v)} {u_disp}**"
            expected[label_u] = (exp_v, u_disp, detail)
        best_lbl = min(expected, key=lambda k: expected[k][0])
        comp_str = "; ".join(f"Route {k}: {v[2]}" for k, v in expected.items())
        return {
            "kind": "expected_value_comparison",
            "answer": f"**Route {best_lbl}** has the shorter expected time ({comp_str}).",
        }

    def _solve_two_draw_probability(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        low = self._normalize_number_words(low)
        if not re.search(r"\b(?:without\s+replacement|draw(?:ing)?\s+2|draw(?:ing)?\s+two|pick(?:ing)?\s+(?:2|two)|select(?:ing)?\s+(?:2|two))\b", low):
            return None
        counts_list = [
            (color, int(count))
            for count, color in re.findall(r"\b(\d+)\s+(green|red|blue|black|white|yellow|orange|purple)(?:\s+(?:balls?|marbles?|cards?|tokens?|items?))?\b", low)
        ]
        counts: Dict[str, int] = {}
        for col, cnt in counts_list:
            counts[col] = counts.get(col, 0) + cnt
        total = sum(counts.values())
        if total < 2:
            return None
        # Case A: "both ... have the same color" (sum of C(n_i, 2) / C(total, 2))
        if re.search(r"\bsame\s+color\b", low):
            favorable = sum(n * (n - 1) // 2 for n in counts.values() if n >= 2)
            denom = total * (total - 1) // 2
            prob = Fraction(favorable, denom)
            breakdown = " + ".join(f"C({n},2)" for _, n in counts_list if n >= 2) or "0"
            return {
                "kind": "two_draw_probability",
                "answer": (
                    f"**{prob.numerator}/{prob.denominator}** ({100 * float(prob):.2f}%) — "
                    f"({breakdown}) / C({total},2) = {favorable}/{denom} without replacement."
                ),
            }
        # Case B: "two <color> items"
        target = re.search(r"\b2\s+(green|red|blue|black|white|yellow|orange|purple)(?:\s+(?:balls?|marbles?|cards?|tokens?|items?))?\b", low)
        if not target:
            return None
        n = counts.get(target.group(1), 0)
        if n < 2:
            return {"kind": "two_draw_probability", "answer": "**0** — there are fewer than two target items to draw."}
        probability = Fraction(n, total) * Fraction(n - 1, total - 1)
        return {"kind": "two_draw_probability", "answer": f"**{probability.numerator}/{probability.denominator}** ({100 * float(probability):.2f}%), using {n}/{total} × {n-1}/{total-1} without replacement."}

    def _solve_ordered_balance(self, raw: str, low: str) -> Optional[Dict[str, Any]]:
        """Apply explicit quantity changes in their stated order (add, subtract, percent, double, triple, halve, scale)."""
        # Normalize thousands separators inside numbers ("2,400" -> "2400").
        low = re.sub(r"(\d),(\d{3})\b", r"\1\2", low)
        if not re.search(
            r"\b(?:how\s+many|how\s+much|calculate|what\s+is|what\s+are)\b.{0,50}\b(?:left|remains?|remaining|now|have|final|current|balance|quantity|amount|result|total|usable)\b"
            r"|\bwhat\s+quantity\s+remains?\b",
            low,
        ):
            return None
        # Defer combined multi-domain prompts (belief revision / location / uncertainty alongside math)
        # to compositional reasoning so secondary sub-questions are not dropped.
        if re.search(r"\b(?:believes?|belief|contradict|where\s+(?:is|was)\b|sensor\s+(?:location|position))\b", low):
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
        start = (
            re.search(r"\b(?:has|have|contains?|holds?|starts?\s+(?:with|at)|begins?\s+(?:with|at))\s+\$?(\d+(?:\.\d+)?)\s+([a-z]+)", low)
            or re.search(r"\b(?:initially\s+(?:holding|containing|having)|beginning\s+with|starting\s+(?:with|from)|with\s+(?:an?\s+)?initial\s+(?:balance|reserve|stock|volume)\s+of)\s+\$?(\d+(?:\.\d+)?)\s+([a-z]+)", low)
        )
        if not start:
            return None
        value = Fraction(start.group(1)); item = start.group(2).rstrip("s")
        tail = low[start.end():]
        # Ignore future/scheduled/unarrived/planned/uncertain clauses when computing current balance.
        tail = re.sub(r"[^.!?;,]*\b(?:plans?\s+to|planning\s+to|schedules?|scheduled|tomorrow|next\s+week|not\s+arrived|have\s+not\s+arrived|may\s+or\s+may\s+not|might\s+or\s+might\s+not)\b[^.!?;,]*", "", tail)
        # Support "discovers/finds N damaged/broken/defective" as a subtraction.
        tail = re.sub(r"\b(?:discovers?|finds?|found)\s+(\d+(?:\.\d+)?)\s+(?:damaged|broken|defective|spoiled|lost|missing)\b", r"loses \1", tail)
        # Support "receives a refund of N" as an inflow addition.
        tail = re.sub(r"\b(?:receives?|gets?)\s+(?:a\s+)?refund\s+of\s+\$?(\d+(?:\.\d+)?)\b", r"receives \1", tail)
        # Expand "remove 45 and 30" -> "remove 45, remove 30" (with separator so next verb isn't eaten as noun).
        tail = re.sub(r"\b(removes?|loses?|drops?|sells?|spends?|transfers?|pays?|gives?|drains?|releases?|deducts?|withdraws?|decreases?|reduces?|subtracts?|adds?|receives?|earns?|buys?|consumes?|collects?|increases?|restocks?|replenishes?)\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\b", r"\1 \2, \1 \3", tail)

        words = {
            "one": Fraction(1), "two": Fraction(2), "three": Fraction(3), "four": Fraction(4), "five": Fraction(5),
        }
        _num_w = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
        _den_w = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5, "sixth": 6, "sixths": 6, "eighth": 8, "eighths": 8, "tenth": 10, "tenths": 10}
        def _parse_frac(f_str: str) -> Optional[Fraction]:
            fl = re.sub(r"[- ]+", " ", f_str.strip().lower())
            if fl == "half":
                return Fraction(1, 2)
            parts = fl.split()
            if len(parts) == 2 and parts[0] in _num_w and parts[1] in _den_w:
                return Fraction(_num_w[parts[0]], _den_w[parts[1]])
            return words.get(fl)

        _frac_re_tok = r"(?:(?:one|two|three|four|five|six|seven|eight|nine|a|an)[- ]+(?:half|halves|thirds?|quarters?|fourths?|fifths?|sixths?|eighths?|tenths?)|half)"
        _sub_verbs = (
            "sell", "spend", "pay", "use", "give", "donat", "lose", "remov", "consum",
            "ship", "transfer", "drain", "pour out", "releas", "deduct", "withdraw", "empt",
            "spill", "drop", "decreas", "reduc", "subtract", "cut", "leak", "evaporat", "pump",
        )
        _delta_pat = (
            r"\b(?P<verb>sells?|spends?|pays?|uses?|gives?\s+(?:away\s+)?|donates?|loses?|removes?|consumes?|"
            r"ships?|transfers?|drains?|pours?(?:\s+out|\s+in|\s+back)?|releases?|deducts?|withdraws?|empties?|spills?|"
            r"drops?|decreases?(?:\s+by)?|reduces?(?:\s+by)?|subtracts?|cuts?(?:\s+by)?|leaks?|evaporates?|"
            r"buys?|gets?|receives?|earns?|adds?|gains?|collects?|deposits?|wins?|increases?(?:\s+by)?|"
            r"restocks?|replenishes?|refills?|tops?\s+up)\s*"
            rf"(?:(?P<frac>{_frac_re_tok}|one|two|three|four|five)(?:\s+|(?=[,.;]))?\s*)?"
            r"(?:another\s+)?\$?(?P<amt>\d+(?:\.\d+)?%?\s*)?(?:new\s+|more\s+|additional\s+|extra\s+)?(?P<noun>[a-z]+)?"
        )
        _scale_pat = (
            r"\b(?P<scale>doubles?|doubled|triples?|tripled|quadruples?|quadrupled|halves?|halved|"
            r"cuts?\s+in\s+half|multipl(?:y|ies|ied)\s+by\s+(?P<mfac>\d+(?:\.\d+)?)|"
            r"divid(?:e|es|ed)\s+by\s+(?P<dfac>\d+(?:\.\d+)?))\b"
        )
        _subj_pat = (
            rf"(?P<sfrac>{_frac_re_tok})"
            r"(?:\s+of\s+(?:what\s+(?:is\s+left|remains)|(?:the|its|their)\s+(?:(?:remaining|remainder|current)\s+)?(?:water|contents|liquid|fuel|stock|total|samples?|amount|volume|supply|it|[a-z]+)?|(?:remaining|remainder)\s+[a-z]+))?"
            r"(?:\s+(?:is|are|was|were|gets?))?\s+(?P<spverb>drains?\s+away|drained|leaks?\s+out|leaked\s+out|leaked|pumped|transferred|moved|removed|spent|consumed|used|lost|added|gained|received|poured\s+back|poured\s+in|poured\s+out|poured|released)"
            r"|\b(?P<sqty>\d+(?:\.\d+)?%?)\s+(?:more\s+|additional\s+)?(?:[a-z]+\s+){0,2}?(?:is|are|was|were)\s+(?P<sqverb>poured\s+back|poured\s+in|added|received|gained|deposited|poured\s+out|removed|transferred|drained|pumped|lost|used|spent|deducted)\b"
        )
        combined_re = re.compile(f"{_scale_pat}|{_subj_pat}|{_delta_pat}", re.IGNORECASE)
        allowed_nouns = {
            "of", "the", "remaining", "remainder", "away", "more", "additional", "extra", "new",
            "to", "from", "into", "and", "then", "another", "percent", "unit", "units", "through",
            "contents", "stock", "inventory", "balance", "amount", "quantity", "total", "it", "them",
        }
        changed = False
        for op in combined_re.finditer(tail):
            if op.group("sfrac"):
                fr = _parse_frac(op.group("sfrac"))
                if fr is None:
                    continue
                amount = value * fr
                sv = (op.group("spverb") or "").lower()
                if sv.startswith(("add", "gain", "receiv")) or sv in ("poured in", "poured back"):
                    value += amount
                else:
                    value -= amount
                changed = True
                continue
            if op.group("sqty"):
                sq_clean = op.group("sqty").strip()
                amount = (value * Fraction(sq_clean.rstrip("%")) / Fraction(100)) if sq_clean.endswith("%") else Fraction(sq_clean)
                sqv = (op.group("sqverb") or "").lower()
                if sqv.startswith(("add", "receiv", "gain", "deposit")) or sqv in ("poured in", "poured back"):
                    value += amount
                else:
                    value -= amount
                changed = True
                continue
            scale = op.group("scale")
            if scale:
                sl = scale.lower()
                if sl.startswith("doubl"):
                    value *= 2
                elif sl.startswith("tripl"):
                    value *= 3
                elif sl.startswith("quadrupl"):
                    value *= 4
                elif sl.startswith("halv") or "in half" in sl:
                    value /= 2
                elif op.group("mfac"):
                    value *= Fraction(op.group("mfac"))
                elif op.group("dfac"):
                    d_v = Fraction(op.group("dfac"))
                    if d_v != 0:
                        value /= d_v
                changed = True
                continue

            verb = op.group("verb") or ""
            fraction_word = op.group("frac")
            amount_s = op.group("amt")
            noun = op.group("noun")
            is_pct = bool((amount_s and amount_s.strip().endswith("%")) or (noun and noun == "percent"))
            if not is_pct and noun and noun not in allowed_nouns and noun.rstrip("s") != item:
                continue
            if fraction_word:
                fw_low = fraction_word.lower().strip()
                fr_parsed = _parse_frac(fw_low)
                if fr_parsed is None:
                    continue
                amount = value * fr_parsed if fw_low not in {"one", "two", "three", "four", "five"} else fr_parsed
            elif amount_s:
                amt_clean = amount_s.strip()
                if amt_clean.endswith("%") or (noun and noun == "percent"):
                    amount = value * Fraction(amt_clean.rstrip("%")) / Fraction(100)
                else:
                    amount = Fraction(amt_clean)
            else:
                continue
            vl = verb.lower().strip()
            if vl in ("pour back", "pours back", "poured back", "pour in", "pours in", "poured in"):
                value += amount
            elif vl.startswith(_sub_verbs) or vl == "pour" or vl.startswith("pour "):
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
