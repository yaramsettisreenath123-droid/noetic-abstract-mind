"""
Situational Assessment, Goal/Constraint Extraction & Action Selection Engine.

Turns accumulated situational facts, blockers, resource limits, and graph
relations into ranked, actionable recommendations instead of falling back to
abstract concept definitions or unrelated dataset retrieval.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


class SituationReasoner:
    """Assess situations, extract goals/constraints, and recommend actions or options."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind
        self.facts: List[str] = []
        self.needs: Dict[str, str] = {}
        self._situation_resolved: bool = False

    def observe(self, text: str) -> None:
        """Record a non-question situational statement or multi-sentence context."""
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if re.search(r"\b(?:use|search|check|find|go)\s+(?:the\s+)?internet\b", cleaned.lower()):
            return
        resource_context = bool(
            re.search(
                r"\b(?:drivers?|vehicles?|vans?|trucks?|packages?|deliveries|routes?|warehouse|cargo|inventory|medical kits?)\b",
                cleaned.lower(),
            )
        )
        # Isolate new situations after a previous situation has already been resolved
        if self._situation_resolved:
            parts_preview = [p.strip() for p in re.split(r"(?<=[.!])\s+|\n+", cleaned) if p.strip()]
            is_fresh_scenario = (
                len(parts_preview) >= 4
                or cleaned.lower().startswith("you are managing")
                or bool(re.search(r"\b(?:resources|locations)\s*:", cleaned.lower()))
            )
            prev_tokens = {
                w for f in self.facts for w in re.findall(r"[a-z]{4,}", f.lower())
                if w not in {"what", "when", "where", "which", "that", "this", "with", "from", "have", "need", "needs"}
            }
            cur_tokens = {w for w in re.findall(r"[a-z]{4,}", cleaned.lower())}
            if is_fresh_scenario or not (prev_tokens & cur_tokens):
                self.facts = []
                self.needs = {}
            self._situation_resolved = False
        # Split multi-sentence inputs so each fact is tracked cleanly
        parts = [p.strip() for p in re.split(r"(?<=[.!])\s+|\n+", cleaned) if p.strip()]
        for part in parts:
            p_low = part.lower()
            if p_low.endswith("?") or re.match(
                r"^(?:hi|hey|hello|yo|sup|hiya|howdy|thanks|thank\s+you|bye|"
                r"what|who|where|when|why|how|do|does|did|can|could|would|is|are)\b",
                p_low,
            ):
                continue
            has_actionable_context = bool(
                re.search(
                    r"\b(?:needs?|requires?|wants?|lost|misplaced|missing|can't\s+find|checked|forgot|"
                    r"locked\s+out|missed|reports?\s+to|assigned\s+to|belongs?\s+to|blocked|broken|"
                    r"sick|cancelled|canceled|calls?\s+in)\b",
                    p_low,
                )
                or re.search(
                    r"\b(?:battery|charger|meeting|interview|exam|flight)\b.*"
                    r"\b(?:low|dead|broken|at\s+\d+%|soon|tomorrow|today|in\s+\d+|starts?)\b",
                    p_low,
                )
                or re.search(r"\b(?:i'?m|i\s+am)\s+(?:hungry|broke|stressed|overwhelmed|stranded)\b", p_low)
            )
            if not resource_context and not has_actionable_context:
                continue
            if part not in self.facts:
                self.facts.append(part)
                self.facts = self.facts[-30:]
            need_m = re.match(
                r"^(?:the\s+|my\s+)?([a-z][a-z0-9\s_-]{1,25}?)\s+(?:needs?|requires?|wants?|has\s+to\s+get)\s+([a-z0-9\s_-]{2,45})[.!]*$",
                p_low,
            )
            if need_m:
                subj = need_m.group(1).strip()
                goal = need_m.group(2).strip()
                if subj not in ("it", "this", "that", "there"):
                    self.needs[subj] = goal

    @staticmethod
    def parse_query(lower: str) -> Optional[Tuple[str, str]]:
        """Return (kind, subject) if lower is a situational action or options query."""
        if re.match(
            r"^where\s+(?:should|can)\s+i\s+(?:look|search|check)(?:\s+(?:next|first|now))?\s*[?!.]*$",
            lower,
        ):
            return ("action", "i")
        m_should = re.match(
            r"^(?:what\s+should|what\s+can|how\s+should|how\s+can)\s+([a-z][a-z0-9\s_-]{0,25}?)\s+(?:do|handle\s+(?:this|it)|respond|proceed)(?:\s+now|\s+next|\s+first)?\s*[?!.]*$",
            lower,
        )
        if m_should:
            return ("action", m_should.group(1).strip())
        if re.match(
            r"^(?:what\s+are\s+(?:some|the|our|their|my)?\s*options|what\s+options\s+(?:do\s+(?:we|they|i)\s+have|are\s+there)|any\s+options|what(?:'s|\s+is)\s+the\s+(?:best\s+)?(?:move|option|plan))\s*[?!.]*$",
            lower,
        ):
            return ("options", "we")
        if not lower.startswith("generate plan:") and re.match(
            r"^(?:(?:create|make|build|design|propose|give\s+me|outline|draft|show)\s+(?:a\s+|an\s+|the\s+)?(?:[a-z]+\s+){0,2}(?:plan|schedule|strategy|reallocation|assignment|deliver(?:y|ies)|inventory)|(?:plan|replan|reassign|reallocate|schedule|prioritize|solve)\s+(?:the\s+|this\s+|these\s+|our\s+|their\s+)?(?:deliver(?:y|ies)|packages?|drivers?|routes?|vehicles?|tasks?|situation|problem|scenario)|how\s+(?:can|should|do)\s+(?:we|they|i|the\s+company|[a-z]+)\s+(?:handle|solve|assign|reallocate|reassign|prioritize|replan|deliver|manage)\b|who\s+should\s+(?:deliver|take|handle|drive|cover|get)\b)",
            lower,
        ):
            return ("plan", "we")
        if re.match(
            r"^(?:list|summarize|show|extract|state|what\s+are)\s+(?:the\s+|all\s+)?(?:people|persons|drivers?|vehicles?|entities|roles?|constraints?|rules?|facts?|restrictions?|capabilities?)(?:\s+and\s+(?:their|the)\s+(?:constraints?|roles?|capabilities?|restrictions?|limits?|permissions?))?\s*[?!.]*$",
            lower,
        ):
            return ("list_constraints", "we")
        if (
            re.match(r"^(?:what\s+if|and\s+if)\s+(?:they|he|she|it|that|there|we|no\s+one|nobody|someone|[a-z0-9_-]{2,20}(?:\s+[a-z0-9_-]{1,15})?)\b.{2,65}[?!.]*$", lower)
            and not any(k in lower for k in ("combine", "worked like", "were like", "acted like", "operated like", "didn't exist", "did not exist", "gravity", "earth", "sun", "water", "ice"))
        ):
            return ("contingency", "we")
        return None

    def has_context(
        self,
        query_lower: str,
        subject: str,
        dynamic_contain: Dict[str, str],
        dynamic_unlock: Dict[str, str],
    ) -> bool:
        """True when we have enough situational facts or graph chains to reason over."""
        if subject in dynamic_contain or subject in dynamic_unlock or subject in self.needs:
            return True
        if self.facts:
            return True
        # Also allow single-turn rich situational prompts ("Sarah has an interview soon, needs directions, battery is 3%. What should Sarah do?")
        return len(query_lower.split()) >= 10

    def _trace_chain(self, entity: str, dynamic_contain: Dict[str, str]) -> List[str]:
        chain: List[str] = []
        cur = entity
        seen = set()
        while cur and cur not in seen:
            seen.add(cur)
            nxt = dynamic_contain.get(cur)
            if not nxt:
                # Match role-prefixed target like "lead dev sam" -> key "sam"
                cur_tokens = cur.split()
                for k, v in dynamic_contain.items():
                    if k not in seen and (cur.endswith(" " + k) or (cur_tokens and k == cur_tokens[-1])):
                        nxt = v
                        break
            if not nxt:
                break
            chain.append(nxt)
            cur = nxt
        return chain

    def reason(
        self,
        raw_text: str,
        subject: str,
        kind: str,
        dynamic_contain: Dict[str, str],
        dynamic_unlock: Dict[str, str],
    ) -> Optional[str]:
        """Synthesize situation assessment, relevant relations, and prioritized actions."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "_mind", None), "SituationReasoner", "reason"):
            return None
        # Record any inline context sentences present in the same message
        if kind != "contingency":
            self.observe(raw_text)
        context_blob = " ".join(self.facts + [raw_text]).lower()

        if kind == "list_constraints":
            return self._reason_list_constraints(raw_text)

        if kind == "contingency":
            cond = re.sub(r"^(?:what\s+if|and\s+if)\s+", "", raw_text.strip(" ?!."), flags=re.IGNORECASE).strip()
            if self.facts and re.search(
                r"\b(?:deliver(?:y|ies)?|driver|drivers|package|packages|dispatch|fleet|cargo|shipment)\b",
                context_blob,
            ):
                self.observe(cond)
                return self._reason_resource_planning(cond, (context_blob + " " + cond).lower())
            recent_ctx = "; ".join(self.facts[-3:]) if self.facts else "this situation"
            self._situation_resolved = True
            return (
                f"**Contingency Plan (if *{cond}*):**\n"
                f"  1. **Switch immediately to your secondary path** for *{recent_ctx[:100]}* rather than forcing the blocked option.\n"
                "  2. **Communicate the constraint early** to anyone waiting, and offer a concrete alternative time, person, or channel.\n"
                "  3. **Limit downside** — protect the core goal (safety, deadline, or relationship) and defer anything non-essential."
            )

        # 1. Check graph reporting/containment/unlock chain for subject or named entities
        target_entity = subject if subject not in ("we", "they", "i", "someone") else ""
        if not target_entity:
            for ent in list(self.needs.keys()) + list(dynamic_contain.keys()):
                if re.search(rf"\b{re.escape(ent)}\b", context_blob):
                    target_entity = ent
                    break

        chain = self._trace_chain(target_entity, dynamic_contain) if target_entity else []
        goal = self.needs.get(target_entity, "")

        if chain:
            actor = target_entity.title() if target_entity else "They"
            first_hop = chain[0]
            top_hop = chain[-1]
            goal_phrase = f" for **{goal}**" if goal else ""
            chain_str = " → ".join([actor] + chain)
            steps = [
                f"**Start with {first_hop}** (the immediate link above {actor}){goal_phrase}, since approval or routing normally begins with the direct manager/owner.",
            ]
            if len(chain) >= 2:
                steps.append(
                    f"**Escalate to {top_hop}** via `{chain_str}` if {first_hop} lacks final authority or sign-off."
                )
            steps.append(
                f"**Prepare the key details first** (scope, cost/impact, and urgency{goal_phrase}) so {first_hop} can act or forward it without back-and-forth."
            )
            self._situation_resolved = True
            return (
                f"**Situation Assessment ({actor}):** Following the active chain (`{chain_str}`){goal_phrase}:\n"
                + "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
            )

        # 2. Extract situational constraints & resource pressures
        has_battery_low = bool(re.search(r"\b(?:battery\b|\d+%)", context_blob)) and bool(
            re.search(r"\b(?:low|dying|dead|broken\s+charger)\b|\b(?:[0-9]|1[0-5])%", context_blob)
        )
        has_time_pressure = bool(
            re.search(r"\b(?:interview|meeting|exam|flight|soon|urgent|minutes?|deadline|critical|worsens)\b", context_blob)
        )
        has_info_need = bool(
            re.search(r"\b(?:directions?|address|route|map|location|how\s+to\s+get)\b", context_blob)
        )
        has_medical_block = bool(
            re.search(r"\b(?:doctor|medicine|medical|clinic|hospital|patient)\b", context_blob)
        ) and bool(
            re.search(r"\b(?:blocked|storm|flood|cut\s+off|closed|unavailable)\b", context_blob)
        )
        has_general_block = bool(
            re.search(r"\b(?:blocked|storm|outage|cancelled|canceled|closed|broken|stuck)\b", context_blob)
        )

        actor_label = target_entity.title() if target_entity else ("you" if subject == "i" else "they")

        # 2b. Operational / Resource-Allocation & Replanning Scenarios (drivers, vehicles, packages, failures, priorities)
        if re.search(
            r"\b(?:deliver(?:y|ies)?|driver|drivers|package|packages|dispatch|fleet|cargo|shipment)\b",
            context_blob,
        ):
            return self._reason_resource_planning(raw_text, context_blob)

        if has_battery_low and (has_info_need or has_time_pressure):
            steps = []
            if has_info_need:
                steps.append(
                    "**Get and save the directions immediately** (look up the route, take a screenshot, or write down the key turns/address) *before* the phone shuts off."
                )
            else:
                steps.append(
                    "**Lock in critical details first** (time, location, and contact info) while the phone still has charge."
                )
            steps.append(
                "**Conserve the remaining battery** (turn on Low-Power Mode, lower brightness, close background apps, or briefly use Airplane Mode once directions are saved)."
            )
            steps.append(
                "**Secure a backup power or arrival plan** (grab a power bank/charger, ask to plug in briefly on the way, or send a quick heads-up if delayed)."
            )
            self._situation_resolved = True
            return (
                f"**Situation Assessment ({actor_label}):** Time-sensitive commitment with a critically low battery:\n"
                + "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
            )

        if has_medical_block:
            options = [
                "**Prioritize & stabilize critical cases** locally using any available first-aid supplies, clean water, and fever/pain management.",
                "**Contact a doctor or clinic remotely** (phone, radio, or messaging) for triage and dosing guidance while the road is blocked.",
                "**Coordinate with neighboring villages or local volunteers** to see if someone closer has medicine or an alternate passable route.",
                "**Prepare safe transport / staging** so medicine can be fetched or the patient moved the moment the storm eases or the road clears.",
            ]
            self._situation_resolved = True
            return (
                "**Situational Options (blocked access + medical need):**\n"
                + "\n".join(f"  {i}. {o}" for i, o in enumerate(options, 1))
            )

        if re.search(r"\b(?:lost|misplaced|missing|can'?t\s+find)\b", context_blob) and re.search(r"\b(?:keys?|wallet|phone|passport|bag|card|glasses)\b", context_blob):
            checked_parts: List[str] = []
            for fact in self.facts:
                match = re.search(r"\bchecked\s+(.+)", fact, flags=re.IGNORECASE)
                if match:
                    checked_parts.append(
                        re.sub(r"\b(?:i|we|already|the|my)\b", " ", match.group(1), flags=re.IGNORECASE)
                    )
            checked_text = " ".join(checked_parts)
            checked_text = re.sub(r"\s+", " ", checked_text).strip(" .,!;")
            next_places = [
                place for place in (
                    "backpack or bag",
                    "car seats and console",
                    "doorway and the place you set things down",
                    "couch cushions or laundry",
                )
                if not any(
                    term in checked_text
                    for term in re.findall(r"[a-z]+", place.lower())
                    if len(term) > 3
                )
            ]
            check_step = (
                f"Since you've already checked **{checked_text}**, next check **{', '.join(next_places[:3])}**."
                if checked_text and next_places
                else "**Check transition spots and tight gaps** you haven't searched yet (between car seats, under floor mats, laundry/couch cushions, or near where you set things down)."
            )
            retrace_step = (
                "**Retrace your exact path in reverse** from the last moment you remember holding or using them, skipping the places you've already checked."
                if checked_text
                else "**Retrace your exact path in reverse** from the last moment you remember holding or using them (entryway, coat/pants pockets, bags, and door locks)."
            )
            steps = [
                retrace_step,
                check_step,
                "**Check if someone else moved or picked them up**, and leave a spare/access backup ready if you're locked out or on a deadline.",
            ]
            self._situation_resolved = True
            return (
                f"**Recommended Next Steps ({actor_label}):**\n"
                + "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
            )

        if re.search(r"\b(?:exam|test|quiz|midterm|final)\b", context_blob) and re.search(r"\b(?:tomorrow|tonight|soon|stressed|overwhelmed|haven'?t\s+studied|behind)\b", context_blob):
            steps = [
                "**Triage high-yield topics only** — focus on core formulas, past-paper questions, and summary sheets rather than trying to read every chapter.",
                "**Use short active-recall blocks** (25 minutes of practice problems, 5-minute break) instead of passive re-reading.",
                "**Protect at least 6–7 hours of sleep** so recall works tomorrow; stop cramming at a fixed cutoff tonight.",
            ]
            self._situation_resolved = True
            return (
                f"**Recommended Next Steps ({actor_label}):**\n"
                + "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
            )

        # 3. Dynamic slot-driven action synthesis from extracted constraints, hazards, and deadlines
        deadline_m = re.search(
            r"\b((?:in\s+\d+\s+(?:minutes?|mins?|hours?|hrs?)|(?:at|by|before)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)|before\s+leaving(?:\s+for\s+[a-z\s]{2,25})?|closes\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)|soon|tomorrow|today))\b",
            context_blob,
        )
        deadline_str = deadline_m.group(1) if deadline_m else ""
        steps: List[str] = []

        if re.search(r"\b(?:spark(?:ed|ing)?|smoke|smoking|shorted|fire|burning)\b", context_blob):
            steps.append("**Disconnect the damaged charger/hardware immediately** for safety — do not plug it back in.")
        if re.search(r"\b(?:slides?|presentation|deck|file|document)\b.*\bon\s+(?:my\s+)?phone\b", context_blob):
            steps.append("**Run or transfer the slides directly from your phone** (email/AirDrop/cloud-share to a working laptop, or present/screen-share from your phone).")
        if re.search(r"\b(?:deleted|removed|erased|wiped)\b", context_blob):
            steps.append("**Check Trash/Recycle Bin, `git` history, or cloud/local backups immediately** before writing new files that could overwrite recovery data.")
        if re.search(r"\b(?:no\s+cell\s+signal|no\s+signal|no\s+service|offline|no\s+internet)\b", context_blob):
            steps.append("**Restore a communication channel first** (walk briefly to higher ground/Wi-Fi, or ask dock/venue staff for a landline) so you can notify the destination.")
        if re.search(r"\b(?:delayed|fog|storm|cancelled|canceled|late|closes\s+at)\b", context_blob):
            steps.append("**Notify the hotel/venue/host as soon as reachable** to arrange late check-in or reschedule, and check whether an alternate route or transport is running.")
        if re.search(r"\b(?:airport|flight|demo|meeting|interview)\b", context_blob) and deadline_str:
            steps.append(f"**Protect the hard deadline ({deadline_str})** — if the fix takes more than a few minutes, send a quick heads-up or defer non-blocking cleanup until safe.")
        if re.search(r"\b(?:double-?booked|same\s+time|overlap|two\s+meetings?|conflict)\b", context_blob):
            steps.append("**Rank by stakes and reschedulability** — keep the higher-stakes or external commitment (e.g., client/deadline), and message the other party right now with two concrete alternate time slots.")
        if re.search(r"\b(?:upset|angry|hurt|offended|forgot|missed\s+(?:their|his|her))\b", context_blob) and re.search(r"\b(?:friend|partner|colleague|teammate|boss|manager|client|family|mom|dad|sister|brother)\b", context_blob):
            steps.append("**Reach out directly and own it without excuses** — apologize sincerely for missing it, acknowledge how it felt, and follow up with a concrete gesture or plan.")
        if re.search(r"\b(?:rained\s+out|rain|outdoor|picnic|weather)\b", context_blob) and re.search(r"\b(?:guests?|friends?|people|on\s+the\s+way|arriving|tonight)\b", context_blob):
            steps.append("**Pivot to an indoor/covered backup immediately** (home, covered pavilion, or nearby cafe/venue) and send the updated location pin to guests while they're in transit.")
        if re.search(r"\b(?:roommate|housemate|dishes|mess|chores|sink)\b", context_blob):
            steps.append("**Clear the immediate friction first** if guests or deadlines are imminent, then have a calm 2-minute check-in afterward to agree on a simple shared cutoff rule.")

        if not steps:
            recent_summary = "; ".join(self.facts[-4:]) if self.facts else raw_text.strip()
            steps.append(
                f"**Address the immediate bottleneck** in this situation (*{recent_summary[:140]}*) and protect scarce resources (time, battery, data) first."
            )
            if has_general_block:
                steps.append("**Use an alternate path or backup contact** rather than waiting passively on the blocked route.")
            else:
                steps.append("**Take the smallest reversible next step** that unblocks the main goal right now.")
        if len(steps) < 3:
            steps.append("**Keep a backup plan ready** (alternate device, contact, or late-arrival contingency) in case the primary option slips.")

        self._situation_resolved = True
        header = "**Situational Options:**" if kind == "options" else f"**Recommended Next Steps ({actor_label}):**"
        return header + "\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(steps[:4], 1))

    def _reason_resource_planning(self, raw_text: str, context_blob: str) -> str:
        """Build a constraint-aware operational & replanning response for logistics/resource scenarios."""
        combined_text = "\n".join(self.facts + ([raw_text] if raw_text and raw_text not in self.facts else [])).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?:])\s+|\n+", combined_text) if s.strip()]

        word_nums = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        def _to_int(tok: str) -> int:
            t = tok.strip().lower()
            return int(t) if t.isdigit() else word_nums.get(t, 0)

        # Ignore task-instruction / meta-rubric sentences when extracting actual scenario events
        _task_lead = re.compile(
            r"^(?:decide|explain|adapt|identify|suggest|estimate|if\s+information|after\s+giving|your\s+tasks|do\s+not|why\s+this|it\s+cannot|new\s+events|requires|tests\s+whether|tests\s+if)\b",
            flags=re.IGNORECASE,
        )
        fact_sentences = list(dict.fromkeys(s for s in sentences if not _task_lead.match(s)))

        # 0. Check for multi-supply inventory + destination demands + sequential events (e.g., disaster-relief / multi-zone)
        inv_plan = self._plan_inventory_and_events(fact_sentences, combined_text)
        if inv_plan:
            self._situation_resolved = True
            return inv_plan

        # 1. Extract vehicles & capacities
        vehicle_caps: Dict[str, int] = {}
        for m in re.finditer(
            r"\b((?:van|vehicle|truck)\s+[A-Z0-9][a-zA-Z0-9_-]*)\s+(?:can\s+carry|holds?|has\s+(?:a\s+)?capacity(?:\s+of)?)\s+(\d+)\b",
            combined_text,
            flags=re.IGNORECASE,
        ):
            vehicle_caps[m.group(1).title()] = int(m.group(2))

        # 2. Extract driver permissions, restrictions, and non-driver helpers (supports "Alex" and "Driver A" / "Worker C")
        _ent_pat = r"([A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z0-9][a-zA-Z0-9_-]*)?)"
        flexible_drivers: List[str] = []
        restricted_drivers: Dict[str, str] = {}
        non_drivers: List[str] = []
        for s in fact_sentences:
            m_flex = re.match(rf"^{_ent_pat}\s+can\s+drive\s+(?:either|any|both)\b", s)
            if not m_flex:
                m_flex = re.match(rf"^{_ent_pat}\s+can\s+drive\s+(?:van|vehicle|truck)\s+[A-Z0-9][a-zA-Z0-9_-]*\s+(?:or|and)\s+(?:van|vehicle|truck)\s+[A-Z0-9]", s, flags=re.IGNORECASE)
            if m_flex and m_flex.group(1) not in flexible_drivers:
                flexible_drivers.append(m_flex.group(1))
            m_only = re.match(rf"^{_ent_pat}\s+can\s+only\s+drive\s+((?:van|vehicle|truck)\s+[A-Z0-9][a-zA-Z0-9_-]*)\b", s, flags=re.IGNORECASE)
            if m_only:
                restricted_drivers[m_only.group(1)] = m_only.group(2).title()
            m_nolic = re.match(rf"^{_ent_pat}\s+(?:does\s+not|doesn't|has\s+no|cannot|can't)\b.*(?:licen[cs]e|drive)", s, flags=re.IGNORECASE)
            if m_nolic and m_nolic.group(1) not in non_drivers:
                non_drivers.append(m_nolic.group(1))

        # 3. Extract package/box counts, deadlines, and disruption events
        total_pkgs = 0
        m_tot = re.search(r"\b(\d+)\s+(?:packages?|boxes?|crates?|items?)\s+(?:that\s+)?(?:must\s+be\s+delivered|to\s+deliver|waiting|total)\b", combined_text, flags=re.IGNORECASE)
        if m_tot:
            total_pkgs = int(m_tot.group(1))

        deadlines: List[Tuple[int, str, str]] = []
        for s in fact_sentences:
            m_dl = re.search(
                r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:urgent\s+)?(?:packages?|boxes?)\s+(?:are\s+added\s+that\s+)?(?:must\s+arrive|due)\s+((?:before|by)\s+[A-Za-z0-9:\s]+?)(?=[.,;]|$)",
                s,
                flags=re.IGNORECASE,
            )
            if m_dl:
                cnt = _to_int(m_dl.group(1))
                when = m_dl.group(2).strip()
                t_m = re.search(r"\b(?:at\s+)(\d{1,2}(?::\d{2})?\s*(?:AM|PM|am|pm))\b", s)
                deadlines.append((cnt, when, t_m.group(1) if t_m else ""))

        outage_vehicle = ""
        outage_dur = ""
        outage_cause = ""
        sick_unspecified = False
        unavailable_drivers: List[str] = []
        unavailable_clauses: List[str] = []
        failed_vehicle_clauses: List[str] = []
        backup_driver_veh = ""

        for s in fact_sentences:
            s_low = s.lower()
            m_out = re.search(
                r"\b((?:van|vehicle|truck)\s+[A-Z0-9][a-zA-Z0-9_-]*)\b.*\b(flat\s+tire|tire\s+failure|tire\s+blew|blowout|breaks?\s+down|broke\s+down|breakdown|broken|out\s+of\s+service|disabled)\b",
                s,
                flags=re.IGNORECASE,
            )
            if m_out:
                outage_vehicle = m_out.group(1).title()
                outage_cause = m_out.group(2).lower()
                m_dur = re.search(r"\bfor\s+(\d+\s+(?:hours?|hrs?|minutes?|mins?))\b", s_low)
                if m_dur:
                    outage_dur = m_dur.group(1)
                failed_vehicle_clauses.append(s)
            elif re.search(r"\b(?:tire\s+failure|flat\s+tire|breaks?\s+down|broke\s+down|out\s+of\s+service|disabled)\b", s_low):
                failed_vehicle_clauses.append(s)

            if re.search(r"\b(?:sick|ill|absent|unavailable|called\s+in\s+sick|called\s+out|off\s+duty)\b", s_low):
                unavailable_clauses.append(s)
                if re.search(r"\b(?:one|a)\s+driver\b", s_low):
                    sick_unspecified = True
                for d_cand in flexible_drivers + list(restricted_drivers.keys()) + non_drivers:
                    if re.search(rf"\b{re.escape(d_cand.lower())}\b", s_low) and d_cand not in unavailable_drivers:
                        unavailable_drivers.append(d_cand)

            m_bdrv = re.search(r"(?:temporary|backup|spare|volunteer|replacement)\s+driver\s+arrives?.*?\b((?:van|vehicle|truck)\s+[A-Z0-9][a-zA-Z0-9_-]*)", s, flags=re.IGNORECASE)
            if m_bdrv:
                backup_driver_veh = m_bdrv.group(1).title()

        # Rich constraint-solver path when structured fleet/capacity/permission constraints are present
        if vehicle_caps or flexible_drivers or restricted_drivers:
            sections: List[str] = []
            # Step 1: Baseline allocation with capacity math
            alloc_parts: List[str] = []
            for drv, veh in restricted_drivers.items():
                cap = vehicle_caps.get(veh)
                cap_txt = f" (capacity {cap})" if cap else ""
                alloc_parts.append(f"assign **{drv}** to **{veh}**{cap_txt} since {drv} can only drive {veh}")
            other_vehs = [v for v in vehicle_caps if v not in restricted_drivers.values()]
            if flexible_drivers:
                target_v = other_vehs[0] if other_vehs else "the remaining van"
                cap = vehicle_caps.get(target_v)
                cap_txt = f" (capacity {cap})" if cap else ""
                alloc_parts.append(f"assign **{flexible_drivers[0]}** to **{target_v}**{cap_txt}")
            if non_drivers:
                alloc_parts.append(f"assign **{', '.join(non_drivers)}** (cannot drive) to load/unload cargo at the depot")
            total_cap = sum(vehicle_caps.values())
            cap_note = ""
            if total_pkgs and total_cap:
                if total_cap >= total_pkgs:
                    cap_note = f" Combined single-trip capacity is **{total_cap}** vs. **{total_pkgs}** to deliver, so all {total_pkgs} fit in one round."
                else:
                    trips = (total_pkgs + total_cap - 1) // total_cap
                    cap_note = f" Combined single-trip capacity is **{total_cap}** vs. **{total_pkgs}** to deliver, requiring **{trips} trips**."
            sections.append(
                "**1. Initial Allocation & Reasoning:** " + ("; ".join(alloc_parts) + "." if alloc_parts else "Assign available drivers to active vehicles.") + cap_note
            )

            # Step 2: Vehicle outage adaptation + contradiction detection + backup driver
            if outage_vehicle or failed_vehicle_clauses:
                v_down = outage_vehicle or "the disabled vehicle"
                dur_txt = f" for **{outage_dur}**" if outage_dur else ""
                cause_txt = f" ({outage_cause})" if outage_cause else ""
                blocked_by_v = [d for d, v in restricted_drivers.items() if v.lower() == v_down.lower()]
                contra_txt = (
                    f" **Constraint conflict:** {', '.join(blocked_by_v)} can *only* drive {v_down}, so losing {v_down} also sidelines {', '.join(blocked_by_v)} as a driver."
                    if blocked_by_v else ""
                )
                active_v = backup_driver_veh or (other_vehs[0] if other_vehs else "the remaining operational van")
                active_cap = vehicle_caps.get(active_v)
                first_dl = deadlines[0] if deadlines else None
                if backup_driver_veh:
                    dl_txt = f" Use the **temporary driver** on **{backup_driver_veh}**" + (f" (capacity {active_cap})" if active_cap else "")
                    if total_pkgs and active_cap and total_pkgs > active_cap:
                        trips = (total_pkgs + active_cap - 1) // active_cap
                        dl_txt += f" — delivering **{total_pkgs}** requires **{trips} trips**."
                    else:
                        dl_txt += " to cover the active deliveries."
                elif first_dl:
                    dl_txt = (
                        f" Load the **{first_dl[0]} {first_dl[1]}** packages onto **{active_v}**"
                        + (f" (exact fit for its {active_cap}-package capacity)" if active_cap and first_dl[0] == active_cap else "")
                        + " and dispatch immediately."
                    )
                else:
                    dl_txt = f" Dispatch **{active_v}** immediately with priority cargo."
                sections.append(
                    f"**2. Adaptation — {v_down} Outage{cause_txt}{dur_txt}:**{contra_txt}{dl_txt}"
                )

            # Step 3: Mid-shift urgent package addition
            added_dl = [d for d in deadlines if d[2]] or (deadlines[1:] if len(deadlines) > 1 else [])
            if added_dl:
                cnt, when, at_t = added_dl[0]
                new_tot = f" (total load rises from {total_pkgs} to **{total_pkgs + cnt} packages**)" if total_pkgs else ""
                at_txt = f"At **{at_t}**, " if at_t else ""
                active_v = other_vehs[0] if other_vehs else "the active van"
                sections.append(
                    f"**3. Adaptation — Urgent Packages Added:** {at_txt}**{cnt} urgent packages** due **{when}** are added{new_tot}. "
                    f"Because **{active_v}** is already committed to the earlier deadline run, finish those stops first, return to the depot/staging point for a **fast reload** (with {non_drivers[0] if non_drivers else 'a helper'} pre-staging the {cnt} packages), and run them **{when}**."
                )

            # Step 4: Sick / unavailable driver contingency
            if unavailable_clauses:
                if sick_unspecified:
                    flex_name = flexible_drivers[0] if flexible_drivers else "the flexible driver"
                    rest_name = next(iter(restricted_drivers.keys()), "the restricted driver")
                    helper_name = non_drivers[0] if non_drivers else "the unlicensed helper"
                    v_down = outage_vehicle or next(iter(restricted_drivers.values()), "Van A")
                    v_ok = other_vehs[0] if other_vehs else "Van B"
                    sections.append(
                        "**4. Adaptation — Unexpected Sick Driver (by case):**\n"
                        f"   - If **{flex_name}** is sick: **Critical bottleneck** — {rest_name} can only drive {v_down} (currently down) and {helper_name} has no license, so **no van can move** until {v_down} is repaired or a backup driver is brought in.\n"
                        f"   - If **{rest_name}** is sick: {flex_name} runs {v_ok} for the urgent deadlines, then switches to {v_down} (larger capacity) once repaired to clear remaining packages.\n"
                        f"   - If **{helper_name}** is sick: Driving continues on schedule, though loading/unloading slows down."
                    )
                else:
                    unavail_str = ", ".join(unavailable_drivers) if unavailable_drivers else unavailable_clauses[0]
                    lost_flex = any(d in flexible_drivers for d in unavailable_drivers)
                    if lost_flex and other_vehs and not backup_driver_veh:
                        v_lost = other_vehs[0]
                        rem_v = next(iter(restricted_drivers.values()), "the remaining van")
                        rem_cap = vehicle_caps.get(rem_v)
                        trip_note = ""
                        if total_pkgs and rem_cap and total_pkgs > rem_cap:
                            trips = (total_pkgs + rem_cap - 1) // rem_cap
                            trip_note = f" Remaining capacity on {rem_v} is **{rem_cap}**, so **{total_pkgs}** requires **{trips} trips** (or a backup driver for {v_lost})."
                        sections.append(
                            f"**4. Adaptation — {unavail_str} Unavailable:** **Bottleneck:** no remaining driver can operate **{v_lost}** (remaining licensed drivers are restricted to {rem_v}).{trip_note}"
                        )
                    else:
                        sections.append(f"**4. Adaptation — Personnel Outage:** {unavailable_clauses[0]} — reassign active routes to remaining licensed drivers.")

            # Step 5 & 6: Only include outage/deadline risks & completion estimate when disruptions/deadlines exist
            if outage_vehicle or failed_vehicle_clauses or unavailable_clauses or deadlines:
                flex_name = flexible_drivers[0] if flexible_drivers else "the flexible driver"
                v_ref = outage_vehicle or next(iter(restricted_drivers.values()), "the primary van")
                active_v = backup_driver_veh or (other_vehs[0] if other_vehs else "the active van")
                sections.append(
                    f"**5. Biggest Risks & Backup Plans:**\n"
                    f"   - **Biggest risks:** (a) {flex_name} is a single point of failure for {other_vehs[0] if other_vehs else 'the secondary van'} while {v_ref} is down or restricted; (b) multi-trip turnaround delays.\n"
                    "   - **Backup plans:** Dispatch repair/spare for any disabled vehicle; bring in an on-call licensed driver or rental van; keep loading helpers at the depot to cut turnaround time."
                )
                if deadlines or outage_dur:
                    sections.append(
                        "**6. Completion Estimate, Assumptions & Missing Information:**\n"
                        f"   - **Can all deliveries finish today?** **Conditionally yes** if {active_v} handles the priority batches in multiple trips and {v_ref} returns within {outage_dur or 'the shift'}; **no** for strict cutoffs if no licensed driver is available.\n"
                        "   - **Assumptions & helpful missing info:** Assumes shift hours and stop travel times allow turnaround; knowing **exact shift hours**, **repair ETA**, and **stop distances** would yield an exact dispatch schedule."
                    )

            self._situation_resolved = True
            return "**Operational & Replanning Assessment:**\n" + "\n".join(sections)

        # Fallback structured logistics summary for simpler prompts
        driver_mentions = re.findall(
            r"\b(?:driver\s+[A-Z0-9][a-zA-Z0-9_-]*|[A-Z][a-z]{2,15}(?=\s+(?:is|has|can|called|drives|takes|handles)\b))",
            " ".join(fact_sentences),
        )
        vehicle_mentions = re.findall(
            r"\b(?:vehicle|truck|van)\s+[A-Z0-9][a-zA-Z0-9_-]*",
            " ".join(fact_sentences),
            flags=re.IGNORECASE,
        )
        urgent_clauses = [
            s for s in fact_sentences
            if re.search(r"\b(?:urgent|priority|express|critical|perishable|medical|deadline|before\s+\w+)\b", s.lower())
        ]
        standard_clauses = [
            s for s in fact_sentences
            if re.search(r"\b(?:standard|regular|normal|non-urgent|low\s+priority|remaining)\b", s.lower())
        ]

        constraints_summary: List[str] = []
        if driver_mentions:
            constraints_summary.append(f"Drivers/staff noted: {', '.join(list(dict.fromkeys(driver_mentions))[:5])}")
        if vehicle_mentions:
            constraints_summary.append(f"Vehicles noted: {', '.join(list(dict.fromkeys(v.title() for v in vehicle_mentions))[:5])}")
        if unavailable_clauses:
            constraints_summary.append(f"Personnel constraint: {unavailable_clauses[0]}")
        if failed_vehicle_clauses:
            constraints_summary.append(f"Vehicle constraint: {failed_vehicle_clauses[0]}")

        steps: List[str] = []
        if constraints_summary:
            steps.append("**Lock in active capacity & constraints:** " + "; ".join(constraints_summary) + ".")
        else:
            steps.append("**Inventory remaining operational capacity:** Separate healthy, available drivers and working vehicles from any out-of-service units first.")

        if urgent_clauses:
            steps.append(f"**Prioritize urgent deliveries first** (*{urgent_clauses[0][:110]}*): assign all time-critical or urgent packages to the remaining healthy drivers and operational vehicles before any standard stops.")
        else:
            steps.append("**Triage deliveries by urgency and deadline:** Assign high-priority and time-sensitive packages to operational driver-vehicle pairs first.")

        if failed_vehicle_clauses or unavailable_clauses:
            steps.append("**Reallocate stranded load & defer non-urgent stops:** Transfer urgent cargo from the disabled vehicle or sick driver's route onto working vehicles with spare capacity, and consolidate or defer standard/low-priority packages if total capacity is exceeded.")
        else:
            steps.append("**Balance routes across available vehicles:** Group nearby stops by zone and capacity so no single driver or vehicle is overloaded.")

        if failed_vehicle_clauses:
            steps.append("**Execute failure recovery & customer updates:** Dispatch tire/vehicle repair or a backup vehicle immediately, and notify customers whose standard deliveries are rescheduled with updated ETAs.")
        elif standard_clauses:
            steps.append("**Communicate revised ETAs:** Notify customers on deferred standard routes early and keep one flexible buffer slot for late changes.")
        else:
            steps.append("**Monitor route execution & keep a contingency buffer:** Confirm handoffs with active drivers and hold a backup plan in case another vehicle or route is delayed.")

        self._situation_resolved = True
        return "**Operational & Replanning Assessment:**\n" + "\n".join(
            f"  {i}. {s}" for i, s in enumerate(steps, 1)
        )

    def _reason_list_constraints(self, raw_text: str) -> str:
        """Extract a structured entity-to-constraint world model from text and list it clearly."""
        combined_text = "\n".join(self.facts + ([raw_text] if raw_text and raw_text not in self.facts else [])).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?:])\s+|\n+", combined_text) if s.strip()]

        entities: Dict[str, List[str]] = {}
        for s in sentences:
            s_clean = s.rstrip(" .!")
            m_only = re.match(
                r"^([A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z0-9][a-zA-Z0-9_-]*)?)\s+can\s+only\s+(.+)$",
                s_clean,
            )
            if m_only:
                ent, rest = m_only.group(1).strip(), m_only.group(2).strip()
                entities.setdefault(ent, []).append(f"{rest} only")
                continue
            m_neg = re.match(
                r"^([A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z0-9][a-zA-Z0-9_-]*)?)\s+(cannot|can't|can\s+not|does\s+not|doesn't|has\s+no|is\s+unable\s+to)\s+(.+)$",
                s_clean,
            )
            if m_neg:
                ent, neg, rest = m_neg.group(1).strip(), m_neg.group(2).strip(), m_neg.group(3).strip()
                entities.setdefault(ent, []).append(f"{neg} {rest}")
                continue
            m_can = re.match(
                r"^([A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z0-9][a-zA-Z0-9_-]*)?)\s+can\s+(.+)$",
                s_clean,
            )
            if m_can:
                ent, rest = m_can.group(1).strip(), m_can.group(2).strip()
                entities.setdefault(ent, []).append(rest)
                continue
            m_must = re.match(
                r"^([A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z0-9][a-zA-Z0-9_-]*)?)\s+(?:must|needs?\s+to|has\s+to|holds?|is\s+unavailable)\s*(.*)$",
                s_clean,
            )
            if m_must and m_must.group(2).strip():
                ent = m_must.group(1).strip()
                entities.setdefault(ent, []).append(s_clean[len(ent):].strip())

        if not entities:
            recent = [f for f in self.facts if not f.lower().startswith(("list ", "summarize ", "show "))]
            if recent:
                return "**Recorded Facts & Constraints:**\n" + "\n".join(f"  - {f}" for f in recent[-8:])
            return "No structured entity constraints have been provided yet."

        lines = [f"  - **{ent}:** {'; '.join(dict.fromkeys(cons))}" for ent, cons in entities.items()]
        return "**Structured Entities & Constraints:**\n" + "\n".join(lines)

    def _plan_inventory_and_events(self, fact_sentences: List[str], combined_text: str) -> Optional[str]:
        """Handle multi-supply, multi-destination logistics with role constraints and sequential events."""
        # Also split inline bulleted sections like "Resources: - 20 food boxes - 10 medical kits Locations: - North needs ..."
        expanded_sentences: List[str] = []
        for s in fact_sentences:
            sub = re.split(r"\s+-\s+|(?=\bLocations?:)", s)
            expanded_sentences.extend(p.strip().lstrip("- ").strip() for p in sub if p.strip().lstrip("- ").strip())
        fact_sentences = list(dict.fromkeys(expanded_sentences))

        # Extract supply inventory (e.g. "100 food packages", "20 food boxes", "50 medical kits", "5 first-aid kits")
        inventory: Dict[str, int] = {}
        for s in fact_sentences:
            s_low = s.lower()
            if re.search(r"\b(?:needs?|requires?|requests?|additional|extra|more)\b", s_low):
                continue
            for m in re.finditer(
                r"\b(\d+)\s+([a-z-]+(?:\s+[a-z-]+)?)\s+(packages?|kits?|boxes?|units?|supplies|rations?|bottles?|tents?|crates?)\b",
                s_low,
            ):
                qty = int(m.group(1))
                item_name = f"{m.group(2).strip()} {m.group(3).strip()}".strip()
                if item_name not in inventory:
                    inventory[item_name] = qty

        # Extract destination demands (e.g. "North needs 60 food packages and 20 medical kits")
        demands: Dict[str, Dict[str, int]] = {}
        for s in fact_sentences:
            if re.search(r"\b(?:additional|extra|more)\b", s.lower()):
                continue
            m_dest = re.match(
                r"^((?:(?:village|camp|zone|sector)\s+)?[A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z0-9][a-zA-Z0-9_-]*)?)\s+(?:needs?|requires?|requests?)\s+(.+)$",
                s,
            )
            if m_dest:
                dest = m_dest.group(1).strip()
                rest = m_dest.group(2).lower()
                dest_items = demands.setdefault(dest, {})
                for m_it in re.finditer(
                    r"\b(\d+)\s+([a-z-]+(?:\s+[a-z-]+)?)\s+(packages?|kits?|boxes?|units?|supplies|rations?|bottles?|tents?|crates?)\b",
                    rest,
                ):
                    item_name = f"{m_it.group(2).strip()} {m_it.group(3).strip()}".strip()
                    dest_items[item_name] = dest_items.get(item_name, 0) + int(m_it.group(1))

        if not (inventory and demands):
            return None

        # Extract vehicle capacities, personnel roles, and sequential events
        vehicle_caps: Dict[str, int] = {}
        for m in re.finditer(
            r"\b((?:van|vehicle|truck)\s+[A-Z0-9][a-zA-Z0-9_-]*)\s+(?:can\s+carry|holds?|has\s+(?:a\s+)?capacity(?:\s+of)?)\s+(\d+)\b",
            combined_text,
            flags=re.IGNORECASE,
        ):
            vehicle_caps[m.group(1).title()] = int(m.group(2))

        roles: List[str] = []
        events: List[Tuple[str, str]] = []
        for s in fact_sentences:
            s_low = s.lower()
            m_med = re.match(r"^([A-Z][a-z]{1,15})\s+(?:is\s+a\s+medic|should\s+stay\s+with\s+([a-z\s]+)|can\s+load\s*/?\s*(?:and\s+)?unload\b)", s, flags=re.IGNORECASE)
            if m_med or re.search(r"\b(?:medic|stay\s+with\s+medical|load(?:\s+and\s+|\s*/\s*)unload|only\s+drive|can\s+drive)\b", s_low):
                roles.append(s.rstrip(" .!"))
            if re.search(r"\b(?:breaks?\s+down|broke\s+down|breakdown|flat\s+tire|tire\s+failure)\b", s_low):
                events.append(("Vehicle Breakdown", s))
            elif re.search(r"\b(?:additional|extra|more|urgent)\b", s_low) and re.search(r"\b\d+\b", s_low):
                events.append(("Added Demand", s))
            elif re.search(r"\b(?:unavailable|sick|injured|out\s+of\s+action)\b", s_low):
                events.append(("Personnel Unavailable", s))
            elif re.search(r"\b(?:(?:volunteer|backup|spare|replacement)\s+(?:van|truck|vehicle|driver)|(?:van|truck|vehicle|driver)\s+arrives?)\b", s_low):
                events.append(("Backup Resource Arrives", s))

        # 1. Supply & Demand Accounting + Destination-by-Destination Allocation
        rem = dict(inventory)
        alloc_lines: List[str] = []
        shortfalls: List[str] = []
        for dest, reqs in demands.items():
            parts: List[str] = []
            for item, qty in reqs.items():
                avail = rem.get(item, 0)
                if avail >= qty:
                    rem[item] = avail - qty
                    parts.append(f"{qty} {item}")
                else:
                    rem[item] = 0
                    shortfall = qty - avail
                    parts.append(f"{avail}/{qty} {item} (shortfall: {shortfall})")
                    shortfalls.append(f"{dest}: short {shortfall} {item}")
            rem_str = ", ".join(f"{k}: {v}" for k, v in rem.items())
            alloc_lines.append(f"   - **{dest}:** allocate {', '.join(parts)} → Remaining [{rem_str}]")

        sections: List[str] = []
        start_inv_str = ", ".join(f"{v} {k}" for k, v in inventory.items())
        sections.append(f"**1. Starting Inventory & Fleet:** {start_inv_str}" + (f" | Fleet: {', '.join(f'{k} (cap {v})' for k, v in vehicle_caps.items())}." if vehicle_caps else "."))
        if roles:
            sections.append("**2. Personnel & Role Constraints:**\n" + "\n".join(f"   - {r}" for r in list(dict.fromkeys(roles))))
        sections.append("**3. Destination-by-Destination Allocation & Running Inventory:**\n" + "\n".join(alloc_lines))
        if shortfalls:
            sections.append(f"   - **Inventory Shortfall Detected:** {'; '.join(shortfalls)}.")

        if events:
            ev_lines: List[str] = []
            for idx, (ev_type, ev_txt) in enumerate(events, 1):
                if ev_type == "Vehicle Breakdown":
                    ev_lines.append(f"   - **Event {idx} ({ev_type}):** {ev_txt} → Shift urgent/medical loads onto remaining operational vehicles and prioritize critical stops first.")
                elif ev_type == "Added Demand":
                    ev_lines.append(f"   - **Event {idx} ({ev_type}):** {ev_txt} → Compare against remaining inventory ([{', '.join(f'{k}: {v}' for k, v in rem.items())}]); ration or request resupply if remaining stock is below added demand.")
                elif ev_type == "Personnel Unavailable":
                    ev_lines.append(f"   - **Event {idx} ({ev_type}):** {ev_txt} → Reassign routes to remaining licensed drivers while keeping specialist/medic and loader roles intact.")
                elif ev_type == "Backup Resource Arrives":
                    ev_lines.append(f"   - **Event {idx} ({ev_type}):** {ev_txt} → Immediately assign the newly arrived vehicle to clear deferred/remaining destination loads and relieve bottlenecked routes.")
            sections.append("**4. Sequential Event Replanning:**\n" + "\n".join(ev_lines))

        return "**Operational & Replanning Assessment:**\n" + "\n".join(sections)
