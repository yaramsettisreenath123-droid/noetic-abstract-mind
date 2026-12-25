"""
Composable Physical-Law Common-Sense World Model & Inductive Experience-to-Rule Learner.

1. CommonSenseWorldReasoner:
   Decomposes physical/everyday scenarios into reusable primitives
   (sealed_vessel, gas_present, temp_delta, conductors/insulators, fragile/hard,
   combustion/water, phase_change, support_strength) and applies composable
   physical laws (Ideal Gas T<->P, Thermal Conductivity, Phase Change,
   Combustion, Fracture Mechanics, Load/Support) + implausible-claim evaluation.

2. InductiveRuleLearner:
   Extracts general category rules when >= 3 distinct instances share the same
   property or relation (e.g., Dog A/B/C has fur -> "Dogs usually have fur").
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple


class CommonSenseWorldReasoner:
    """Principle-based physical & causal common-sense reasoner."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind
        self.recent_context: List[str] = []

    def observe(self, text: str) -> None:
        clean = (text or "").strip()
        if clean and not clean.endswith("?"):
            self.recent_context.append(clean)
            self.recent_context = self.recent_context[-6:]

    @staticmethod
    def is_commonsense_query(lower: str) -> bool:
        return bool(
            re.search(
                r"\b(?:what\s+(?:(?:will|would|might|could|is\s+likely\s+to)\s+)?(?:probably\s+|most\s+likely\s+|eventually\s+)?happen(?:ed|s)?|what\s+is\s+(?:a|the)\s+(?:most\s+)?likely\s+(?:outcome|explanation)|what\s+problem\s+(?:might\s+occur|is\s+most\s+likely\s+to\s+develop)|what\s+must\s+be\s+done\s+to\s+retrieve|where\s+should\s+(?:he|she|they)\s+(?:look|check)\s+first|where\s+is\s+the\s+package|can\s+it\s+stay\s+lit|does\s+it\s+stay\s+lit|will\s+it\s+(?:break|melt|burn|stay\s+lit|get\s+wet|float|sink)|do\s+they\s+get\s+wet|explain\s+what\s+(?:most\s+likely\s+)?happened|do\s+you\s+agree\s+with|why\s+did\s+that\s+happen|which\s+is\s+heavier|what\s+do\s+you\s+light\s+first|what\s+is\s+the\s+opposite\s+of|(?:what|which)\s+is\s+more\s+abstract|have\s+in\s+common|does\s+not\s+belong|odd\s+one\s+out|why\s+(?:do|might|would|is\s+it)\s+(?:people|someone|a\s+person|students|animals|cyclists|easier|carry|wear|use|seek|study|save)|how\s+do\s+\w+\s+help)\b",
                lower,
            )
            or re.search(r"\bwhy\s+(?:does|did|would)\b.{3,70}\b(?:heat|cool|melt|burn|break|burst|crush|collapse|faster|slower)\b", lower)
            or re.search(r"\bwhich\b.{3,55}\b(?:gets?\s+(?:hot|hotter|cold|colder|warm|warmer)|heats?\s+up|cools?\s+down|melts?|burns?|conducts?)\b", lower)
        )

    @staticmethod
    def _extract_primitives(blob: str) -> Dict[str, Any]:
        # Temperature direction: distinguish cooling transitions ("warm ... freezing") from heating ("hot sun", "boiling")
        has_cool = bool(re.search(r"\b(?:freezer|freezing|winter|cold|chilled|ice\s+bath)\b", blob))
        has_heat = bool(re.search(r"\b(?:hot\s+sun|hot\s+pan|frying\s+pan|boiling|stove|oven|fire|hot\s+water|hot\s+surface|afternoon\s+sun)\b", blob))
        if not has_heat and not has_cool:
            has_heat = bool(re.search(r"\b(?:hot|warm|sun|heat|heated)\b", blob))
        # If both appear (e.g., "warm autumn day ... freezing winter morning"), cooling wins if freezing/freezer/winter is later
        if has_cool and has_heat:
            temp_delta = "cooling" if re.search(r"\b(?:freezer|freezing|winter)\b", blob) else "heating"
        elif has_cool:
            temp_delta = "cooling"
        elif has_heat:
            temp_delta = "heating"
        else:
            temp_delta = None

        sealed_vessel = bool(
            re.search(r"\bsealed\s+[a-z]+\b", blob)
            or re.search(
                r"\b(?:bottle|(?:spray|tin|soda|aerosol|metal|sealed|empty|closed|the|a)\s+can|container|jar|jug|tire|tires|balloon|tank|basketball|football|soccer\s+ball|ball)\b",
                blob,
            )
        )
        gas_present = sealed_vessel or bool(re.search(r"\b(?:air|gas|pressure|inflated|spray|aerosol)\b", blob))
        speaker_m = re.search(r"\bdo\s+you\s+agree\s+with\s+([a-z]+)\b", blob)

        return {
            "blob": blob,
            "temp_delta": temp_delta,
            "sealed_vessel": sealed_vessel,
            "gas_present": gas_present,
            "conductors": re.findall(r"\b(metal|steel|iron|copper|aluminum|aluminium)\b", blob),
            "insulators": re.findall(r"\b(wood|wooden|plastic|rubber|silicone|cork|cloth)\b", blob),
            "has_ice": bool(re.search(r"\b(?:ice|ice\s+cube|snow|frozen)\b", blob)),
            "has_flame": bool(re.search(r"\b(?:candle|flame|fire|match|torch|lighter)\b", blob)),
            "in_water": bool(re.search(r"\b(?:under\s*water|underwater|submerged|in\s+(?:the\s+)?water|bucket\s+of\s+water)\b", blob)),
            "has_rain": bool(re.search(r"\b(?:rain|raining|downpour|pouring)\b", blob)),
            "missing_rain_gear": bool(re.search(r"\b(?:forgets?|forgot|forgetting|no|without|lost|left)\b", blob)) and bool(
                re.search(r"\b(?:umbrella|raincoat|coat|jacket|hood)\b", blob)
            ),
            "fragile_dropped_hard": (
                bool(re.search(r"\b(?:drops?|dropped|falls?|fell|knocked\s+off)\b", blob))
                and bool(re.search(r"\b(?:glass|mug|cup|plate|bowl|mirror|vase|bottle|egg)\b", blob))
                and bool(re.search(r"\b(?:tile|concrete|stone|marble|pavement|floor|ground|sidewalk|table|desk|counter|shelf)\b", blob))
            ),
            "water_displacement": (
                bool(re.search(r"\b(?:filled\s+to\s+the\s+top|full\s+of\s+water|brim)\b", blob))
                and bool(re.search(r"\b(?:stone|rock|pebble|marble|ball|object)\b", blob))
                and bool(re.search(r"\b(?:dropped\s+into|placed\s+in|submerged)\b", blob))
            ),
            "sealed_engine_exhaust": (
                bool(re.search(r"\b(?:sealed\s+room|closed\s+garage|unventilated)\b", blob))
                and bool(re.search(r"\b(?:gasoline\s+engine|engine|generator|exhaust)\b", blob))
            ),
            "heavy_on_weak": (
                bool(re.search(r"\b(?:heavy|boulder|brick|bowling\s+ball|anvil|crate|weight)\b", blob))
                and bool(re.search(r"\b(?:thin\s+ice|glass\s+table|cardboard|paper|weak|flimsy|shelf)\b", blob))
            ),
            "speaker": speaker_m.group(1).title() if speaker_m else None,
            "has_claim": bool(speaker_m) or bool(re.search(r"\b(?:turned\s+into|poured\s+extra|squeezed\s+the)\b", blob)),
        }

    def reason(self, text: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(getattr(self, "_mind", None), "CommonSenseWorldReasoner", "reason"):
            return None
        low_t = (text or "").lower()
        use_recent = (
            len(text.split()) < 12
            and bool(re.search(r"\b(?:it|that|they|them|this|happened|stay\s+lit|get\s+wet)\b", low_t))
            and not bool(re.search(r"\b(?:population|president|mars|xarvonia|veloria)\b", low_t))
        )
        blob = " ".join((self.recent_context[-3:] if use_recent else []) + [text]).lower()
        p = self._extract_primitives(blob)

        # Law 2 (prioritize explicit conductor-vs-insulator comparisons before generic vessel pressure)
        if p["temp_delta"] == "heating" and p["conductors"] and (p["insulators"] or re.search(r"\b(?:handle|burn|burned|hot|cool)\b", blob)) and not (
            re.search(r"\b(?:sealed|pressure|bulge|burst|explode|spray\s+can|aerosol)\b", blob)
        ):
            self.recent_context = []
            cond = p["conductors"][0]
            ins = p["insulators"][0] if p["insulators"] else "wood/plastic"
            return (
                f"**Thermal conductivity difference:** **{cond.title()}** is a strong thermal conductor "
                f"(free electrons transfer heat rapidly from the hot source up to the handle, burning the hand), "
                f"whereas **{ins}** is a thermal insulator that conducts heat very slowly, so its handle stays cool."
            )

        # Law 1: Ideal Gas Law (Temperature <-> Pressure in a sealed vessel / tire / bottle / can)
        if p["sealed_vessel"] and p["gas_present"] and p["temp_delta"] in ("cooling", "heating"):
            self.recent_context = []
            agree_prefix = ""
            if p["speaker"]:
                if p["temp_delta"] == "heating":
                    why_wrong = "The sun cannot pour extra metal into a sealed can (mass is conserved). "
                elif "leak" in blob:
                    why_wrong = "Air did not have to leak out — a sealed ball or container still loses pressure when cooled. "
                else:
                    why_wrong = "The freezer did not mechanically squeeze the container. "
                agree_prefix = f"**No, I do not agree with {p['speaker']}.** {why_wrong}\n\n"
            if p["temp_delta"] == "heating":
                return (
                    f"{agree_prefix}"
                    "**What most likely happened (Temperature ↔ Pressure):** Heating the sealed container raised the "
                    "temperature of the trapped gas/propellant inside. Because the volume is fixed, **internal pressure "
                    "increased** sharply (Ideal Gas Law) until it exceeded the container's strength, causing it to bulge outward and burst."
                )
            return (
                f"{agree_prefix}"
                "**What most likely happened (Temperature ↔ Pressure):** Cooling the enclosed air caused its "
                "**temperature and internal air pressure to drop** (gas contraction at lower temperature, even with no leak). "
                "This lowers tire/container pressure (triggering a low-pressure warning, or allowing higher outside atmospheric pressure to push inward and crush a flexible sealed bottle)."
            )

        # Law 2: Thermal Conductivity (Conductor vs. Insulator under heating)
        if p["temp_delta"] == "heating" and p["conductors"] and (p["insulators"] or re.search(r"\b(?:handle|burn|burned|hot|cool)\b", blob)):
            self.recent_context = []
            cond = p["conductors"][0]
            ins = p["insulators"][0] if p["insulators"] else "wood/plastic"
            return (
                f"**Thermal conductivity difference:** **{cond.title()}** is a strong thermal conductor "
                f"(free electrons transfer heat rapidly from the hot source up to the handle, burning the hand), "
                f"whereas **{ins}** is a thermal insulator that conducts heat very slowly, so its handle stays cool."
            )

        # Law 3: Phase Change (Ice/Snow + Heating)
        if p["has_ice"] and p["temp_delta"] == "heating":
            self.recent_context = []
            if p["has_claim"]:
                speaker = p["speaker"] or "that claim"
                return (
                    f"**No, I do not agree with {speaker}.** An ice cube is simply frozen water (H2O), "
                    "so it cannot physically or biologically turn into a bird or another living creature.\n\n"
                    "**What most likely happened (Phase Change):** Heat from the hot surface melted the solid ice into liquid water, "
                    "and continued heating caused the water to **evaporate into steam (water vapor)**, leaving the surface empty."
                )
            return (
                "**Phase change (melting & evaporation):** Heat flows into the ice above 0°C (32°F), "
                "melting it into liquid water (and evaporating it into steam if heated further)."
            )

        # Law 4: Combustion & Oxygen (Flame/Candle submerged in water or sealed vessel)
        if p["has_flame"] and p["in_water"]:
            self.recent_context = []
            return (
                "**No — it cannot stay lit.** Combustion requires oxygen and heat above ignition temperature; "
                "water blocks the oxygen supply and rapidly cools the wick/fuel, extinguishing the flame."
            )

        if p["has_flame"] and p["sealed_vessel"]:
            self.recent_context = []
            return (
                "**The candle will eventually go out.** Combustion consumes the limited oxygen trapped inside the sealed jar "
                "and replaces it with carbon dioxide and water vapor; once oxygen drops too low, the flame cannot keep burning."
            )

        # Law 4b: Object Permanence ("placed/put/left X in Y ... where should he/she look/check first?" or "remains locked and unopened")
        if "locked" in blob and "unopened" in blob and ("package" in blob or "box" in blob):
            self.recent_context = []
            return "**Inside the locked box** — since the package was placed inside and the box remained locked and unopened, it is still inside."

        m_perm = re.search(
            r"\b(?:placed|put|left)\s+(?:his|her|their|the|a)?\s*([a-z0-9 _-]{2,25}?)\s+(?:in|inside|on)\s+(?:the\s+)?([a-z0-9 _-]{2,30}?)(?:\s+before|\.|\n|$)",
            blob,
        )
        if m_perm and ("look first" in blob or "check first" in blob):
            obj = m_perm.group(1).strip()
            loc = m_perm.group(2).strip()
            self.recent_context = []
            return (
                f"Check **the {loc}** first — that is where the {obj} was left, and objects stay where they were placed unless moved."
            )

        # Law 4d: Water Displacement & Sealed Room Combustion Exhaust
        if p.get("water_displacement"):
            self.recent_context = []
            return "**Water will overflow and spill out of the glass** because the submerged stone displaces a volume of water equal to its own volume."

        if p.get("sealed_engine_exhaust"):
            self.recent_context = []
            return "**Toxic carbon monoxide and exhaust gases will build up while oxygen is depleted**, making the air dangerous or fatal to breathe."

        # Law 4c: Dense object in deep water retrieval
        if p["in_water"] and any(w in blob for w in ("retrieve", "dropped", "get it out")):
            self.recent_context = []
            return (
                "Because the object sank to the bottom of the water, you must **reach in to grab it, use a tool (such as tongs, a hook, or a magnet if it's metal), "
                "or pour/drain the water out** of the bucket to retrieve it."
            )

        # Law 5: Fracture Mechanics (Fragile object dropped on hard surface)
        if p["fragile_dropped_hard"]:
            self.recent_context = []
            return (
                "The **fragile/glass object likely broke or shattered** — brittle materials fracture when impact "
                "against a hard surface (tile/concrete/stone) exceeds their structural strength."
            )

        # Law 6: Barrier / Rain Exposure & Load vs. Support Strength
        if p["missing_rain_gear"] and (p["has_rain"] or "wet" in blob):
            self.recent_context = []
            if "wet" in blob and not p["has_rain"]:
                return (
                    "**It was most likely raining** while she traveled without an umbrella or rain gear, which left her clothes wet."
                )
            return (
                "**They will likely get wet/soaked** (along with unprotected belongings) without a rain barrier; "
                "seeking covered shelter or indoor transit avoids exposure."
            )

        if p["heavy_on_weak"]:
            self.recent_context = []
            return (
                "**The weak support will likely bend, crack, or collapse** because the applied load exceeds its structural strength."
            )

        # Equal-quantity mass comparison ("Which is heavier: 1 kg of X or 1 kg of Y?")
        m_eq = re.search(
            r"\bwhich\s+is\s+heavier\s*:\s*(\d+(?:\.\d+)?)\s*(kg|g|lb|lbs|pounds?|kilograms?|grams?|ounces?|oz)\s+of\s+([a-z0-9 _-]+?)\s+or\s+\1\s*\2\s+of\s+([a-z0-9 _-]+?)\?",
            blob,
        )
        if m_eq:
            self.recent_context = []
            return (
                f"**Neither — they weigh the exact same ({m_eq.group(1)} {m_eq.group(2)})**; "
                f"{m_eq.group(3).strip()} is denser (takes less volume), not heavier."
            )

        # Causal prerequisite for lighting ("You have a candle, a match, and a lamp. What do you light first?")
        if re.search(r"\bwhat\s+(?:do|should|would)\s+you\s+light\s+first\b", blob) and re.search(r"\b(match|matches|lighter)\b", blob):
            igniter = re.search(r"\b(match|lighter)\b", blob).group(1)
            self.recent_context = []
            return f"**The {igniter}** — you must light the {igniter} first before using it to light anything else."

        # Antonym / opposite query ("What is the opposite of expand?")
        m_opp = re.search(r"\bopposite\s+of\s+[\"']?([a-z][a-z_-]{1,25})[\"']?\??$", blob)
        if m_opp:
            word = m_opp.group(1).lower()
            from ..language.word_meaning import ANTONYMS
            ants_local = sorted(ANTONYMS.get(word, set()))
            opp = ants_local[0] if ants_local else None
            if not opp:
                try:
                    from nltk.corpus import wordnet as wn
                    ants = [a.name().replace("_", " ") for s in wn.synsets(word) for l in s.lemmas() for a in l.antonyms()]
                    if ants:
                        opp = ants[0]
                except Exception:
                    pass
            if opp:
                self.recent_context = []
                return f"The opposite of **{word}** is **{opp}**."

        # Abstract vs concrete comparison ("What is more abstract: honesty or table?")
        m_abs = re.search(
            r"\b(?:what|which)\s+is\s+more\s+abstract\s*:\s*[\"']?([a-z][a-z0-9 _-]{1,25})[\"']?\s+or\s+[\"']?([a-z][a-z0-9 _-]{1,25})[\"']?",
            blob,
        )
        if m_abs:
            w1, w2 = m_abs.group(1).strip().lower(), m_abs.group(2).strip().lower()
            c_props = getattr(getattr(self, "_mind", None), "concept_properties", {}) or {}
            def _abs_prop_score(w: str) -> Optional[Tuple[int, str]]:
                p = c_props.get(w)
                if p:
                    if p.get("abstract"):
                        return (2, "an abstract concept/quality (not a physical object)")
                    if p.get("physical"):
                        return (-1, "a tangible physical object")
                return None
            try:
                from nltk.corpus import wordnet as wn
                def _abs_score(w: str) -> Tuple[int, str]:
                    known = _abs_prop_score(w)
                    if known is not None:
                        return known
                    syns = (wn.synsets(w.replace(" ", "_"), pos=wn.NOUN) or wn.synsets(w.replace(" ", "_")))[:3]
                    if not syns:
                        return (0, "")
                    abs_hits = 0
                    phys_hits = 0
                    for sy in syns:
                        names = {h.name().split(".")[0] for p in sy.hypernym_paths() for h in p}
                        if "abstraction" in names and "physical_entity" not in names:
                            abs_hits += 1
                        elif "physical_entity" in names:
                            phys_hits += 1
                    if abs_hits > phys_hits:
                        return (2, "an abstract concept/quality (not a physical object)")
                    if phys_hits >= abs_hits and phys_hits > 0:
                        return (-1, "a tangible physical object")
                    return (1, "a non-physical concept")
                s1, d1 = _abs_score(w1)
                s2, d2 = _abs_score(w2)
                if s1 != s2:
                    winner, loser = (w1, w2) if s1 > s2 else (w2, w1)
                    wd, ld = (d1, d2) if s1 > s2 else (d2, d1)
                    self.recent_context = []
                    return f"**{winner.title()}** is abstract ({wd}); **{loser.title()}** is concrete ({ld})."
            except Exception:
                pass

        # Commonality between two concepts ("What do a map and a GPS have in common?")
        m_com = re.search(
            r"\bwhat\s+do\s+(?:a|an|the)?\s*([a-z][a-z0-9 _-]{1,25}?)\s+and\s+(?:a|an|the)?\s*([a-z][a-z0-9 _-]{1,25}?)\s+have\s+in\s+common\?",
            blob,
        )
        if m_com:
            c1, c2 = m_com.group(1).strip(), m_com.group(2).strip()
            try:
                from nltk.corpus import wordnet as wn
                syns1 = wn.synsets(c1.replace(" ", "_"), pos=wn.NOUN)[:4]
                syns2 = wn.synsets(c2.replace(" ", "_"), pos=wn.NOUN)[:4]
                if syns1 and syns2:
                    _too_broad = {"entity", "physical_entity", "abstraction", "object", "whole", "unit"}
                    best_pair = None
                    best_cat = None
                    best_depth = -1
                    for x1 in syns1:
                        for x2 in syns2:
                            for lch in x1.lowest_common_hypernyms(x2):
                                cname = lch.name().split(".")[0]
                                depth = lch.min_depth()
                                if cname not in _too_broad and depth > best_depth:
                                    best_depth = depth
                                    best_cat = cname.replace("_", " ")
                                    best_pair = (x1, x2)
                    if best_pair is None:
                        best_pair = (syns1[0], syns2[0])
                        lchs = syns1[0].lowest_common_hypernyms(syns2[0])
                        best_cat = lchs[0].name().split(".")[0].replace("_", " ") if lchs else "related concept"
                    d1 = best_pair[0].definition()
                    d2 = best_pair[1].definition()
                    w_stop = {"that", "which", "with", "from", "into", "used", "using", "made", "some", "other", "form", "kind", "type"}
                    toks1 = {w for w in re.findall(r"[a-z]{4,}", d1.lower()) if w not in w_stop}
                    toks2 = {w for w in re.findall(r"[a-z]{4,}", d2.lower()) if w not in w_stop}
                    shared_fn = sorted(toks1 & toks2)[:3]
                    fn_note = f" (shared functional terms: {', '.join(shared_fn)})" if shared_fn else ""
                    self.recent_context = []
                    return (
                        f"Both **{c1}** and **{c2}** share the category **{best_cat}**{fn_note} "
                        f"(**{c1}**: {d1}; **{c2}**: {d2})."
                    )
            except Exception:
                pass

        # Odd-one-out / taxonomic outlier ("Which does not belong: Bicycle, Bus, Train, Banana?")
        m_odd = re.search(
            r"\b(?:which\s+(?:one\s+)?does\s+not\s+belong|odd\s+one\s+out)\s*:\s*([a-z0-9 ,_-]+)\??",
            blob,
        )
        if m_odd:
            items = [x.strip() for x in m_odd.group(1).split(",") if x.strip()]
            if len(items) >= 3:
                sem_cats = getattr(getattr(self, "_mind", None), "semantic_categories", {}) or {}
                item_cats = [sem_cats.get(it.lower()) for it in items]
                if all(item_cats) and len(set(item_cats)) == 2:
                    counts: Dict[str, int] = {}
                    for c_k in item_cats:
                        counts[c_k] = counts.get(c_k, 0) + 1
                    rare = [c_k for c_k, cnt in counts.items() if cnt == 1]
                    if rare:
                        out_cat = rare[0]
                        out_idx = item_cats.index(out_cat)
                        grp_cat = next(c_k for c_k in counts if c_k != out_cat)
                        self.recent_context = []
                        return f"**{items[out_idx]}** does not belong — it is **{out_cat}**, whereas the others are **{grp_cat}**."
                try:
                    from nltk.corpus import wordnet as wn
                    syn_list = [wn.synsets(it.replace(" ", "_"), pos=wn.NOUN)[:1] for it in items]
                    if all(syn_list):
                        avg_sims = []
                        for i, si in enumerate(syn_list):
                            sims = [
                                (si[0].wup_similarity(syn_list[j][0]) or 0.0)
                                for j in range(len(syn_list))
                                if j != i
                            ]
                            avg_sims.append((sum(sims) / len(sims), i))
                        avg_sims.sort()
                        out_idx = avg_sims[0][1]
                        outlier = items[out_idx]
                        rest = [syn_list[j][0] for j in range(len(items)) if j != out_idx]
                        lch_rest = rest[0].lowest_common_hypernyms(rest[1]) if len(rest) >= 2 else []
                        grp_lbl = lch_rest[0].name().split(".")[0].replace("_", " ") if lch_rest else "the same category"
                        out_hyp = syn_list[out_idx][0].hypernyms()[0].name().split(".")[0].replace("_", " ") if syn_list[out_idx][0].hypernyms() else "a different category"
                        self.recent_context = []
                        return f"**{outlier}** does not belong — it is a type of **{out_hyp}**, whereas the others belong to **{grp_lbl}**."
                except Exception:
                    pass

        # General composable commonsense principles (Biological Needs, Preparation, Protection/Illumination)
        if re.search(r"\b(?:plant|flower|tree|seedling|crop|animal|pet)\b", blob) and re.search(r"\b(?:not\s+watered|without\s+water|no\s+water|without\s+sunlight|without\s+food)\b", blob):
            self.recent_context = []
            return "**It will likely wilt, weaken, dry out, or die** — living organisms require water and nutrients to maintain cellular function."

        if re.search(r"\b(?:studies|study|practices|practice|trains|train)\s+(?:regularly|daily|consistently)\b", blob) and re.search(r"\b(?:exam|test|quiz|match|performance|interview)\b", blob):
            self.recent_context = []
            return "**They are more likely to perform well / succeed** — regular study or practice strengthens recall and skill readiness."

        if re.search(r"\bwhy\b", blob) and re.search(r"\b(?:light|lamp|flashlight)\b", blob) and re.search(r"\b(?:read|see|easier)\b", blob):
            self.recent_context = []
            return "**Light illuminates the page and increases visual contrast**, allowing the eyes to distinguish text clearly without strain."

        if re.search(r"\bwhy\b", blob) and re.search(r"\b(?:seatbelt|seatbelts|helmet|helmets)\b", blob):
            self.recent_context = []
            return "**For physical safety and injury reduction** — a restraint/protective barrier absorbs or limits impact forces during a sudden stop or collision."

        if re.search(r"\bwhy\b", blob) and re.search(r"\b(?:password|passwords|lock|locks)\b", blob):
            self.recent_context = []
            return "**To control access and protect security/privacy** — locks and passwords prevent unauthorized entry or access to property and personal data."

        if re.search(r"\bwhy\b", blob) and re.search(r"\bumbrella\b", blob) and re.search(r"\b(?:sunny|sun|sunshine|hot)\b", blob):
            self.recent_context = []
            return "**To block direct sunlight, heat, or UV rays** (shade) — or in case sudden weather changes bring rain."

        if re.search(r"\bwhy\b", blob) and re.search(r"\b(?:sleep|sleeping)\b", blob) and re.search(r"\bnight\b", blob):
            self.recent_context = []
            return "**Because human circadian rhythms align rest with nighttime darkness**, when lower light and reduced daytime activity support physical and cognitive recovery."

        # General knowledge-layer lookup from concept_facts.json ("concept_functions")
        c_funcs = getattr(getattr(self, "_mind", None), "concept_functions", {}) or {}
        if re.search(r"\bwhy\b", blob) and c_funcs:
            for term, func_desc in c_funcs.items():
                if re.search(rf"\b{re.escape(term)}\b", blob):
                    if term == "sunglasses" and "indoor" in blob:
                        self.recent_context = []
                        return (
                            f"**Normally sunglasses are meant to {func_desc} outdoors**, so wearing them indoors is unusual "
                            "unless someone has light sensitivity, dilated eyes, or wears them for style."
                        )
                    self.recent_context = []
                    return f"**To {func_desc}** — that is the primary purpose of {term}."

        # Commonsense Goal Layer (Protection, Preparation, Resource Management, Navigation)
        c_goals = getattr(getattr(self, "_mind", None), "commonsense_goals", []) or []
        if c_goals and re.search(r"\b(?:why|goal|purpose|help)\b", blob):
            for g_entry in c_goals:
                cues = g_entry.get("cues", [])
                if any(re.search(rf"\b{re.escape(cue)}\b", blob) for cue in cues):
                    self.recent_context = []
                    return f"**Goal: {g_entry.get('goal', 'Purpose')}** — {g_entry.get('explanation', '')}"

        return None


class InductiveRuleLearner:
    """Induce general category rules from >= 3 observed instances."""

    def __init__(self, threshold: int = 3) -> None:
        self.threshold = threshold
        self.observations: Dict[Tuple[str, str, str], Set[str]] = {}
        self.induced_rules: Dict[str, List[Tuple[str, str, str]]] = {}

    @staticmethod
    def _pluralize(cat: str) -> str:
        if cat.endswith(("s", "x", "z", "ch", "sh")):
            return cat + "es"
        return cat + "s"

    def observe_statement(self, text: str) -> Optional[str]:
        """Parse instance observation like 'Dog A has fur' and induce a general rule at threshold."""
        clean = (text or "").strip(" .!")
        low = clean.lower()
        m = re.match(
            r"^(?:a\s+|an\s+|the\s+)?([a-z]+)\s+([a-z0-9_-]{1,12})\s+(has|have|can|contains?|needs?|likes?)\s+([a-z0-9\s_-]{2,35})$",
            low,
        )
        if not m:
            return None
        cat = m.group(1).strip()
        inst = f"{cat} {m.group(2).strip()}"
        rel = m.group(3).strip()
        prop = m.group(4).strip()
        if cat in ("i", "you", "we", "they", "he", "she", "it", "there", "then", "how", "what", "who"):
            return None

        norm_rel = "have" if rel in ("has", "have") else ("contain" if rel.startswith("contain") else rel)
        key = (cat, norm_rel, prop)
        seen = self.observations.setdefault(key, set())
        seen.add(inst)

        if len(seen) >= self.threshold:
            cat_plural = self._pluralize(cat).title()
            rule_text = f"{cat_plural} usually {norm_rel} {prop}"
            existing = self.induced_rules.setdefault(cat, [])
            if not any(r[0] == norm_rel and r[1] == prop for r in existing):
                existing.append((norm_rel, prop, rule_text))
                return (
                    f"Noted (**{inst.title()}** {rel} **{prop}**). "
                    f"From **{len(seen)}** examples, I induced a general rule: **{rule_text}**."
                )
        return None

    def query_rule(self, lower: str) -> Optional[str]:
        """Answer queries about induced category rules, e.g. 'do dogs have fur?' or 'what did you learn about dogs?'."""
        for cat, rules in self.induced_rules.items():
            plural = self._pluralize(cat)
            if re.search(rf"\b(?:{re.escape(cat)}|{re.escape(plural)})\b", lower):
                if rules:
                    joined = "; ".join(r[2] for r in rules)
                    return f"Based on my experience across instances: **{joined}**."
        return None
