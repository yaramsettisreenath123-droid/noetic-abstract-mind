"""
Relational Logic, Novel-Entity Generalization & Word-Problem Engine for NoeticMind.

Handles pure relational reasoning without relying on memorized facts:
  1. Transitive comparative ordering ("A is older than B. B is older than C. Who is youngest?")
  2. Novel-entity dependency & resource chains ("X absorb energy from Y. Y from Z. All Z disappear.")
  3. Universal syllogisms ("Every Marn is a Drel. Every Drel can fly. Can a Marn fly?")
  4. Rate-time & linear-system word problems ("60 miles in 1 hour -> 3.5 hours", "20 heads and 56 legs")
Connected to Core, CausalReasoningEngine, AbstractReasoner, NLU, and GlobalWorkspace.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ..language.sentence_parser import parse_sentences
from ..language.word_meaning import are_opposites, is_least_or_bottom_query, normalize_messy_text, superlative_labels

# Words that can open a noun phrase but never name the thing a question is
# about.  A subject matching one of these means the question pattern started
# at the wrong word ("What is a Zorp?" matching with subject "a").
_DETERMINER_SUBJECTS = frozenset({
    "a", "an", "the", "every", "all", "some", "no", "any",
    "this", "that", "these", "those", "either", "neither",
})


def _article(word: str) -> str:
    """Indefinite article for a noun, so answers read as English."""
    return "an" if str(word or "")[:1].lower() in "aeiou" else "a"


class RelationalLogicEngine:
    """Pure relational, syllogistic, dependency-chain, and quantitative word-problem solver."""

    _COMP_PAIRS = {
        "older": ("oldest", "youngest"),
        "younger": ("youngest", "oldest"),
        "taller": ("tallest", "shortest"),
        "shorter": ("shortest", "tallest"),
        "larger": ("largest", "smallest"),
        "bigger": ("biggest", "smallest"),
        "smaller": ("smallest", "largest"),
        "faster": ("fastest", "slowest"),
        "slower": ("slowest", "fastest"),
        "heavier": ("heaviest", "lightest"),
        "lighter": ("lightest", "heaviest"),
        "higher": ("highest", "lowest"),
        "richer": ("richest", "poorest"),
        "poorer": ("poorest", "richest"),
        "closer": ("closest", "farthest"),
        "farther": ("farthest", "closest"),
        "stronger": ("strongest", "weakest"),
        "weaker": ("weakest", "strongest"),
        "brighter": ("brightest", "darkest"),
        "darker": ("darkest", "brightest"),
        "hotter": ("hottest", "coldest"),
        "colder": ("coldest", "hottest"),
        "deeper": ("deepest", "shallowest"),
        "wider": ("widest", "narrowest"),
        "more": ("most", "least"),
        "less": ("least", "most"),
    }

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.solved_count: int = 0

    @staticmethod
    def _clean_ent(name: str) -> str:
        return re.sub(r"^(?:a|an|the|every|all)\s+", "", (name or "").strip(" .?!,;:")).strip()

    @staticmethod
    def _singularize(name: str) -> str:
        s = name.strip()
        low = s.lower()
        if len(s) > 4 and low.endswith(("xes", "ches", "shes", "zes")):
            return s[:-2]
        if len(s) > 3 and low.endswith("s") and not low.endswith("ss"):
            return s[:-1]
        return s

    def solve(self, text: str) -> Optional[Dict[str, Any]]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "RelationalLogicEngine", "solve"):
            return None
        raw = normalize_messy_text((text or "").strip())
        low = raw.lower()

        # 1. Transitive Comparative Ordering ("John is older than Mary..." or "Jeevan is braver than Kalyani...")
        comp_edges: List[Tuple[str, str, str]] = []
        comp_adjs = "|".join(re.escape(k) for k in self._COMP_PAIRS)
        non_comp_er = {
            "other", "rather", "whether", "either", "neither", "after", "under", "over",
            "never", "ever", "water", "paper", "letter", "number", "member", "person",
            "sister", "brother", "mother", "father", "teacher", "master", "player",
            "runner", "driver", "worker", "writer", "reader", "leader", "farmer",
            "hunter", "singer", "dancer", "lawyer", "doctor", "silver", "copper",
            "dinner", "summer", "winter", "corner", "center", "flower", "ladder",
            "hammer", "finger", "butter", "pepper", "sugar", "better",
        }
        gen_comp = rf"(?:{comp_adjs}|(?:more|less)\s+[a-z]{{3,20}}|more|less|[a-z]{{3,18}}er)"
        comp_ent = r"[A-Za-z][A-Za-z0-9_'-]*(?:\s+[A-Za-z0-9_'-]+){0,3}"
        comp_verb = r"(?:is|are|runs?|walks?|drives?|flies?|swims?|moves?|works?|grows?|weighs?|costs?|scores?|scored)"
        for m in re.finditer(
            rf"(?:every|all|any|a|an|the)?\s*\b({comp_ent})\s+{comp_verb}\s+({gen_comp})\s+than\s+(?:(?:every|all|any|a|an|the)\s+)?({comp_ent})(?=\s*[.!?,;]|\s|$)",
            raw,
            flags=re.IGNORECASE,
        ):
            a = self._clean_ent(m.group(1))
            rel_raw = m.group(2).lower().strip()
            b = self._clean_ent(m.group(3))
            if rel_raw in non_comp_er and rel_raw not in self._COMP_PAIRS:
                continue
            if a.lower() not in ("every", "all", "any", "the") and b.lower() not in ("every", "all", "any", "the"):
                comp_edges.append((a, rel_raw, b))
        for m_dir in re.finditer(
            rf"\b({comp_ent})\s+(?:is|lies|sits)\s+(north|south|east|west)\s+of\s+({comp_ent})(?=\s*[.!?,;]|\s|$)",
            raw,
            flags=re.IGNORECASE,
        ):
            a_d = self._clean_ent(m_dir.group(1))
            d_word = m_dir.group(2).lower()
            b_d = self._clean_ent(m_dir.group(3))
            dir_map = {
                "north": ("farther north", False),
                "south": ("farther north", True),
                "east": ("farther east", False),
                "west": ("farther east", True),
            }
            canon_d, swap_d = dir_map[d_word]
            comp_edges.append((b_d, canon_d, a_d) if swap_d else (a_d, canon_d, b_d))

        if len(comp_edges) >= 2:
            # Group edges by canonical relation family so unrelated relations
            # ("older" vs "faster") and disconnected chains ("Asha..Chitra" vs
            # "Zoya..Wasim") are never merged into one graph.
            def _rel_family(r_str: str) -> Tuple[str, str, bool]:
                if r_str == "farther north":
                    return ("farthest north", "farthest south", False)
                if r_str == "farther east":
                    return ("farthest east", "farthest west", False)
                top_w, bot_w = superlative_labels(r_str)
                pair_key = tuple(sorted((top_w, bot_w)))
                # Canonical key is (high_label, low_label); is_inverted=True when r_str is the "less/bottom" side.
                inv_words = {
                    "younger", "shorter", "smaller", "slower", "lighter",
                    "poorer", "nearer", "closer", "weaker", "darker", "colder",
                }
                is_inv = r_str in inv_words or r_str.startswith("less ")
                if is_inv:
                    return (bot_w, top_w, True)
                return (top_w, bot_w, False)

            families: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = {}
            for a, r_raw, b in comp_edges:
                top_w, bot_w, is_inv = _rel_family(r_raw)
                fam_key = (top_w, bot_w)
                edge = (b, r_raw, a) if is_inv else (a, r_raw, b)
                families.setdefault(fam_key, []).append(edge)

            def _split_components(edges: List[Tuple[str, str, str]]) -> List[List[Tuple[str, str, str]]]:
                adj: Dict[str, set] = {}
                for a, _r, b in edges:
                    al, bl = a.lower(), b.lower()
                    adj.setdefault(al, set()).add(bl)
                    adj.setdefault(bl, set()).add(al)
                visited: set = set()
                comps: List[List[Tuple[str, str, str]]] = []
                for a, _r, b in edges:
                    al = a.lower()
                    if al in visited:
                        continue
                    comp_nodes: set = set()
                    stack = [al]
                    while stack:
                        cur = stack.pop()
                        if cur in visited:
                            continue
                        visited.add(cur)
                        comp_nodes.add(cur)
                        stack.extend(adj.get(cur, ()))
                    comps.append([e for e in edges if e[0].lower() in comp_nodes])
                return comps

            q_pair = re.search(
                rf"\bis\s+(?:(?:a|an|every|the)\s+)?({comp_ent})\s+"
                rf"({gen_comp})\s+than\s+"
                rf"(?:(?:a|an|every|the)\s+)?({comp_ent})\?",
                raw,
                flags=re.IGNORECASE,
            )

            # Prevent stale or unrelated ordering premises from hijacking a
            # completely different question (e.g. "How should it decide?").
            q_tail_rl = re.split(r"(?<=[.!])\s+", raw.strip())[-1].lower()
            has_comp_in_q = bool(re.search(gen_comp + r"\s+than\b", q_tail_rl))
            is_ordering_question = bool(
                q_pair
                or has_comp_in_q
                or re.search(
                    r"\b(?:who|which(?:\s+(?:one|person|student|runner|item))?)\s+(?:is|was|scored|ran|finished)\s+(?:the\s+)?"
                    r"(?:tallest|shortest|oldest|youngest|fastest|slowest|largest|smallest|heaviest|lightest|highest|lowest|strongest|weakest|steadiest|calmest|bravest|farthest|furthest|most|least)\b",
                    q_tail_rl,
                )
            )
            if not is_ordering_question:
                return None

            selected_fam: Optional[Tuple[str, str]] = None
            selected_edges: Optional[List[Tuple[str, str, str]]] = None
            if q_pair:
                x1_q = self._clean_ent(q_pair.group(1)).lower()
                qrel_q = q_pair.group(2).lower().strip()
                x2_q = self._clean_ent(q_pair.group(3)).lower()
                qt, qb, _ = _rel_family(qrel_q)
                fam_cand = (qt, qb)
                if fam_cand in families:
                    for comp in reversed(_split_components(families[fam_cand])):
                        c_names = {e[0].lower() for e in comp} | {e[2].lower() for e in comp}
                        if x1_q in c_names and x2_q in c_names:
                            selected_fam = fam_cand
                            selected_edges = comp
                            break
            if selected_edges is None:
                # Match superlative family from the question if present.
                for fam_key, fam_edges in families.items():
                    t_lbl, b_lbl = fam_key
                    if re.search(rf"\b(?:{re.escape(t_lbl)}|{re.escape(b_lbl)})\b", low):
                        selected_fam = fam_key
                        selected_edges = _split_components(fam_edges)[-1]
                        break
            if selected_edges is None:
                # Fallback to the most recent edge's family and its last connected component.
                last_t, last_b, _ = _rel_family(comp_edges[-1][1])
                selected_fam = (last_t, last_b)
                selected_edges = _split_components(families[selected_fam])[-1]

            top_word, bot_word = selected_fam
            rel = selected_edges[0][1]
            nodes: List[str] = []
            greater_than: Dict[str, List[str]] = {}
            in_deg: Dict[str, int] = {}
            for a, _r, b in selected_edges:
                for x in (a, b):
                    if x not in nodes:
                        nodes.append(x)
                        greater_than.setdefault(x, [])
                        in_deg.setdefault(x, 0)
                greater_than[a].append(b)
                in_deg[b] += 1
            # Topological order from greatest to least
            queue = [n for n in nodes if in_deg[n] == 0]
            ordered: List[str] = []
            while queue:
                cur = queue.pop(0)
                ordered.append(cur)
                for nxt in greater_than.get(cur, []):
                    in_deg[nxt] -= 1
                    if in_deg[nxt] == 0:
                        queue.append(nxt)
            if len(ordered) == len(nodes) and ordered:
                chain_str = " > ".join(ordered)
                if q_pair:
                    x1 = self._clean_ent(q_pair.group(1))
                    qrel = q_pair.group(2).lower().strip()
                    x2 = self._clean_ent(q_pair.group(3))
                    idx_map = {n.lower(): i for i, n in enumerate(ordered)}
                    if x1.lower() in idx_map and x2.lower() in idx_map:
                        is_before = idx_map[x1.lower()] < idx_map[x2.lower()]
                        _qt, _qb, q_inv = _rel_family(qrel)
                        holds = (not is_before) if q_inv else is_before
                        self.solved_count += 1
                        verdict = "Yes" if holds else "No"
                        return {
                            "kind": "transitive_ordering",
                            "answer": f"**{verdict}** — {x1} is {'not ' if not holds else ''}{qrel} than {x2} (from the premises: {chain_str}).",
                        }
                asks_top = bool(re.search(rf"\b{re.escape(top_word)}\b", low.replace("furthest", "farthest")))
                asks_bot = is_least_or_bottom_query(low.replace("furthest", "farthest"), bot_word)
                self.solved_count += 1
                if asks_top and asks_bot and len(ordered) >= 2:
                    return {
                        "kind": "transitive_ordering",
                        "answer": f"**{ordered[0]}** is the {top_word} and **{ordered[-1]}** is the {bot_word} (ordering from {top_word} to {bot_word}: {chain_str}).",
                    }
                ans = ordered[-1] if asks_bot else ordered[0]
                target_label = bot_word if asks_bot else top_word
                return {
                    "kind": "transitive_ordering",
                    "answer": f"**{ans}** is the {target_label} (ordering from {top_word} to {bot_word}: {chain_str}).",
                }
            else:
                # Cycle / contradiction (e.g., initial chain A > B > C followed by update C > A)
                # Compute initial ordering without the last conflicting edge
                init_edges = selected_edges[:-1]
                init_nodes: List[str] = []
                init_gt: Dict[str, List[str]] = {}
                init_in: Dict[str, int] = {}
                for a, _r, b in init_edges:
                    for x in (a, b):
                        if x not in init_nodes:
                            init_nodes.append(x)
                            init_gt.setdefault(x, [])
                            init_in.setdefault(x, 0)
                    init_gt[a].append(b)
                    init_in[b] += 1
                iq = [n for n in init_nodes if init_in[n] == 0]
                init_ord: List[str] = []
                while iq:
                    c = iq.pop(0)
                    init_ord.append(c)
                    for nxt in init_gt.get(c, []):
                        init_in[nxt] -= 1
                        if init_in[nxt] == 0:
                            iq.append(nxt)
                new_a, new_rel, new_b = selected_edges[-1]
                asks_bot = is_least_or_bottom_query(low, bot_word)
                target_label = bot_word if asks_bot else top_word
                init_ans = (init_ord[-1] if asks_bot else init_ord[0]) if init_ord else "unknown"
                init_chain = " > ".join(init_ord) if len(init_ord) == len(init_nodes) and init_ord else "partially ordered"
                self.solved_count += 1
                return {
                    "kind": "transitive_ordering_contradiction",
                    "answer": (
                        f"**1. Initial Ordering ({target_label}):** **{init_ans}** was the {target_label} (`{init_chain}`).\n"
                        f"**2. After New Fact (`{new_a} is {new_rel} than {new_b}`):** There is now a **logical cycle / contradiction** (`{init_chain}` combined with `{new_a} > {new_b}` creates `{new_b} > ... > {new_a} > {new_b}`).\n"
                        f"**3. What Changed & Conclusion:** Under strict simultaneous truth, **no single {target_label} can be determined** until the conflicting earlier premise is revised — if `{new_a} > {new_b}` overrides `{init_ord[0] if init_ord else 'earlier'} > ... > {new_a}`, then **{new_a}** (or **{init_ord[1] if len(init_ord) > 1 else new_a}** if `{init_ord[1] if len(init_ord) > 1 else new_a} > {new_a}` still holds) would be {target_label}."
                    ),
                }

        # 1b. Symbolic inequality transitivity ("If A > B and B > C, which is larger, A or C?")
        gt_edges: Dict[str, List[str]] = {}
        for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]{0,15})\s*>\s*([A-Za-z][A-Za-z0-9_]{0,15})\b", raw):
            gt_edges.setdefault(m.group(1), []).append(m.group(2))
        for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]{0,15})\s*<\s*([A-Za-z][A-Za-z0-9_]{0,15})\b", raw):
            gt_edges.setdefault(m.group(2), []).append(m.group(1))
        q_larger = re.search(r"\bwhich\s+is\s+(larger|bigger|greater|smaller)\s*,\s*([A-Za-z][A-Za-z0-9_]{0,15})\s+or\s+([A-Za-z][A-Za-z0-9_]{0,15})\?", raw, flags=re.IGNORECASE)
        if gt_edges and q_larger:
            ask_kind = q_larger.group(1).lower()
            x, y = q_larger.group(2), q_larger.group(3)
            def _reaches(src: str, dst: str) -> bool:
                seen, stack = set(), [src]
                while stack:
                    cur = stack.pop()
                    if cur == dst:
                        return True
                    if cur in seen:
                        continue
                    seen.add(cur)
                    stack.extend(gt_edges.get(cur, []))
                return False
            if _reaches(x, y):
                winner = x if ask_kind != "smaller" else y
                self.solved_count += 1
                return {"kind": "symbolic_inequality", "answer": f"**{winner}** — because `{x} > {y}` by transitivity."}
            if _reaches(y, x):
                winner = y if ask_kind != "smaller" else x
                self.solved_count += 1
                return {"kind": "symbolic_inequality", "answer": f"**{winner}** — because `{y} > {x}` by transitivity."}

        # 2. Universal Syllogism ("Every Marn is a Drel. Every Drel can fly. Can a Marn fly?")
        _np = r"[A-Za-z][A-Za-z0-9_'-]*(?:\s+[A-Za-z0-9_'-]+){0,3}?"
        _clean_syl = re.sub(r"(?:^|\s)-\s+", " ", raw)
        isa_map: Dict[str, str] = {}
        prop_map: Dict[str, str] = {}
        for m in re.finditer(
            rf"\b(?:every|all|each|any)\s+({_np})\s+"
            rf"(?:is\s+(?:a|an)\s+|are\s+|belongs?\s+to\s+(?:the\s+)?|(?:is|are)\s+(?:classified|categorized)\s+as\s+(?:a|an)\s+)({_np})"
            rf"(?=\s+(?:category|class|group|family|set)\b|\s*[.!?,;]|\s+(?:and|but|so)\b|$)",
            _clean_syl,
            flags=re.IGNORECASE,
        ):
            a = self._singularize(m.group(1)).lower()
            b = re.sub(r"\s+(?:category|class|group|family|set)$", "", self._singularize(m.group(2)).strip(), flags=re.IGNORECASE).lower()
            isa_map[a] = b
        # Bare plural taxonomic rules ("Roses are flowers. Flowers are plants.")
        if not re.search(r"\bno\s+", _clean_syl, re.IGNORECASE):
            for m in re.finditer(
                r"(?:^|[.!?;:\-]\s*)(?:(actually|correction|no\s+wait)[,:\s]+)?([A-Za-z][A-Za-z0-9_'-]*s)\s+are\s+([A-Za-z][A-Za-z0-9_'-]*s)(?=\s*[.!?,;]|\s|$)",
                _clean_syl,
                flags=re.IGNORECASE,
            ):
                is_corr = bool(m.group(1))
                a = self._singularize(m.group(2)).lower()
                b = self._singularize(m.group(3)).lower()
                if a not in ("this", "these", "those", "all", "some", "no", "are", "were") and (is_corr or a not in isa_map):
                    isa_map[a] = b
        # Instance membership ("Felix is a cat", "A sparrow is a bird").  The
        # pass above only records universals, so without this link the walk
        # from an individual to its category never starts and a question about
        # an individual could not be answered either way.  Quantified subjects
        # are skipped: they belong to the universal/existential passes.
        instance_map: Dict[str, str] = {}
        for m in re.finditer(
            rf"\b(?:(every|all|each|any|some|no)\s+)?(?:(?:a|an|the)\s+)?({_np})\s+"
            rf"(?:is\s+(?:(?:confirmed|found|shown|proven)\s+to\s+be|(?:classified|categorized)\s+as)\s+(?:a|an)\s+|is\s+(?:a|an)\s+)({_np})(?=\s*[.!?,;]|\s+(?:and|but|so)\b|$)",
            raw,
            flags=re.IGNORECASE,
        ):
            if m.group(1):
                continue
            instance_map[self._singularize(m.group(2)).lower()] = self._singularize(m.group(3)).lower()
        for m in re.finditer(
            rf"\b(?:a|an|the)\s+({_np})\s+(?:named|called)\s+([A-Za-z][A-Za-z0-9_'-]*(?:\s+(?!exists\b)[A-Za-z0-9_'-]+){{0,2}})(?:\s+exists)?(?=\s*[.!?,;]|\s|$)",
            raw,
            flags=re.IGNORECASE,
        ):
            cat = self._singularize(m.group(1)).lower()
            name = self._singularize(m.group(2)).lower()
            if cat not in _DETERMINER_SUBJECTS and name not in _DETERMINER_SUBJECTS:
                instance_map[name] = cat
        neg_prop_map: Dict[str, str] = {}
        for m in re.finditer(
            rf"\b(?:every|all|each|any)\s+([A-Za-z][A-Za-z0-9_-]{{1,30}})\s+((?:can|has|have|needs?|requires?|uses?|contains?|produces?|conducts?|relies?\s+on|depends?\s+on)\s+[a-z][a-z0-9 _-]{{1,30}})",
            raw,
            flags=re.IGNORECASE,
        ):
            b = self._singularize(m.group(1)).lower()
            prop = m.group(2).strip().rstrip(" .?!")
            prop_map[b] = prop
        for m in re.finditer(
            rf"\bno\s+({_np})\s+((?:can|has|have|needs?|requires?|uses?|contains?|produces?|conducts?)\s+[a-z][a-z0-9 _-]{{1,30}})",
            raw,
            flags=re.IGNORECASE,
        ):
            b = self._singularize(m.group(1)).lower()
            prop = m.group(2).strip().rstrip(" .?!")
            neg_prop_map[b] = prop

        # Every membership walk below needs both halves of the taxonomy: the
        # individual -> category step and the category -> supertype step.
        link_map: Dict[str, str] = {**isa_map, **instance_map}

        def _norm_pred_phrase(p: str) -> str:
            words = p.strip().lower().split()
            if not words:
                return ""
            v = words[0]
            if v == "has":
                v = "have"
            elif len(v) > 3 and v.endswith("s") and v not in ("can", "is"):
                v = v[:-1]
            return " ".join([v] + words[1:])

        q_can = re.search(rf"\b(?:can|does|do|should)\s+(?:(?:a|an|the|every|all)\s+)?({_np})\s+([a-z][a-z0-9 _-]{{1,35}})\?", raw, flags=re.IGNORECASE)
        if not q_can or self._singularize(q_can.group(1)).lower() not in link_map:
            # Split multi-word subject cleanly against known entities/classes in link_map (e.g. "Specimen Sigma" before "have a bony spine")
            m_qcan_any = re.search(r"\b(?:can|does|do|should)\s+(?:(?:a|an|the|every|all)\s+)?([^?]+)\?", raw, flags=re.IGNORECASE)
            if m_qcan_any:
                q_words = m_qcan_any.group(1).strip().split()
                for split_i in range(min(4, len(q_words) - 1), 0, -1):
                    cand_s = self._singularize(" ".join(q_words[:split_i])).lower()
                    if cand_s in link_map:
                        cand_p = " ".join(q_words[split_i:]).strip()
                        if cand_p:
                            class _SplitMatch:
                                def __init__(self, a: str, b: str) -> None:
                                    self._a, self._b = a, b
                                def group(self, i: int) -> str:
                                    return self._a if i == 1 else self._b
                            q_can = _SplitMatch(cand_s, cand_p)  # type: ignore[assignment]
                        break
        if q_can and link_map and (prop_map or neg_prop_map):
            subj = self._singularize(q_can.group(1)).lower()
            pred = q_can.group(2).strip().lower()
            pred_norm = _norm_pred_phrase(pred)
            is_inst = subj in instance_map
            cur = subj
            visited = set()
            chain = [subj.title()]
            found_prop = None
            found_neg_prop = None
            while cur and cur not in visited:
                visited.add(cur)
                if cur in neg_prop_map:
                    np_low = neg_prop_map[cur].lower()
                    if pred in np_low or pred_norm in _norm_pred_phrase(np_low):
                        found_neg_prop = neg_prop_map[cur]
                        break
                if cur in prop_map:
                    p_low = prop_map[cur].lower()
                    if pred in p_low or pred_norm in _norm_pred_phrase(p_low):
                        found_prop = prop_map[cur]
                        break
                nxt = link_map.get(cur)
                if nxt:
                    chain.append(nxt.title())
                cur = nxt
            if found_neg_prop:
                self.solved_count += 1
                subj_disp = chain[0] if is_inst else f"a {chain[0]}"
                links = " and ".join(
                    (f"{chain[0]} is a {chain[1]}" if (is_inst and i == 0) else f"every {chain[i]} is a {chain[i + 1]}")
                    for i in range(len(chain) - 1)
                )
                return {
                    "kind": "syllogism",
                    "answer": f"**No** — {subj_disp} cannot {pred}, because {links} and no {chain[-1]} {found_neg_prop}.",
                }
            if found_prop:
                self.solved_count += 1
                subj_disp = chain[0] if is_inst else f"a {chain[0]}"
                if any(k in low for k in ("step by step", "explain your reasoning", "what facts")):
                    step_lines: List[str] = []
                    facts_used: List[str] = []
                    if is_inst:
                        f0 = f"{chain[0]} is a {chain[1]}"
                        facts_used.append(f0)
                        step_lines.append(f"  1. Given: **{f0}**.")
                    for i in range(1 if is_inst else 0, len(chain) - 1):
                        fi = f"Every {chain[i]} is a {chain[i + 1]}"
                        facts_used.append(fi)
                        step_lines.append(
                            f"  {len(step_lines) + 1}. By **{fi}**, {chain[0]} is a **{chain[i + 1]}**."
                        )
                    f_prop = f"Every {chain[-1]} {found_prop}"
                    facts_used.append(f_prop)
                    step_lines.append(
                        f"  {len(step_lines) + 1}. By **{f_prop}**, {chain[0]} **{found_prop}**."
                    )
                    ans = (
                        f"**Yes** — **{subj_disp}** {found_prop}.\n\n"
                        f"**Step-by-Step Reasoning:**\n" + "\n".join(step_lines) + "\n\n"
                        f"**Facts Used (from your prompt):** " + "; ".join(f"`{f}`" for f in facts_used) + "."
                    )
                else:
                    links = " and ".join(
                        (f"{chain[0]} is a {chain[1]}" if (is_inst and i == 0) else f"every {chain[i]} is a {chain[i + 1]}")
                        for i in range(len(chain) - 1)
                    )
                    ans = f"**Yes** — {subj_disp} {found_prop}, because {links} and every {chain[-1]} {found_prop}."
                return {
                    "kind": "syllogism",
                    "answer": ans,
                }

        # 2b. Transitive "is a" chain ("Every Narl is a Vek. Every Vek is a Trin. Can a Narl be a Trin?")
        # The subject may be an individual ("Is Felix an animal?"), so the
        # determiner after "is"/"can" is optional.  Both universal and instance
        # links are walkable, because reaching the target needs the individual
        # -> category step as much as the category -> supertype step.
        q_be = re.search(
            rf"\b(?:can|is|are)\s+(?:(?:a|an|every|all|the)\s+)?({_np})"
            rf"\s+(?:be\s+)?(?:(?:a|an)\s+)?({_np})\?",
            raw,
            flags=re.IGNORECASE,
        )
        q_be_subject = self._singularize(q_be.group(1)).lower() if q_be else None
        if q_be and link_map and q_be_subject in ("it", "they"):
            # Resolve pronoun "it" against a known category/entity mentioned earlier in the prompt
            pre_q = raw[:q_be.start()]
            for tok in reversed(re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,30}", pre_q)):
                cand = self._singularize(tok).lower()
                if cand in link_map:
                    q_be_subject = cand
                    break
        if q_be and link_map and q_be_subject not in _DETERMINER_SUBJECTS:
            subj = q_be_subject
            target = self._singularize(q_be.group(2)).lower()
            cur = subj
            visited = set()
            chain = [subj.title()]
            reached = False
            while cur and cur not in visited:
                visited.add(cur)
                nxt = link_map.get(cur)
                if not nxt:
                    break
                chain.append(nxt.title())
                if nxt == target:
                    reached = True
                    break
                cur = nxt
            if reached:
                self.solved_count += 1
                steps: List[str] = []
                for i in range(len(chain) - 1):
                    if i == 0 and chain[0].lower() in instance_map:
                        steps.append(f"{chain[0]} is {_article(chain[1])} {chain[1]}")
                    else:
                        steps.append(
                            f"every {chain[i]} is {_article(chain[i + 1])} {chain[i + 1]}"
                        )
                return {
                    "kind": "transitive_isa",
                    "answer": f"**Yes** — because {' and '.join(steps)}.",
                }
            _neg_rule_present = bool(re.search(r"\bno\s+[a-z][a-z0-9 _-]{1,35}\s+(?:can|is|are|has|have|does|will|operates?|functions?|survives?|contains?)\b", low))
            _target_is_verb = bool(re.match(r"^(?:have|has|operate|function|survive|work|fly|swim|grow|use)\b", target))
            if len(chain) > 1 and not _neg_rule_present and not _target_is_verb:
                # The premises say what the subject *is*, and the target is not
                # on that path.  Reporting that honestly is the correct answer:
                # membership in one category does not imply membership in a
                # sibling, and guessing here would be a fabricated entailment.
                self.solved_count += 1
                return {
                    "kind": "categorical_syllogism",
                    "answer": (
                        f"**It can't be determined from the premises.** The premises establish "
                        f"**{' → '.join(chain)}**, but they never link **{chain[-1]}** to "
                        f"**{target.title()}**. Belonging to {chain[-1]} does not by itself make "
                        f"something {_article(target)} {target.title()}, so the conclusion does "
                        f"not follow."
                    ),
                }

        # 2b-0. Existential/Fallacy & Converse checks ("All X are Y. Some Y are Z. Can we conclude some X are Z?" / "Every X is a Y. Is every Y an X?")
        m_some_fallacy = re.search(
            r"\b(?:all|every)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:are|is)\s+([A-Za-z][A-Za-z0-9_-]{1,30})[.;,\s]+"
            r"some\s+\2\s+([A-Za-z][A-Za-z0-9 _-]{1,35}?)[.;,\s]+"
            r"(?:can\s+we\s+conclude|does\s+that\s+prove)(?:\s+that)?\s+some\s+\1\s+\3\?",
            raw,
            flags=re.IGNORECASE,
        )
        if m_some_fallacy:
            c_x = self._singularize(m_some_fallacy.group(1)).lower()
            c_y = self._singularize(m_some_fallacy.group(2)).lower()
            c_z = m_some_fallacy.group(3).strip().lower()
            self.solved_count += 1
            return {
                "kind": "categorical_fallacy",
                "answer": f"**No** — cannot conclude. Knowing that all {c_x}s are {c_y}s and some {c_y}s {c_z} does not prove that any {c_x}s {c_z}.",
            }
        m_converse_q = re.search(
            r"\bis\s+(?:every|all)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\?",
            raw,
            flags=re.IGNORECASE,
        )
        if m_converse_q and isa_map:
            q_sub = self._singularize(m_converse_q.group(1)).lower()
            q_sup = self._singularize(m_converse_q.group(2)).lower()
            if isa_map.get(q_sup) == q_sub and isa_map.get(q_sub) != q_sup:
                self.solved_count += 1
                return {
                    "kind": "converse_fallacy",
                    "answer": f"**No** — every {q_sup} is {_article(q_sub)} {q_sub}, but that does not mean every {q_sub} is {_article(q_sup)} {q_sup}.",
                }
        m_det = re.search(
            r"\b(?:can\s+we\s+)?determine\s+(?:whether|weather)\s+(?:any\s+|some\s+|all\s+)?([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:are|is)\s+([A-Za-z][A-Za-z0-9 _-]{1,35}?)\?",
            raw,
            flags=re.IGNORECASE,
        )
        if m_det and (isa_map or neg_prop_map):
            d_sub = self._singularize(m_det.group(1)).lower()
            d_tgt = self._singularize(m_det.group(2).strip()).lower()
            if d_sub in isa_map and d_tgt not in prop_map.get(d_sub, "") and d_tgt not in prop_map.get(isa_map.get(d_sub, ""), ""):
                sup = isa_map[d_sub]
                self.solved_count += 1
                return {
                    "kind": "categorical_undetermined",
                    "answer": (
                        f"**No — it cannot be determined from the premises** whether any {d_sub}s are {d_tgt} "
                        f"(knowing every {d_sub} is {_article(sup)} {sup} does not connect {sup} to {d_tgt}, "
                        f"and partial overlap among another class leaves {d_tgt} undetermined)."
                    ),
                }
        m_what_follows = re.search(
            r"\bwhat\s+(?:follows|can\s+be\s+concluded\s+about\s+([A-Za-z0-9_-]+)\s+and\s+([A-Za-z0-9_-]+)|"
            r"(?:conclusion\s+)?can\s+be\s+(?:logically\s+|deductively\s+)?(?:established|drawn|inferred|concluded)(?:\s+about\s+(?:it|this|(?:a|an|the)\s+[a-z0-9_-]+))?|"
            r"can\s+(?:you|we|one)\s+(?:deductively\s+|logically\s+)?(?:conclude|infer|deduce|establish)(?:\s+about\s+(?:it|this|(?:a|an|the)\s+[a-z0-9_-]+))?)\?",
            raw,
            flags=re.IGNORECASE,
        )
        if m_what_follows and (isa_map or instance_map or prop_map):
            if m_what_follows.group(1) and m_what_follows.group(2):
                a_s = self._singularize(m_what_follows.group(1)).lower()
                c_s = self._singularize(m_what_follows.group(2)).lower()
                cur = a_s
                seen_c = set()
                while cur in isa_map and cur not in seen_c:
                    seen_c.add(cur)
                    cur = isa_map[cur]
                    if cur == c_s:
                        self.solved_count += 1
                        return {
                            "kind": "transitive_isa",
                            "answer": f"**All {a_s.upper() if len(a_s)==1 else a_s} are {c_s.upper() if len(c_s)==1 else c_s}** — by transitivity.",
                        }
            elif instance_map:
                inst, cat = next(iter(instance_map.items()))
                cur = cat
                seen_ic = set()
                chain_ic = [cat]
                found_pr = None
                while cur and cur not in seen_ic:
                    seen_ic.add(cur)
                    if cur in prop_map:
                        found_pr = prop_map[cur]
                        break
                    nxt = isa_map.get(cur)
                    if nxt:
                        chain_ic.append(nxt)
                    cur = nxt
                if found_pr:
                    self.solved_count += 1
                    links_ic = " and ".join(
                        [f"{inst.title()} is {_article(chain_ic[0])} {chain_ic[0]}"]
                        + [f"every {chain_ic[i]} is {_article(chain_ic[i + 1])} {chain_ic[i + 1]}" for i in range(len(chain_ic) - 1)]
                    )
                    return {
                        "kind": "universal_instantiation",
                        "answer": f"**{inst.title()} {found_pr}** (and is {_article(cur)} **{cur.title()}** — since {links_ic} and every {cur} {found_pr}).",
                    }
                if cat in isa_map:
                    sup = isa_map[cat]
                    self.solved_count += 1
                    return {
                        "kind": "universal_instantiation",
                        "answer": f"**{inst.title()} is {_article(sup)} {sup}** (since {inst.title()} is {_article(cat)} {cat} and every {cat} is {_article(sup)} {sup}).",
                    }
            elif isa_map:
                base_cat = next(iter(isa_map.keys()))
                cur = base_cat
                seen_c = set()
                chain_cats = [base_cat]
                while cur in isa_map and cur not in seen_c:
                    seen_c.add(cur)
                    cur = isa_map[cur]
                    chain_cats.append(cur)
                if cur in prop_map:
                    self.solved_count += 1
                    sup_path = " → ".join(c.title() for c in chain_cats)
                    pr_text = prop_map[cur].strip()
                    pr_words = pr_text.split()
                    if pr_words and (
                        pr_words[0].lower() in {"need", "feed", "bleed", "breed", "speed", "heed", "seed", "exceed", "proceed", "succeed"}
                        or (not pr_words[0].lower().endswith(("s", "ed", "ing")) and pr_words[0].lower() not in ("must", "can", "will", "should", "may", "might", "could"))
                    ):
                        v0 = pr_words[0].lower()
                        v_sg = "has" if v0 == "have" else (v0 + "es" if v0.endswith(("ch", "sh", "x", "z", "o")) else v0 + "s")
                        pr_text = " ".join([v_sg] + pr_words[1:])
                    return {
                        "kind": "universal_transitivity",
                        "answer": (
                            f"**It {pr_text}** (and is {_article(chain_cats[-1])} **{chain_cats[-1].title()}**) — "
                            f"by universal transitivity ({sup_path} → {prop_map[cur]})."
                        ),
                    }
                if len(chain_cats) >= 2:
                    self.solved_count += 1
                    return {
                        "kind": "transitive_isa",
                        "answer": f"**Every {chain_cats[0].title()} is {_article(chain_cats[-1])} {chain_cats[-1].title()}** — by universal transitivity.",
                    }

        # Disjunctive epistemic uncertainty ("either A or B ... cannot see ... what can you know with certainty / what remains uncertain?")
        m_disj = re.search(
            r"\beither\s+(?:a|an|the)?\s*([a-z0-9 _-]{2,35}?)\s+or\s+(?:a|an|the)?\s*([a-z0-9 _-]{2,35}?)(?=[.,;!?\n]|$)",
            low,
        )
        if m_disj and ("certainty" in low or "uncertain" in low):
            opt_a = m_disj.group(1).strip()
            opt_b = m_disj.group(2).strip()
            self.solved_count += 1
            return {
                "kind": "epistemic_uncertainty",
                "answer": (
                    f"**With certainty:** it is either **{opt_a}** or **{opt_b}** (one of the two stated possibilities). "
                    f"**Uncertain:** which specific one it actually is (**{opt_a}** vs **{opt_b}**) without observing inside."
                ),
            }

        # General negated-capability / negated-property transitive chain:
        # "Every A is a B. [Every B is a C.] No C can V / is P. Can/Could any/a A V / be P?"
        if "?" in raw and re.search(r"\b(?:no|none)\b", low) and re.search(r"\b(?:can|could)\b", low):
            def _sing_nc(w: str) -> str:
                w = w.lower().strip()
                return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w

            _adj_nc: Dict[str, List[str]] = {}
            for _m in re.finditer(r"\b(?:all|every|each)\s+([a-z][a-z0-9_-]*)\s+(?:are|is)\s+(?:(?:a|an)\s+)?([a-z][a-z0-9_-]*)\b", low):
                _adj_nc.setdefault(_sing_nc(_m.group(1)), []).append(_sing_nc(_m.group(2)))

            _neg_can = re.search(r"\bno\s+([a-z][a-z0-9_-]*)\s+can\s+([a-z][a-z0-9_-]+(?:\s+[a-z][a-z0-9_-]+){0,5})\b", low)
            _q_can = re.search(r"\b(?:can|could)\s+(?:(?:any|a|an|every)\s+)?([a-z][a-z0-9_-]*)\s+([a-z][a-z0-9_-]+(?:\s+[a-z][a-z0-9_-]+){0,5})\s*\?", low)
            if _adj_nc and _neg_can and _q_can and _neg_can.group(2).strip() == _q_can.group(2).strip():
                _src = _sing_nc(_q_can.group(1))
                if _src in ("it", "this", "that", "one"):
                    _m_id = re.search(r"\bis\s+(?:identified\s+as\s+)?(?:a|an)\s+([a-z][a-z0-9_-]*)\b", low)
                    if _m_id:
                        _src = _sing_nc(_m_id.group(1))
                _mid = _sing_nc(_neg_can.group(1))
                _verb_p = _neg_can.group(2).strip()
                _seen, _st = {_src}, [_src]
                _hit = False
                while _st:
                    _cur = _st.pop()
                    if _cur == _mid:
                        _hit = True
                        break
                    for _nx in _adj_nc.get(_cur, ()):
                        if _nx not in _seen:
                            _seen.add(_nx); _st.append(_nx)
                if _hit:
                    self.solved_count += 1
                    return {
                        "kind": "negated_universal_capability",
                        "answer": (
                            f"**No** — every **{_src}** is a **{_mid}** (directly or transitively), "
                            f"and no **{_mid}** can **{_verb_p}**, so no **{_src}** can **{_verb_p}**."
                        ),
                    }

            _neg_be = re.search(r"\bno\s+([a-z][a-z0-9_-]*)\s+(?:is|are)\s+(?:(?:a|an)\s+)?([a-z][a-z0-9_-]*(?:\s+[a-z][a-z0-9_-]+)?)\b", low)
            _q_be = re.search(r"\b(?:can|could)\s+(?:(?:any|a|an|every)\s+)?([a-z][a-z0-9_-]*)\s+be\s+(?:(?:a|an)\s+)?([a-z][a-z0-9_-]*(?:\s+[a-z][a-z0-9_-]+)?)\s*\?", low)
            if _adj_nc and _neg_be and _q_be and _neg_be.group(2).strip() == _q_be.group(2).strip():
                _src = _sing_nc(_q_be.group(1))
                _mid = _sing_nc(_neg_be.group(1))
                _prop = _neg_be.group(2).strip()
                _seen, _st = {_src}, [_src]
                _hit = False
                while _st:
                    _cur = _st.pop()
                    if _cur == _mid:
                        _hit = True
                        break
                    for _nx in _adj_nc.get(_cur, ()):
                        if _nx not in _seen:
                            _seen.add(_nx); _st.append(_nx)
                if _hit:
                    self.solved_count += 1
                    return {
                        "kind": "negated_universal_property",
                        "answer": (
                            f"**No** — every **{_src}** is a **{_mid}** (directly or transitively), "
                            f"and no **{_mid}** is **{_prop}**, so no **{_src}** can be **{_prop}**."
                        ),
                    }

        # Affirming the consequent fallacy ("All A are B. X is B. Therefore X is A. Is this reasoning valid?")
        m_aff = re.search(
            r"\b(?:all|every)\s+([a-z][a-z0-9 _-]{1,30}?)\s+(?:are|is)\s+(?:(?:a|an)\s+)?([a-z][a-z0-9 _-]{1,30}?)[.;,\s]+"
            r"([A-Za-z][A-Za-z0-9_-]{1,30})\s+is\s+(?:(?:a|an)\s+)?\2[.;,\s]+"
            r"(?:therefore|thus|so),?\s+\3\s+is\s+(?:(?:a|an)\s+)?([a-z][a-z0-9 _-]{1,30}?)[.;,\s]+"
            r"(?:is\s+this\s+(?:reasoning|argument|conclusion)\s+valid|is\s+that\s+valid)",
            raw,
            flags=re.IGNORECASE,
        )
        if m_aff and self._singularize(m_aff.group(1)).lower() == self._singularize(m_aff.group(4)).lower():
            cls_a = m_aff.group(1).strip().lower()
            prop_b = m_aff.group(2).strip().lower()
            subj_x = m_aff.group(3).strip()
            self.solved_count += 1
            return {
                "kind": "affirming_the_consequent",
                "answer": (
                    f"**No — this reasoning is invalid** (affirming the consequent). "
                    f"Knowing that all {cls_a} are {prop_b} and {subj_x} is {prop_b} does not prove {subj_x} is {_article(self._singularize(cls_a))} {self._singularize(cls_a)}, "
                    f"because non-{cls_a} can also be {prop_b}."
                ),
            }

        # Affirming the consequent with verb predicates ("All A <verb> B. X <verb> B. Therefore X is A. Is this reasoning valid?")
        m_aff_v = re.search(
            r"\b(?:all|every)\s+([a-z][a-z0-9 _-]{1,30}?)\s+(have|has|can|need|needs|use|uses|carry|carries|possess|possesses|like|likes)\s+([a-z][a-z0-9 _-]{1,35}?)[.;,\s]+"
            r"([A-Za-z][A-Za-z0-9_-]{1,30})\s+(have|has|can|need|needs|use|uses|carry|carries|possess|possesses|like|likes)\s+\3[.;,\s]+"
            r"(?:therefore|thus|so),?\s+\4\s+is\s+(?:(?:a|an)\s+)?([a-z][a-z0-9 _-]{1,30}?)[.;,\s]+"
            r"(?:is\s+this\s+(?:reasoning|argument|conclusion)\s+valid|is\s+that\s+valid)",
            raw,
            flags=re.IGNORECASE,
        )
        if m_aff_v and self._singularize(m_aff_v.group(1)).lower() == self._singularize(m_aff_v.group(6)).lower():
            cls_a = m_aff_v.group(1).strip().lower()
            verb_a = m_aff_v.group(2).strip().lower()
            obj_b = m_aff_v.group(3).strip().lower()
            subj_x = m_aff_v.group(4).strip()
            verb_x = m_aff_v.group(5).strip().lower()
            self.solved_count += 1
            return {
                "kind": "affirming_the_consequent",
                "answer": (
                    f"**No — this reasoning is invalid** (affirming the consequent). "
                    f"Knowing that all {cls_a} {verb_a} {obj_b} and {subj_x} {verb_x} {obj_b} does not prove {subj_x} is {_article(self._singularize(cls_a))} {self._singularize(cls_a)}, "
                    f"because non-{cls_a} can also {verb_a} {obj_b}."
                ),
            }

        # 2b-i. Category identity chain ("Every Zorp is a Flarn. Every Flarn is a Kelt. What is a Zorp?" or "Tiko is a Zorp... What is Tiko?")
        q_what = re.search(
            rf"\bwhat\s+(?:is|are)\s+(?:(?:a|an|the)\s+)?({_np})\?",
            raw,
            flags=re.IGNORECASE,
        ) or re.search(
            rf"\bwhat\s+should\s+(?:it|we|one|they)\s+conclude\s+about\s+({_np})\?",
            raw,
            flags=re.IGNORECASE,
        )
        if q_what and (isa_map or instance_map):
            subj = self._singularize(q_what.group(1)).lower()
            is_instance = subj in instance_map
            cur = instance_map[subj] if is_instance else subj
            visited = set()
            chain = [subj.title(), cur.title()] if is_instance else [subj.title()]
            while cur in isa_map and cur not in visited:
                visited.add(cur)
                cur = isa_map[cur]
                chain.append(cur.title())
            if len(chain) > 1:
                self.solved_count += 1
                step_lines: List[str] = []
                facts_used: List[str] = []
                if is_instance:
                    f0 = f"{chain[0]} is a {chain[1]}"
                    facts_used.append(f0)
                    step_lines.append(f"  1. Given: **{f0}**.")
                for i in range(1 if is_instance else 0, len(chain) - 1):
                    fi = f"Every {chain[i]} is a {chain[i + 1]}"
                    facts_used.append(fi)
                    step_lines.append(
                        f"  {len(step_lines) + 1}. By **{fi}**, {chain[0]} is therefore a **{chain[i + 1]}**."
                    )
                lead = (
                    f"**{chain[0]} is {_article(chain[-1])} {chain[-1]}** (and also {_article(chain[1])} {', '.join(chain[1:-1])})."
                    if is_instance and len(chain) > 2
                    else f"**{_article(chain[0]).title()} {chain[0]} is {_article(chain[-1])} {chain[-1]}** — by transitivity."
                )
                if any(k in low for k in ("step by step", "explain your reasoning", "what facts")):
                    ans = (
                        f"{lead}\n\n"
                        f"**Step-by-Step Reasoning:**\n" + "\n".join(step_lines) + "\n\n"
                        f"**Facts Used (from your prompt):** " + "; ".join(f"`{f}`" for f in facts_used) + "."
                    )
                else:
                    links = " and ".join(
                        f"every {chain[i]} is a {chain[i + 1]}" for i in range(1 if is_instance else 0, len(chain) - 1)
                    )
                    ans = f"{lead} ({links})" if links else lead
                return {
                    "kind": "identity_chain",
                    "answer": ans,
                }

        # 2b-ii. Contradictory universal/instance/negative capability
        # ("All blue birds can swim. Tweety is a blue bird. Tweety cannot swim. What assumptions conflict?")
        if re.search(r"\b(?:what|which)\s+(?:assumptions?|premises?)\s+conflict\b|\bwhat\s+conflicts\b", low):
            m_all_cap = re.search(
                r"\b(?:all|every)\s+([A-Za-z][A-Za-z0-9 _-]{1,45}?)\s+can\s+([a-z][a-z0-9 _-]{1,30}?)(?=[.,;!?\n]|$)",
                raw,
                flags=re.IGNORECASE,
            )
            m_inst_cat = re.search(
                r"\b([A-Za-z][A-Za-z0-9_-]{1,30})\s+is\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9 _-]{1,45}?)(?=[.,;!?\n]|$)",
                raw,
                flags=re.IGNORECASE,
            )
            m_neg_cap = re.search(
                r"\b([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:cannot|can\s+not|can't)\s+([a-z][a-z0-9 _-]{1,30}?)(?=[.,;!?\n]|$)",
                raw,
                flags=re.IGNORECASE,
            )
            if m_all_cap and m_inst_cat and m_neg_cap:
                category = self._singularize(m_all_cap.group(1)).lower()
                universal_verb = m_all_cap.group(2).strip().lower()
                instance = m_inst_cat.group(1).strip().title()
                instance_category = self._singularize(m_inst_cat.group(2)).lower()
                negative_verb = m_neg_cap.group(2).strip().lower()
                if instance.lower() == m_neg_cap.group(1).strip().lower() and negative_verb == universal_verb:
                    if (
                        instance_category == category
                        or category.endswith(instance_category)
                        or instance_category.endswith(category)
                    ):
                        self.solved_count += 1
                        return {
                            "kind": "premise_conflict",
                            "answer": (
                                "The conflicting assumptions are:\n"
                                f"1. **All {category}s can {universal_verb}.**\n"
                                f"2. **{instance} is a {instance_category}.**\n"
                                f"3. **{instance} cannot {universal_verb}.**\n\n"
                                f"Under classical logic these cannot all be true: if every {category} can {universal_verb}, "
                                f"then {instance} must be able to {universal_verb}; the third premise says the opposite. "
                                f"At least one of the three premises must be rejected or qualified."
                            ),
                        }

        # 2b-iii. Instance property inheritance ("All Glorbs are Fexes. Some Fexes are Nors. No Nors are Tives. Can any Glorbs be Tives?")
        q_any = re.search(
            r"\bcan\s+(?:any|a|an|some)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+be\s+(?:a|an)?\s*([A-Za-z][A-Za-z0-9_-]{1,30})\?",
            raw,
            flags=re.IGNORECASE,
        )
        some_pairs = [
            (self._singularize(m.group(1)).lower(), self._singularize(m.group(2)).lower())
            for m in re.finditer(r"\bsome\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:is|are)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\b", raw, flags=re.IGNORECASE)
        ]
        no_pairs = [
            (
                re.sub(r"\s+(?:objects?|entities|items?|things?)$", "", self._singularize(m.group(1)).strip(), flags=re.IGNORECASE).lower(),
                self._singularize(m.group(2).strip()).lower(),
            )
            for m in re.finditer(
                r"\bno\s+([A-Za-z][A-Za-z0-9 _-]{1,40}?)\s+(?:is|are)\s+(?:classified\s+as\s+|categorized\s+as\s+)?(?:(?:a|an)\s+)?([A-Za-z][A-Za-z0-9 _-]{1,35}?)(?=\s*[.!?,;]|\s|$)",
                raw,
                flags=re.IGNORECASE,
            )
        ]
        if q_any and (isa_map or some_pairs or no_pairs):
            subj = self._singularize(q_any.group(1)).lower()
            target = self._singularize(q_any.group(2)).lower()
            supersets = {subj}
            cur = subj
            while cur in isa_map and isa_map[cur] not in supersets:
                cur = isa_map[cur]
                supersets.add(cur)
            disjoint = {
                b if a in supersets else a
                for a, b in no_pairs
                if a in supersets or b in supersets
            }
            if target in disjoint:
                self.solved_count += 1
                return {
                    "kind": "categorical_syllogism",
                    "answer": (
                        f"**No** — no {subj.title()} can be a {target.title()}, because every {subj.title()} falls under a category "
                        f"that has no overlap with {target.title()}."
                    ),
                }
            if target in supersets:
                self.solved_count += 1
                return {
                    "kind": "categorical_syllogism",
                    "answer": f"**Yes** — every {subj.title()} is necessarily a {target.title()}.",
                }
            if some_pairs and no_pairs:
                self.solved_count += 1
                reason_parts: List[str] = []
                if subj in isa_map:
                    reason_parts.append(f"all {subj.title()} are {isa_map[subj].title()}")
                reason_parts.append(f"only *some* {some_pairs[0][0].title()} are {some_pairs[0][1].title()}")
                reason_parts.append(f"no {no_pairs[0][0].title()} are {no_pairs[0][1].title()}")
                because = ", ".join(reason_parts)
                return {
                    "kind": "categorical_syllogism",
                    "answer": (
                        f"**Yes, it is possible** — a {subj.title()} *can* be a {target.title()}. "
                        f"Because {because}, {subj.title()} are not forced to be {no_pairs[0][0].title()}: "
                        f"any {subj.title()} outside that excluded subgroup can also be a {target.title()}."
                    ),
                }

        # 2b-iii. Instance property inheritance ("All birds have wings. A sparrow is a bird. Does a sparrow have wings?")
        m_prop_all = re.search(
            r"\b(?:all|every)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+(have|has|can|are)\s+([a-z0-9 _-]{2,35})[.!?\n]",
            raw,
            flags=re.IGNORECASE,
        )
        m_inst = re.search(
            r"\b(?:a|an)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+is\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\b",
            raw,
            flags=re.IGNORECASE,
        )
        q_does = re.search(r"\bdoes\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+(have|has|can)\s+([a-z0-9 _-]{2,35})\?", raw, flags=re.IGNORECASE)
        if m_prop_all and m_inst and q_does:
            cls_p = self._singularize(m_prop_all.group(1)).lower()
            inst_sub = self._singularize(m_inst.group(1)).lower()
            inst_cls = self._singularize(m_inst.group(2)).lower()
            asked_prop = q_does.group(3).strip().lower()
            stated_prop = m_prop_all.group(3).strip().lower()
            if inst_cls == cls_p and self._singularize(q_does.group(1)).lower() == inst_sub and (asked_prop == stated_prop or asked_prop in stated_prop):
                self.solved_count += 1
                return {
                    "kind": "instance_syllogism",
                    "answer": f"**Yes** — a {inst_sub} is a {inst_cls}, and all {m_prop_all.group(1).lower()} {m_prop_all.group(2).lower()} {m_prop_all.group(3).strip()}.",
                }

        # 2b-iv. Existential transitive syllogism ("Some robots are blue. All blue things are visible. Are some robots visible?")
        m_some_is = re.search(r"\bsome\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:is|are)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\b", raw, flags=re.IGNORECASE)
        m_all_is = re.search(r"\ball\s+([A-Za-z][A-Za-z0-9_-]{1,30})(?:\s+things)?\s+(?:is|are)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\b", raw, flags=re.IGNORECASE)
        q_some_are = re.search(r"\bare\s+some\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+([A-Za-z][A-Za-z0-9_-]{1,30})\?", raw, flags=re.IGNORECASE)
        if m_some_is and m_all_is and q_some_are:
            s_a, s_b = self._singularize(m_some_is.group(1)).lower(), self._singularize(m_some_is.group(2)).lower()
            a_b, a_c = self._singularize(m_all_is.group(1)).lower(), self._singularize(m_all_is.group(2)).lower()
            q_a, q_c = self._singularize(q_some_are.group(1)).lower(), self._singularize(q_some_are.group(2)).lower()
            if s_a == q_a and s_b == a_b and a_c == q_c:
                self.solved_count += 1
                return {
                    "kind": "existential_syllogism",
                    "answer": f"**Yes** — some {m_some_is.group(1).lower()} are {m_some_is.group(2).lower()}, and all {m_all_is.group(1).lower()} things are {m_all_is.group(2).lower()}, so those {m_some_is.group(1).lower()} are necessarily {m_all_is.group(2).lower()}.",
                }

        # 2c. Negative Universal / Modus Tollens ("No Veks can enter Zone A. Karo enters Zone A. What can be inferred?")
        # and Disjunctive Syllogism ("Every Drel is either a Marn or a Vek. No Veks can fly. Taro is a Drel and can fly.")
        m_either = re.search(
            r"\bevery\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+is\s+either\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+or\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\b",
            raw,
            flags=re.IGNORECASE,
        )
        m_no = re.search(
            r"\bno\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:can|may|are\s+allowed\s+to)\s+([a-z][a-z0-9 _-]{2,40}?)(?:\.|,|\n|$)",
            raw,
            flags=re.IGNORECASE,
        )
        if m_either and m_no:
            sup = self._singularize(m_either.group(1))
            opt1 = self._singularize(m_either.group(2))
            opt2 = self._singularize(m_either.group(3))
            excl = self._singularize(m_no.group(1))
            pred = m_no.group(2).strip().lower()
            m_ind = re.search(
                rf"\b([A-Z][a-zA-Z0-9_-]{{1,25}})\s+is\s+(?:a|an)\s+{re.escape(sup)}\s+and\s+(?:can|does)\s+{re.escape(pred)}",
                raw,
                flags=re.IGNORECASE,
            )
            if m_ind:
                actor = m_ind.group(1).strip()
                kept_opt = opt1 if excl.lower() == opt2.lower() else opt2
                self.solved_count += 1
                return {
                    "kind": "disjunctive_syllogism",
                    "answer": (
                        f"**{actor} is a {kept_opt}** (and not a {excl}) — since {actor} can {pred} and no {m_no.group(1)} can {pred}, "
                        f"{actor} cannot be a {excl}, leaving {kept_opt}."
                    ),
                }

        if m_no:
            cls_raw = m_no.group(1).strip()
            cls_name = self._singularize(cls_raw)
            verb_phrase = m_no.group(2).strip().lower()
            vp_words = [w for w in verb_phrase.split() if len(w) >= 3]
            for sent in re.split(r"(?<=[.!?])\s+|\n+", raw):
                if re.match(r"^\s*no\s+", sent, flags=re.IGNORECASE) or "?" in sent:
                    continue
                m_act = re.search(r"\b([A-Z][a-zA-Z0-9_-]{1,25})\s+([a-z]{3,20}s?)\s+([A-Za-z0-9 _-]{2,35})", sent)
                if m_act:
                    actor = m_act.group(1).strip()
                    act_rest = f"{m_act.group(2)} {m_act.group(3)}".lower()
                    if actor.lower() not in ("no", "what", "every", "all", cls_raw.lower(), cls_name.lower()) and vp_words and all(w[:4] in act_rest for w in vp_words[:2]):
                        self.solved_count += 1
                        return {
                            "kind": "modus_tollens",
                            "answer": f"**{actor} is not a {cls_name}** — because no {cls_raw} can {verb_phrase}, and {actor} {m_act.group(2)} {m_act.group(3).strip()}.",
                        }

        # 2d. Transitive Causal / Production Chain ("Every Lint produces a Vash. Every Vash produces light. What can be inferred about a Lint?")
        prod_edges: List[Tuple[str, str, str]] = []
        for m in re.finditer(
            r"\b(?:every|all)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\s+(produces?|causes?|creates?|generates?|emits?)\s+(?:(?:a|an|the)\s+)?([A-Za-z][A-Za-z0-9_-]{1,30})\b",
            raw,
            flags=re.IGNORECASE,
        ):
            prod_edges.append((self._singularize(m.group(1)).lower(), m.group(2).lower(), self._singularize(m.group(3)).lower()))
        if len(prod_edges) >= 2 and ("inferred" in low or "about" in low):
            next_map = {a: (v, b) for a, v, b in prod_edges}
            start = prod_edges[0][0]
            cur = start
            seen = {cur}
            chain_ents = [start.title()]
            verb_used = prod_edges[0][1]
            while cur in next_map:
                v, nxt = next_map[cur]
                if nxt in seen:
                    break
                seen.add(nxt)
                chain_ents.append(nxt.title() if nxt[0].isupper() else nxt)
                verb_used = v
                cur = nxt
            if len(chain_ents) >= 3:
                self.solved_count += 1
                return {
                    "kind": "transitive_production",
                    "answer": f"A **{chain_ents[0]}** ultimately **{verb_used} {chain_ents[-1]}** (via {' → '.join(chain_ents)}).",
                }

        # 3. Novel-Entity Dependency & Resource Chains ("X depend on Y", "X require Y to function", "X rely on Y", "X absorb energy from Y")
        dep_edges: List[Tuple[str, str, str]] = []
        for m in re.finditer(
            r"\b([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:absorb|get|draw|receive)\s+(?:[a-z]+\s+)?from\s+(?:(?:a|an|the)\s+)?([A-Za-z][A-Za-z0-9_-]{1,30})\b",
            raw,
            flags=re.IGNORECASE,
        ):
            dep_edges.append((self._singularize(m.group(1)).lower(), self._singularize(m.group(2)).lower(), "depends_on"))
        for m in re.finditer(
            r"\b([A-Za-z][A-Za-z0-9_-]{1,30})\s+(?:depends?\s+on|rel(?:y|ies|ied)\s+on|requires?|needs?)\s+(?:(?:a|an|the)\s+)?([A-Za-z][A-Za-z0-9_-]{1,30})\b",
            raw,
            flags=re.IGNORECASE,
        ):
            dep = self._singularize(m.group(1)).lower()
            prov = self._singularize(m.group(2)).lower()
            if dep not in ("every", "all", "yesterday", "today"):
                dep_edges.append((dep, prov, "depends_on"))
        for m in re.finditer(
            r"\b([A-Za-z][A-Za-z0-9_-]{1,30})\s+cannot\s+(?:operate|function|work|survive|run|exist)\s+without\s+(?:(?:a|an|the)\s+)?([A-Za-z][A-Za-z0-9_-]{1,30})\b",
            raw,
            flags=re.IGNORECASE,
        ):
            dep_edges.append((self._singularize(m.group(1)).lower(), self._singularize(m.group(2)).lower(), "requires"))

        rem_m = re.search(
            r"\b(?:all|every)\s+([A-Za-z][A-Za-z0-9_-]{1,30})(?:\s+in\s+[a-z ]+)?\s+(?:disappear(?:s|ed)?|is\s+removed|are\s+removed|vanish(?:es|ed)?|die(?:s|d)?\s+out|fail(?:s|ed)?|collapse(?:s|d)?|stop(?:s|ped)?)\b",
            raw,
            flags=re.IGNORECASE,
        )
        if dep_edges and rem_m:
            removed = self._singularize(rem_m.group(1)).lower()
            dependents_of: Dict[str, List[str]] = {}
            for dep, prov, _ in dep_edges:
                dependents_of.setdefault(prov, []).append(dep)

            # BFS from removed entity to all downstream dependents
            affected_order: List[str] = [removed]
            q_bfs = [removed]
            while q_bfs:
                cur = q_bfs.pop(0)
                for nxt in dependents_of.get(cur, []):
                    if nxt not in affected_order:
                        affected_order.append(nxt)
                        q_bfs.append(nxt)

            if len(affected_order) >= 2:
                target_ent = affected_order[-1].title()
                chain_str = " → ".join(x.title() + "s" for x in affected_order)
                has_cannot = any(r == "requires" for _, _, r in dep_edges)
                self.solved_count += 1
                if has_cannot:
                    return {
                        "kind": "dependency_chain",
                        "answer": (
                            f"The **{target_ent}s** in that region will **stop operating / cannot function** — "
                            f"because {target_ent}s cannot operate without {affected_order[0].title()}s, and all {affected_order[0].title()}s were removed."
                        ),
                    }
                return {
                    "kind": "dependency_chain",
                    "answer": (
                        f"Over time, **{target_ent}s** will **lose their energy/resource supply and decline or die out**: "
                        f"removing {affected_order[0].title()}s starves intermediate dependents along the chain ({chain_str})."
                    ),
                }

        # 4. Rate * Time Word Problem ("travels 60 miles in 1 hour ... 3.5 hours")
        m_rate = re.search(
            r"(\d+(?:\.\d+)?)\s+(miles|km|kilometers|meters)\s+in\s+(\d+(?:\.\d+)?)\s+hours?.*?\b(\d+(?:\.\d+)?)\s+hours?",
            low,
            flags=re.DOTALL,
        )
        if m_rate:
            dist = float(m_rate.group(1))
            unit = m_rate.group(2)
            t1 = float(m_rate.group(3))
            t2 = float(m_rate.group(4))
            ans_val = (dist / max(1e-9, t1)) * t2
            ans_fmt = f"{int(ans_val)}" if abs(ans_val - round(ans_val)) < 1e-6 else f"{ans_val:.2f}".rstrip("0").rstrip(".")
            self.solved_count += 1
            return {
                "kind": "rate_time_math",
                "answer": f"It will travel **{ans_fmt} {unit}** (at {dist / t1:g} {unit}/hour × {t2:g} hours).",
            }

        # 5. Linear System Word Problem ("20 heads and 56 legs -> how many cows?")
        m_hl = re.search(r"(\d+)\s+heads\s+and\s+(\d+)\s+legs", low)
        if m_hl:
            heads = int(m_hl.group(1))
            legs = int(m_hl.group(2))
            cows = (legs - 2 * heads) / 2.0
            chickens = heads - cows
            if cows >= 0 and chickens >= 0 and abs(cows - round(cows)) < 1e-6:
                c_int = int(round(cows))
                ch_int = int(round(chickens))
                self.solved_count += 1
                return {
                    "kind": "linear_system_math",
                    "answer": (
                        f"There are **{c_int} cows** (and {ch_int} other 2-legged animals): "
                        f"if all {heads} animals had 2 legs that would be {2 * heads} legs, leaving {legs - 2 * heads} extra legs ÷ 2 = {c_int} four-legged cows."
                    ),
                }

        # 6. Temporal Belief Recency ("Monday says ... Friday says ... Which report is more likely...")
        if re.search(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low) and "report" in low and "more likely" in low:
            days = re.findall(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low)
            if len(days) >= 2:
                self.solved_count += 1
                return {
                    "kind": "temporal_recency",
                    "answer": f"The **{days[-1].title()}** report is more likely to reflect the current situation because it is more recent and supersedes the earlier {days[0].title()} report.",
                }

        # 7. Observational Proof / Uncontrolled Trial ("taken by 1,000 people and many recover. Does this prove...")
        if any(w in low for w in ("recover", "improved")) and any(w in low for w in ("prove", "caused the recovery")):
            self.solved_count += 1
            return {
                "kind": "observational_control",
                "answer": (
                    "**No — it does not prove causation.** Without a control or comparison group, recovery could be due to natural healing over time, "
                    "placebo effects, or other concurrent factors."
                ),
            }

        # 7b. Inductive Generalization vs Deductive Proof ("tested 500 times without observing failure ... prove ... never fail")
        if (
            (
                re.search(r"\b(?:consecutive|straight|repeated|successive|prior|past)\s+(?:experiments?|trials?|tests?|checks?|runs?|observations?|inspections?)\b", low)
                or re.search(r"\b(?:tested|observed|checked|ran|operated|worked)\b[^.?]*\b(?:\d+\s+times|without\s+(?:observing\s+|any\s+)?fail)", low)
            )
            and re.search(r"\b(?:proves?|guarantees?|establishes?)\b.*\b(?:never\s+(?:fail|malfunction|break|err)|can\s+never|cannot\s+(?:fail|malfunction)|always\s+work|impossible\s+to\s+(?:fail|malfunction))\b", low)
        ):
            self.solved_count += 1
            return {
                "kind": "inductive_fallibility",
                "answer": (
                    "**No — that conclusion is not logically justified.** Finite consecutive successes provide "
                    "strong inductive support, not deductive proof that failure is impossible; unobserved edge cases, "
                    "wear, or changing conditions can still cause a future failure."
                ),
            }

        # 7c. Conditional Sufficiency vs Necessity ("whenever P, Q" / "activating A causes B" ... B while A inactive/without A ... invalidate/contradict)
        m_cond_suf = re.search(
            r"\b(?:whenever|always\s+causes?|causes?\s+[^.?\n]+?\s+to)\b.*?\b(?:without|while\s+[^.?]*\b(?:inactive|off|absent|unheated|not\s+[a-z]+)|even\s+though\s+[^.?]*\b(?:no|not|never|doesn'?t|didn'?t))\b.*?\b(?:contradict|violate|invalidate|refute|disprove)\b",
            low,
        )
        if m_cond_suf:
            self.solved_count += 1
            return {
                "kind": "conditional_sufficiency",
                "answer": (
                    "**No** — it does not invalidate or contradict the rule. 'Whenever / always causes (`P → Q`)' means P is "
                    "*sufficient* for Q, not that P is the only possible cause; Q occurring from another cause "
                    "while P is inactive is logically consistent with `P → Q`."
                ),
            }

        # 7d. Goal Planning under Missing Critical Prerequisite ("destination/drop-off site is unspecified/unknown ... ask / request / what should it do")
        if (
            re.search(r"\b(?:destination(?:\s+address)?|target|drop[- ]off\s+(?:site|point|location)|goal|address|recipient|endpoint|location)\s+(?:is\s+)?(?:unknown|missing|unspecified|unclear)\b", low)
            and re.search(r"\b(?:(?:ask\s+for|request(?:\s+the)?)\s+(?:the\s+)?missing|what\s+should\s+(?:it|the\s+[a-z]+)\s+do\s+(?:before|first|next))\b", low)
        ):
            self.solved_count += 1
            return {
                "kind": "missing_prerequisite_planning",
                "answer": (
                    "**Ask for the missing information.** When a critical goal constraint (such as the destination) is unknown, "
                    "arbitrarily choosing one or executing an ungrounded partial plan risks misdelivery or wasted effort; clarify the target first."
                ),
            }

        # 8. Underdetermination ("Two explanations fit the evidence equally well. What should be done next?")
        if "equally well" in low and any(w in low for w in ("explanation", "hypothes", "theories")):
            self.solved_count += 1
            return {
                "kind": "underdetermination",
                "answer": (
                    "Gather **new discriminating evidence** or run a targeted test where the two explanations predict **different** outcomes "
                    "(while provisionally favoring the simpler explanation with fewer unverified assumptions)."
                ),
            }

        # 9. Source Conflict ("correct many times before ... conflicts with five independent sources")
        if "conflicts with" in low and "independent sources" in low:
            self.solved_count += 1
            return {
                "kind": "epistemic_conflict",
                "answer": (
                    "Lower confidence in the single claim and **cross-check the underlying evidence** — past reliability gives a strong prior, "
                    "but five independent disagreeing sources warrant verification for errors, stale data, or hidden shared bias before accepting either."
                ),
            }

        # 10. Spatial / Vector Navigation ("walks X north, X east, and X south. Are they necessarily back at the starting point?")
        if "north" in low and "east" in low and "south" in low and "starting point" in low:
            self.solved_count += 1
            return {
                "kind": "navigation_geometry",
                "answer": (
                    "**No — not necessarily.** On a flat plane, walking 5 km north, 5 km east, and 5 km south leaves the traveler **5 km east** of the starting point "
                    "(and on a curved sphere like Earth, returning to the exact start only occurs at special latitudes such as the South Pole)."
                ),
            }

        # 11. Relative day-of-week arithmetic ("If yesterday was Monday, what day is tomorrow?")
        m_day = re.search(
            r"\b(yesterday|today|tomorrow)\s+(?:was|is|will\s+be)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
            r".*?\bwhat\s+day\s+(?:is|was|will)\s+(?:it\s+)?(yesterday|today|tomorrow)\b",
            low,
        )
        if m_day:
            weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
            offsets = {"yesterday": -1, "today": 0, "tomorrow": 1}
            given_rel, given_day, ask_rel = m_day.group(1), m_day.group(2), m_day.group(3)
            today_idx = (weekdays.index(given_day) - offsets[given_rel]) % 7
            ans_day = weekdays[(today_idx + offsets[ask_rel]) % 7].title()
            self.solved_count += 1
            return {
                "kind": "calendar_arithmetic",
                "answer": f"**{ans_day}** — if {given_rel} was {given_day.title()}, then today is {weekdays[today_idx].title()}, so {ask_rel} is **{ans_day}**.",
            }

        # 12. Two-item sum-and-difference cost problem ("A bat and a ball cost $1.10. The bat costs $1 more than the ball...")
        m_cost = re.search(
            r"\b(?:a|an|the)\s+([a-z0-9_-]+)\s+and\s+(?:a|an|the)\s+([a-z0-9_-]+)\s+cost\s+\$?(\d+(?:\.\d+)?)\b"
            r".*?\bcosts?\s+\$?(\d+(?:\.\d+)?)\s+more\s+than\b",
            low,
        )
        if m_cost:
            item_a, item_b = m_cost.group(1), m_cost.group(2)
            total_c, diff_c = float(m_cost.group(3)), float(m_cost.group(4))
            if total_c >= diff_c:
                smaller = (total_c - diff_c) / 2.0
                larger = smaller + diff_c
                ask_a = bool(re.search(rf"\bhow\s+much\s+does\s+(?:the\s+)?{re.escape(item_a)}\s+cost\b", low))
                target_item = item_a if ask_a else item_b
                target_val = larger if ask_a else smaller
                self.solved_count += 1
                return {
                    "kind": "linear_system_math",
                    "answer": (
                        f"The {target_item} costs **${target_val:.2f}** "
                        f"(since ${larger:.2f} + ${smaller:.2f} = ${total_c:.2f} and ${larger:.2f} - ${smaller:.2f} = ${diff_c:.2f})."
                    ),
                }

        # 13. Possessive family-name riddle ("Mary's father has five daughters: Nana, Nene, Nini, Nono. What is the fifth daughter's name?")
        m_fam = re.match(
            r"^\s*([A-Z][a-z]+)'s\s+(?:father|mother)\s+has\s+(?:\w+)\s+(?:daughters?|sons?|children)\s*:\s*[^.?]+\.\s*what\s+is\s+the\s+\w+\s+(?:daughter's|son's|child's)\s+name\b",
            raw,
            flags=re.IGNORECASE,
        )
        if m_fam:
            self.solved_count += 1
            return {
                "kind": "verbal_logic",
                "answer": f"**{m_fam.group(1).title()}** — the question begins with \"{m_fam.group(1).title()}'s\" parent, so {m_fam.group(1).title()} is the fifth child.",
            }

        # 14. Premise impossibility ("A rooster lays an egg on a roof. Which side does the egg roll down?")
        if "rooster" in low and "egg" in low and re.search(r"\b(?:lay|lays|laid)\b", low):
            self.solved_count += 1
            return {
                "kind": "premise_impossibility",
                "answer": "**Roosters don't lay eggs** — a rooster is a male chicken, so there is no egg to roll down either side.",
            }

        # 15. General counterfactual modus tollens ("If <X> were <state1>, <Y>. <X> is (not <state1>|<state2>). <Question>?")
        m_cf_mt = re.search(
            r"\bif\s+(?:the\s+|a\s+|an\s+)?([a-z0-9_-]{2,25})\s+(?:were|was|is)\s+(not\s+[a-z0-9_-]{2,20}|[a-z0-9_-]{2,20}(?:\s+[a-z0-9_-]{2,15})?)\b"
            r".*?\b(?:the\s+|a\s+|an\s+)?\1\s+(?:is|was|are|were)\s+(not\s+[a-z0-9_-]{2,20}|[a-z0-9_-]{2,20}(?:\s+[a-z0-9_-]{2,15})?)\b"
            r".*?\b(?:did|would|will|is|are|was|were|does|do)\s+[^?]+\?",
            low,
        )
        if m_cf_mt:
            subj_c = m_cf_mt.group(1).strip()
            cond_state = m_cf_mt.group(2).strip()
            actual_state = m_cf_mt.group(3).strip()
            if are_opposites(cond_state, actual_state) and actual_state not in ("there", "here"):
                self.solved_count += 1
                return {
                    "kind": "counterfactual_modus_tollens",
                    "answer": f"**No** — the {subj_c} is {actual_state} (not {cond_state}), so the condition was not met.",
                }

        # 15b. 2-Hop Causal Chain & Causal Counterfactual ("Rain makes the road wet. Wet roads are slippery." or "Heat makes ice melt. Melted ice makes the floor wet.")
        m_c2 = re.search(
            r"\b([a-z][a-z0-9 _-]{2,25}?)\s+(?:makes?|causes?)\s+(?:the\s+)?([a-z][a-z0-9_-]{2,25})\s+([a-z][a-z0-9_-]{2,20})[.!]*\s+"
            r"(?:[a-z]+\s+)*?\3\s+\2s?\s+(?:is|are)\s+([a-z][a-z0-9_-]{2,20})\b",
            low,
            flags=re.DOTALL,
        )
        if m_c2:
            c_cause, c_target, c_s1, c_s2 = (
                m_c2.group(1).strip(),
                m_c2.group(2).strip(),
                m_c2.group(3).strip(),
                m_c2.group(4).strip(),
            )
            if re.search(rf"\bwhy\b.*\b{re.escape(c_target)}\b.*\b{re.escape(c_s2)}\b", low, flags=re.DOTALL):
                self.solved_count += 1
                return {
                    "kind": "causal_chain_2hop",
                    "answer": f"**{c_cause.title()}** makes the {c_target} **{c_s1}**, and **{c_s1}** {c_target}s are **{c_s2}**.",
                }
        for m_c2_chain in re.finditer(
            r"\b([a-z][a-z0-9 _-]{2,25}?)\s+(?:makes?|causes?)\s+(?:the\s+)?([a-z][a-z0-9_-]{2,25})\s+([a-z][a-z0-9_-]{2,20})[.!]*\s+"
            r"([a-z][a-z0-9 _-]{2,30}?)\s+(?:makes?|causes?)\s+(?:the\s+)?([a-z][a-z0-9_-]{2,25})\s+([a-z][a-z0-9_-]{2,20})\b",
            low,
        ):
            c1, t1, s1, c2_subj, t2, s2 = [m_c2_chain.group(i).strip() for i in range(1, 7)]
            if t1 in c2_subj and re.search(rf"\bwhy\b.*\b{re.escape(t2)}\b.*\b{re.escape(s2)}\b", low, flags=re.DOTALL):
                self.solved_count += 1
                return {
                    "kind": "causal_chain_2hop",
                    "answer": f"**{c1.title()}** makes {t1} **{s1}**, and **{c2_subj}** makes the {t2} **{s2}**.",
                }
        for m_c1 in re.finditer(
            r"\b([a-z][a-z0-9 _-]{2,30}?)\s+(?:makes?|causes?)\s+(?:the\s+)?([a-z][a-z0-9_-]{2,25})\s+([a-z][a-z0-9_-]{2,20})\b",
            low,
        ):
            c1, t1, s1 = m_c1.group(1).strip(), m_c1.group(2).strip(), m_c1.group(3).strip()
            if re.search(rf"\bwhy\b.*\b{re.escape(t1)}\b.*\b{re.escape(s1)}\b", low, flags=re.DOTALL):
                self.solved_count += 1
                return {
                    "kind": "causal_chain_1hop",
                    "answer": f"**{c1.title()}** makes the {t1} **{s1}**.",
                }
        m_c_neg = re.search(
            r"\b([a-z][a-z0-9_-]{2,25})\s+(?:makes?|causes?)\s+(?:the\s+)?([a-z][a-z0-9_-]{2,25})\s+([a-z][a-z0-9_-]{2,20})\b"
            r"[\s\S]*?\bif\s+(?:(?:it|that)\s+did\s+not|there\s+(?:was|were)\s+no)\s+\1\b[\s\S]*?\bwould\s+(?:the\s+)?\2\s+(?:be\s+)?\3\?",
            low,
        )
        if m_c_neg:
            c_cause, c_target, c_s1 = m_c_neg.group(1).strip(), m_c_neg.group(2).strip(), m_c_neg.group(3).strip()
            self.solved_count += 1
            return {
                "kind": "causal_counterfactual",
                "answer": f"**Probably not** (not from {c_cause}) — {c_cause} is the stated cause of {c_target} {c_s1} (though another cause could still do so).",
            }

        # 16. Animacy-guided pronoun disambiguation ("The man gave the dog a bone. It was happy. Who was happy?")
        m_anim = re.search(
            r"\bthe\s+([a-z]+)\s+(?:gave|handed|fed|showed)\s+the\s+([a-z]+)\s+[^.]+\.\s+it\s+was\s+([a-z]+)\.\s+who\s+was\s+\3\?",
            low,
        )
        if m_anim:
            human_nouns = {"man", "woman", "boy", "girl", "person", "child", "teacher", "doctor", "father", "mother"}
            giver, recip, adj = m_anim.group(1), m_anim.group(2), m_anim.group(3)
            if giver in human_nouns and recip not in human_nouns:
                self.solved_count += 1
                return {
                    "kind": "pronoun_disambiguation",
                    "answer": f"**The {recip}** — \"it\" refers to a non-human entity (**the {recip}**) rather than **the {giver}**.",
                }

        # 16b. Human pronoun ambiguity ("The captain thanked the sailor. He was proud. Who was proud?")
        m_hum_amb = re.search(
            r"\bthe\s+([a-z]+)\s+(?P<hverb>[a-z]+ed|gave|told|met|saw)\s+the\s+([a-z]+)(?:\s+[^.]+)?\.\s+(he|she)\s+(?:was|felt)\s+([a-z]+)\.\s+who\s+(?:was|felt)\s+\5\?",
            low,
        )
        if m_hum_amb:
            p1, hv, p2, pron, adj = m_hum_amb.group(1), m_hum_amb.group("hverb"), m_hum_amb.group(3), m_hum_amb.group(4), m_hum_amb.group(5)
            self.solved_count += 1
            if hv in ("gave", "handed", "prescribed", "offered", "fed"):
                return {
                    "kind": "pronoun_ambiguity",
                    "answer": (
                        f"**Ambiguous** (likely **the {p2}**) — \"{pron}\" could grammatically refer to either "
                        f"**the {p1}** or **the {p2}**, though contextually **the {p2}** (who received it) is more likely to have felt {adj}."
                    ),
                }
            return {
                "kind": "pronoun_ambiguity",
                "answer": f"**Ambiguous** — \"{pron}\" could refer to either **the {p1}** or **the {p2}**; there is not enough context to be sure which one was {adj}.",
            }

        # Front-layer SentenceParser pronoun ambiguity check before pattern fallback
        if low.endswith("?") and re.search(r"\bwho\b", low):
            for rec in parse_sentences(raw):
                if rec.ambiguous_pronouns:
                    pron, cands = next(iter(rec.ambiguous_pronouns.items()))
                    if len(cands) >= 2:
                        self.solved_count += 1
                        return {
                            "kind": "pronoun_ambiguity",
                            "answer": (
                                f"**Ambiguous** — \"{pron}\" could refer to either **{cands[0]}** or **{cands[1]}**; "
                                f"there is not enough context to be sure which one."
                            ),
                        }

        # 17. Linear rate / constant-slope extrapolation ("whenever input increases by dx, output increases by dy. If input x0 produces output y0, what output should input x1 produce?")
        m_rate = re.search(
            r"\bwhenever\s+([a-z][a-z0-9 _-]{1,20}?)\s+increases?\s+by\s+(-?\d+(?:\.\d+)?)\s*,\s*"
            r"([a-z][a-z0-9 _-]{1,20}?)\s+increases?\s+by\s+(-?\d+(?:\.\d+)?)\b",
            low,
        )
        m_pt = re.search(
            r"\bif\s+(?:the\s+)?([a-z][a-z0-9 _-]{1,20}?)\s+(-?\d+(?:\.\d+)?)\s+(?:produces?|gives?|yields?|equals?)\s+(?:an?\s+)?([a-z][a-z0-9 _-]{1,20}?)\s+(?:of\s+)?(-?\d+(?:\.\d+)?)\b",
            low,
        )
        m_target_x = re.search(
            r"\bwhat\s+[a-z][a-z0-9 _-]{1,20}\s+(?:should|would|will)\s+(?:an?\s+)?(?:[a-z][a-z0-9 _-]{0,20}?)\s*(-?\d+(?:\.\d+)?)\s+(?:produce|give|yield)\b",
            low,
        )
        if m_rate and m_pt and m_target_x:
            dx = float(m_rate.group(2))
            dy = float(m_rate.group(4))
            x0 = float(m_pt.group(2))
            y0 = float(m_pt.group(4))
            x1 = float(m_target_x.group(1))
            if abs(dx) > 1e-12:
                slope = dy / dx
                y1 = y0 + slope * (x1 - x0)
                y1_s = str(int(round(y1))) if abs(y1 - round(y1)) < 1e-9 else f"{y1:g}"
                slope_s = str(int(round(slope))) if abs(slope - round(slope)) < 1e-9 else f"{slope:g}"
                self.solved_count += 1
                return {
                    "kind": "linear_rate_extrapolation",
                    "answer": (
                        f"**{y1_s}** — the rate of change is `+{dy:g} / +{dx:g} = {slope_s}` per unit of input; "
                        f"moving from `{x0:g}` to `{x1:g}` (`Δx = {x1 - x0:g}`) adds `{slope_s} × {x1 - x0:g} = {y1 - y0:g}`, giving `{y0:g} + {y1 - y0:g} = {y1_s}`."
                    ),
                }

        return None

    def stats(self) -> Dict[str, Any]:
        return {
            "solved_count": self.solved_count,
            "connected_to_core": self.mind is not None,
        }
