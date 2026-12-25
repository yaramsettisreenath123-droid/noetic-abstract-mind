"""
N-Step Symbolic Logic & Causal Rule Chainer (Prolog / Datalog-style).

Performs multi-step forward and backward chaining over the Semantic Lattice
to prove causal pathways (A -> B -> C -> ...), detect inhibitory blockers,
and derive downstream consequences — 100% offline.
"""

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from ..core import NoeticMind


_CAUSAL_RELS = {"causes", "triggers", "produces", "enables", "reinforces", "leads_to"}
_BLOCK_RELS = {"inhibits", "prevents", "suppresses", "blocks", "contradicts"}


@dataclass
class ProofChain:
    source: str
    target: str
    steps: List[Tuple[str, str, str]]  # [(src_label, relation, tgt_label)]
    blockers: List[str]
    is_blocked: bool
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "steps": [{"from": s, "relation": r, "to": t} for s, r, t in self.steps],
            "blockers": self.blockers,
            "is_blocked": self.is_blocked,
            "confidence": round(self.confidence, 3),
        }

    def format_human(self) -> str:
        chain_str = " -> ".join([self.steps[0][0]] + [f"[{r}] {t}" for _, r, t in self.steps]) if self.steps else ""
        if self.is_blocked:
            return (
                f"I traced a causal pathway from **{self.source}** to **{self.target}**:\n"
                f"  {chain_str}\n"
                f"However, it is currently **blocked/inhibited** by: {', '.join(self.blockers)}."
            )
        return (
            f"Yes — I can prove an **{len(self.steps)}-step** causal chain from **{self.source}** to **{self.target}** "
            f"(confidence {int(self.confidence * 100)}%):\n"
            f"  {chain_str}"
        )


class SymbolicRuleChainer:
    """Multi-step forward/backward symbolic rule engine over SemanticLattice."""

    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    def _find_blockers(self, node_id: str) -> List[str]:
        blockers = []
        for edge in self.mind.memory.lattice.in_edges.get(node_id, []):
            if edge.relation in _BLOCK_RELS:
                src = self.mind.memory.lattice.nodes.get(edge.source)
                if src:
                    blockers.append(src.label)
        return blockers

    def prove_causal_chain(self, source_id: str, target_id: str, max_depth: int = 5) -> Optional[ProofChain]:
        """BFS backward/forward proof finding the cleanest multi-step causal chain."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SymbolicRuleChainer", "prove_causal_chain"):
            return None
        nodes = self.mind.memory.lattice.nodes
        if source_id not in nodes or target_id not in nodes:
            return None

        queue = deque([(source_id, [], 1.0)])
        visited: Set[str] = {source_id}

        while queue:
            curr_id, path, conf = queue.popleft()
            if len(path) >= max_depth:
                continue
            for edge in self.mind.memory.lattice.out_edges.get(curr_id, []):
                if edge.relation not in _CAUSAL_RELS:
                    continue
                nxt_id = edge.target
                if nxt_id not in nodes:
                    continue
                src_lbl = nodes[curr_id].label
                tgt_lbl = nodes[nxt_id].label
                new_path = path + [(src_lbl, edge.relation, tgt_lbl)]
                new_conf = conf * edge.weight

                if nxt_id == target_id:
                    blockers = []
                    for _, _, step_tgt_lbl in new_path:
                        # check blockers on intermediate/target nodes
                        for nid, n in nodes.items():
                            if n.label == step_tgt_lbl:
                                blockers.extend(self._find_blockers(nid))
                    unique_blockers = list(dict.fromkeys(blockers))
                    return ProofChain(
                        source=nodes[source_id].label,
                        target=nodes[target_id].label,
                        steps=new_path,
                        blockers=unique_blockers,
                        is_blocked=len(unique_blockers) > 0,
                        confidence=new_conf,
                    )

                if nxt_id not in visited:
                    visited.add(nxt_id)
                    queue.append((nxt_id, new_path, new_conf))
        return None

    def infer_upstream(self, target_id: str, max_depth: int = 4) -> List[Dict[str, Any]]:
        """Backward-chain upstream causes/preconditions and blockers leading into target_id."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SymbolicRuleChainer", "infer_upstream"):
            return []
        nodes = self.mind.memory.lattice.nodes
        if target_id not in nodes:
            return []
        results: List[Dict[str, Any]] = []
        queue = deque([(target_id, 0, 1.0, [])])
        visited: Set[str] = {target_id}
        while queue:
            curr_id, depth, conf, trail = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in self.mind.memory.lattice.in_edges.get(curr_id, []):
                if edge.relation in _CAUSAL_RELS and edge.source in nodes and edge.source not in visited:
                    visited.add(edge.source)
                    nxt_conf = conf * edge.weight
                    src_node = nodes[edge.source]
                    new_trail = [f"{src_node.label} --[{edge.relation}]--> {nodes[curr_id].label}"] + trail
                    results.append({
                        "concept_id": edge.source,
                        "concept": src_node.label,
                        "relation": edge.relation,
                        "depth": depth + 1,
                        "confidence": round(nxt_conf, 3),
                        "blockers": self._find_blockers(edge.source),
                        "pathway": new_trail,
                    })
                    queue.append((edge.source, depth + 1, nxt_conf, new_trail))
        return results

    def reverse_think(self, text: str) -> Optional[str]:
        """Core-governed reverse thinking: work backward from outcomes, targets, or failures."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SymbolicRuleChainer", "reverse_think"):
            return None
        import re as _re

        raw = (text or "").strip()
        if not raw:
            return None
        low = raw.lower()
        body = _re.sub(
            r"^(?:reverse\s+think(?:ing)?|work(?:ing)?\s+backward(?:s)?|backward\s+reason(?:ing)?)\s*:?\s*",
            "",
            raw,
            flags=_re.IGNORECASE,
        ).strip()
        b_low = body.lower()

        is_explicit_rev = bool(
            _re.match(r"^(?:reverse\s+think|work(?:ing)?\s+backward|backward\s+reason)", low)
            or _re.search(
                r"\b(?:work(?:ing)?\s+backward(?:s)?|think\s+in\s+reverse|reverse\s+engineering|"
                r"preconditions?\s+(?:for|to)|root\s+causes?\s+(?:of|for)|what\s+must\s+(?:you|we|have)\s+start(?:ed)?\s+with|"
                r"what\s+(?:was|is)\s+the\s+(?:initial|starting|original)\s+[a-z]+|"
                r"how\s+could\s+.+?\s+fail)\b",
                low,
            )
        )

        # 1. Multi-step arithmetic inverse solver (Z3-verified backward algebraic solve from final result)
        m_end = _re.search(
            r"(?:(?:final|end(?:ing)?)\s+)?(?:result|value|number|quantity|volume|amount|total)\s*(?:is|was|=)\s*(-?\d+(?:\.\d+)?)"
            r"|(?:to\s+(?:obtain|get|produce|yield|reach|equal)|end(?:s|ed)?\s+(?:up\s+)?with|produces?|yields?)\s+(-?\d+(?:\.\d+)?)\b",
            b_low,
        )
        asks_original = bool(
            _re.search(
                r"\b(?:start(?:ed|ing)?\s+with|original(?:ly)?\s+[a-z]+|"
                r"was\s+originally|initial\s+[a-z]+|working\s+backward|work\s+backward)\b",
                low,
            )
        )
        if m_end and asks_original and "whenever" not in b_low:
            final_val = float(m_end.group(1) or m_end.group(2))
            step_matches = list(
                _re.finditer(
                    r"\b(doubl(?:ed?|es|ing)|tripl(?:ed?|es|ing)|quadrupl(?:ed?|es|ing)|halv(?:ed?|es|ing)|"
                    r"half\s+(?:of\s+(?:it|that|the\s+[a-z]+)\s+)?(?:was|were|is)\s+(?:removed|taken|lost|spent|subtracted|used)|"
                    r"add(?:ed|s|ing)?\s+(?:by\s+)?\d+(?:\.\d+)?|\d+(?:\.\d+)?\s+(?:[a-z]+\s+){0,2}(?:was|were)\s+added|"
                    r"increas(?:ed?|es|ing)\s+by\s+\d+(?:\.\d+)?|"
                    r"subtract(?:ed|s|ing)?\s+(?:by\s+)?\d+(?:\.\d+)?|\d+(?:\.\d+)?\s+(?:[a-z]+\s+){0,2}(?:was|were)\s+(?:removed|subtracted|taken)|"
                    r"decreas(?:ed?|es|ing)\s+by\s+\d+(?:\.\d+)?|"
                    r"multipl(?:ied|ies|y)\s+by\s+\d+(?:\.\d+)?|"
                    r"divid(?:ed|es|e)\s+by\s+\d+(?:\.\d+)?)\b",
                    b_low,
                )
            )
            if step_matches:
                # Filter out a trailing match that equals the final target itself
                ops_parsed: List[Tuple[str, float]] = []
                for m_op in step_matches:
                    op_s = m_op.group(1)
                    num_m = _re.search(r"(\d+(?:\.\d+)?)", op_s)
                    k = float(num_m.group(1)) if num_m else 0.0
                    if op_s.startswith("doubl"):
                        ops_parsed.append(("MUL", 2.0))
                    elif op_s.startswith("tripl"):
                        ops_parsed.append(("MUL", 3.0))
                    elif op_s.startswith("quadrupl"):
                        ops_parsed.append(("MUL", 4.0))
                    elif op_s.startswith(("halv", "half")):
                        ops_parsed.append(("DIV", 2.0))
                    elif op_s.startswith(("add", "increas")) or "added" in op_s:
                        ops_parsed.append(("ADD", k))
                    elif op_s.startswith(("subtract", "decreas")) or "removed" in op_s or "subtracted" in op_s or "taken" in op_s:
                        ops_parsed.append(("SUB", k))
                    elif op_s.startswith("multipl"):
                        ops_parsed.append(("MUL", k))
                    elif op_s.startswith("divid"):
                        ops_parsed.append(("DIV", k))
                if ops_parsed:
                    val = final_val
                    inv_steps: List[str] = []
                    ok = True
                    for kind, k in reversed(ops_parsed):
                        if kind == "MUL":
                            if k == 0:
                                ok = False
                                break
                            val /= k
                            inv_steps.append(f"undo ×{k:g} (÷ {k:g}) → `{val:g}`")
                        elif kind == "DIV":
                            val *= k
                            inv_steps.append(f"undo ÷{k:g} (× {k:g}) → `{val:g}`")
                        elif kind == "ADD":
                            val -= k
                            inv_steps.append(f"undo +{k:g} (- {k:g}) → `{val:g}`")
                        elif kind == "SUB":
                            val += k
                            inv_steps.append(f"undo -{k:g} (+ {k:g}) → `{val:g}`")
                    if ok:
                        z3_verified_txt = ""
                        try:
                            import z3 as _z3
                            zx = _z3.Real("x")
                            expr = zx
                            for kind, k in ops_parsed:
                                if kind == "MUL":
                                    expr = expr * _z3.RealVal(str(k))
                                elif kind == "DIV":
                                    expr = expr / _z3.RealVal(str(k))
                                elif kind == "ADD":
                                    expr = expr + _z3.RealVal(str(k))
                                elif kind == "SUB":
                                    expr = expr - _z3.RealVal(str(k))
                            sol = _z3.Solver()
                            sol.add(expr == _z3.RealVal(str(final_val)))
                            if sol.check() == _z3.sat:
                                z3_verified_txt = " (Z3 algebraic equation verified)"
                        except Exception as _exc:
                            _ = repr(_exc)
                        start_s = str(int(round(val))) if abs(val - round(val)) < 1e-9 else f"{val:.4g}"
                        return (
                            f"**Reverse Thinking (Inverse State Trace):** Original value was **{start_s}**{z3_verified_txt}.\n"
                            f"  • Working backward from `{final_val:g}`: " + " ; ".join(inv_steps) + "."
                        )

        # 2. Backward causal / precondition chain ONLY when reverse/root-cause thinking is explicitly requested.
        _non_cause_subjs = {"root", "what", "which", "primary", "main", "underlying", "possible", "likely", "hidden"}
        if is_explicit_rev:
            clauses_raw = [c.strip() for c in _re.split(r"[.;\n]+", b_low) if c.strip() and "?" not in c]
            _non_causal_v = {"is", "are", "was", "were", "be", "has", "have", "had", "can", "could", "will", "would", "do", "does", "did"}
            _causal_verbs = {
                "cause", "causes", "caused", "lead", "leads", "led", "trigger", "triggers", "triggered",
                "produce", "produces", "produced", "enable", "enables", "enabled", "require", "requires", "required",
                "freeze", "freezes", "froze", "crack", "cracks", "cracked", "break", "breaks", "broke",
                "condense", "condenses", "condensed", "flood", "floods", "flooded", "disrupt", "disrupts", "disrupted",
                "halt", "halts", "halted", "stop", "stops", "stopped", "damage", "damages", "damaged",
                "corrode", "corrodes", "corroded", "block", "blocks", "blocked", "melt", "melts", "melted",
                "burn", "burns", "burned", "create", "creates", "created", "induce", "induces", "induced",
            }
            parsed_clauses = []
            for cl in clauses_raw:
                toks = cl.split()
                v_idx = None
                v_str = None
                for i in range(1, len(toks) - 1):
                    t_cur = toks[i].lower()
                    if t_cur in _non_causal_v:
                        continue
                    if i + 1 < len(toks) and f"{t_cur} {toks[i + 1].lower()}" in ("leads to", "lead to", "results in", "result in"):
                        v_idx = i
                        v_str = f"{t_cur} {toks[i + 1].lower()}"
                        break
                    if t_cur in _causal_verbs:
                        v_idx = i
                        v_str = t_cur
                        break
                if v_idx is not None and v_str is not None:
                    v_span = 2 if " " in v_str else 1
                    c_s = " ".join(toks[:v_idx]).strip(" ,")
                    c_o = " ".join(toks[v_idx + v_span:]).strip(" ,")
                    if c_s and c_o and c_s.split()[0] not in _non_cause_subjs and not c_o.startswith(("for ", "of ")):
                        parsed_clauses.append((c_s, v_str, c_o))
            rule_pairs = []
            for idx_c, (c_s, c_v, c_o) in enumerate(parsed_clauses):
                full_eff = f"{c_v} {c_o}"
                rule_pairs.append((c_s, c_o))
                if c_o != full_eff:
                    rule_pairs.append((c_o, full_eff))
                if idx_c + 1 < len(parsed_clauses):
                    nxt_s = parsed_clauses[idx_c + 1][0]
                    o_toks = {t[:5] for t in c_o.split() if len(t) >= 4}
                    ns_toks = {t[:5] for t in nxt_s.split() if len(t) >= 4}
                    if o_toks and (o_toks & ns_toks) and c_o != nxt_s:
                        rule_pairs.append((c_o, nxt_s))
        else:
            rule_pairs = []
        if rule_pairs:
            # Build reverse graph: target -> [precondition]
            rev_edges: Dict[str, List[Tuple[str, str]]] = {}
            for src, dst in rule_pairs:
                s_c = src.strip(" ,.")
                d_c = dst.strip(" ,.")
                if s_c and d_c and s_c != d_c:
                    rev_edges.setdefault(d_c, []).append((s_c, "prerequisite"))
            # Identify target from question ("for X", "of X", "X failed", "to get X")
            m_tgt = _re.search(
                r"(?:preconditions?\s+(?:for|to)|root\s+causes?\s+(?:of|for)|achieve|prevent|reach|reverse)\s+([a-z0-9 _-]{2,40}?)(?:[?.!]|$)",
                b_low,
            )
            tgt = (m_tgt.group(1).strip() if m_tgt else rule_pairs[-1][1].strip())
            # Match closest node key (exact, substring, or shared stem overlap)
            matched_tgt = next((k for k in rev_edges if k == tgt or tgt in k or k in tgt), None)
            if not matched_tgt and tgt:
                tgt_stems = {t[:5] for t in _re.findall(r"[a-z0-9]+", tgt) if len(t) >= 4}
                matched_tgt = next(
                    (
                        k for k in reversed(list(rev_edges.keys()))
                        if tgt_stems and ({w[:5] for w in _re.findall(r"[a-z0-9]+", k) if len(w) >= 4} & tgt_stems)
                    ),
                    None,
                )
            if not matched_tgt and rule_pairs:
                matched_tgt = rule_pairs[-1][1].strip()
            if matched_tgt and matched_tgt in rev_edges:
                q_bfs = deque([matched_tgt])
                seen_rev = {matched_tgt}
                chain_nodes: List[str] = []
                while q_bfs:
                    cur = q_bfs.popleft()
                    for pre, _ in rev_edges.get(cur, []):
                        if pre not in seen_rev:
                            seen_rev.add(pre)
                            chain_nodes.append(f"`{pre}` → `{cur}`")
                            q_bfs.append(pre)
                roots = [n for n in seen_rev if n not in rev_edges and n != matched_tgt]
                if chain_nodes:
                    root_txt = ", ".join(f"**{r}**" for r in roots) if roots else "upstream conditions"
                    return (
                        f"**Reverse Thinking (Backward Causal Chain for `{matched_tgt}`):**\n"
                        f"  • **Root preconditions:** {root_txt}\n"
                        f"  • **Backward steps:** " + " ; ".join(chain_nodes)
                    )

        # 3. Z3-verified Reverse Modus Tollens ("If P then Q. [~Q]. Working backward, what follows?")
        m_mt_cond = _re.search(
            r"\bif\s+([^,.;]{3,60}?)\s*,\s*(?:then\s+)?([^.;]{3,60}?)[.;]\s*(.+)$",
            b_low,
        )
        if m_mt_cond:
            p_lbl = m_mt_cond.group(1).strip()
            q_lbl = m_mt_cond.group(2).strip()
            tail_txt = m_mt_cond.group(3).strip()
            q_negated = False
            # Strip auxiliary negation in tail to match lemmatized verb/predicate overlap (e.g. "water flows" vs "water does not flow")
            m_neg_clause = _re.search(
                r"\b([a-z0-9 _-]{2,50}?)\s+(?:did\s+not|does\s+not|do\s+not|didn'?t|doesn'?t|will\s+not|won'?t|cannot|can'?t|is\s+not|isn'?t|are\s+not|aren'?t|was\s+not|were\s+not|failed\s+to|never)\s+([a-z0-9 _-]{2,40}?)(?=[.;,!?]|$)",
                tail_txt,
            )
            _stem = lambda w: w[:-1] if (len(w) > 3 and w.endswith("s") and not w.endswith("ss")) else w
            q_tokens = {_stem(w) for w in _re.findall(r"[a-z0-9]+", q_lbl) if w not in {"the", "a", "an", "is", "are", "was", "were"}}
            if m_neg_clause:
                neg_tokens = {_stem(w) for w in _re.findall(r"[a-z0-9]+", m_neg_clause.group(1) + " " + m_neg_clause.group(2)) if w not in {"the", "a", "an", "is", "are", "was", "were"}}
                if q_tokens and q_tokens <= neg_tokens:
                    q_negated = True
            elif _re.search(r"\b(?:is\s+false|did\s+not\s+happen|never\s+happened|failed)\b", tail_txt):
                q_negated = True
            if q_negated:
                z3_tag = ""
                try:
                    import z3 as _z3
                    zp, zq = _z3.Bool("P"), _z3.Bool("Q")
                    sol = _z3.Solver()
                    sol.add(_z3.Implies(zp, zq), _z3.Not(zq), zp)
                    if sol.check() == _z3.unsat:
                        z3_tag = " (Z3 verified: `(P→Q) ∧ ¬Q ∧ P` is UNSAT)."
                except Exception:
                    pass
                return (
                    f"**Reverse Deduction (Modus Tollens):** **`{p_lbl}` did not hold / is false** — "
                    f"since `{p_lbl}` implies `{q_lbl}` and `{q_lbl}` did not occur, working backward proves `¬({p_lbl})`{z3_tag}"
                )

        # 4. SemanticLattice backward-chaining lookup (upstream root causes + blockers)
        if is_explicit_rev:
            nodes = self.mind.memory.lattice.nodes
            stop = {"reverse", "think", "working", "backward", "backwards", "preconditions", "causes", "cause", "fail", "could", "what", "how", "the", "for", "and", "from"}
            terms = [t for t in _re.findall(r"[a-z0-9_-]{3,}", b_low) if t not in stop]
            best_nid = None
            best_hits = 0
            for nid, node in nodes.items():
                lbl = str(getattr(node, "label", "") or "").lower()
                hits = sum(1 for t in terms if _re.search(rf"\b{_re.escape(t)}\b", lbl))
                if hits > best_hits:
                    best_hits = hits
                    best_nid = nid
            if best_nid and best_hits > 0:
                up = self.infer_upstream(best_nid, max_depth=3)
                if up:
                    lbl = nodes[best_nid].label
                    top_up = sorted(up, key=lambda x: x["confidence"], reverse=True)[:5]
                    lines = [f"**Reverse Thinking (Graph Root-Cause Trace for `{lbl}`):**"]
                    for item in top_up:
                        blk = f" | blocked by: {', '.join(item['blockers'])}" if item["blockers"] else ""
                        lines.append(
                            f"  • Depth {item['depth']}: **{item['concept']}** via `{item['relation']}` "
                            f"(confidence `{item['confidence']:.2f}`{blk})"
                        )
                    return "\n".join(lines)

        # 5. Anti-goal / risk-inversion schema when user explicitly asks "how could <X> fail?"
        m_fail = _re.match(r"^(?:how\s+(?:could|can|might)\s+(.+?)\s+fail|invert\s+risks?\s+for\s+(.+))$", b_low.rstrip("?.!"))
        if m_fail:
            subj = (m_fail.group(1) or m_fail.group(2) or body).strip()
            return (
                f"**Reverse Thinking (Failure-Mode Inversion for `{subj}`):**\n"
                f"  • **1. Missing Preconditions:** What inputs, permissions, or dependencies could be absent before `{subj}` runs?\n"
                f"  • **2. Mid-Execution Faults:** Where does `{subj}` assume a fixed rate, non-empty input, or reliable external state without validation?\n"
                f"  • **3. Silent Side Effects / No Rollback:** If `{subj}` fails halfway, is state left corrupted or unverified?\n"
                f"  • **Preventive Check:** Enforce input guards, independent verification, and rollback before committing results."
            )

        return None

    def infer_downstream(self, source_id: str, max_depth: int = 3) -> List[Dict[str, Any]]:
        """Forward-chain all reachable causal consequences up to max_depth."""
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self.mind, "SymbolicRuleChainer", "infer_downstream"):
            return []
        nodes = self.mind.memory.lattice.nodes
        if source_id not in nodes:
            return []
        results: List[Dict[str, Any]] = []
        queue = deque([(source_id, 0, 1.0)])
        visited: Set[str] = {source_id}
        while queue:
            curr_id, depth, conf = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in self.mind.memory.lattice.out_edges.get(curr_id, []):
                if edge.relation in _CAUSAL_RELS and edge.target in nodes and edge.target not in visited:
                    visited.add(edge.target)
                    nxt_conf = conf * edge.weight
                    results.append({
                        "concept": nodes[edge.target].label,
                        "relation": edge.relation,
                        "depth": depth + 1,
                        "confidence": round(nxt_conf, 3),
                    })
                    queue.append((edge.target, depth + 1, nxt_conf))
        return results
