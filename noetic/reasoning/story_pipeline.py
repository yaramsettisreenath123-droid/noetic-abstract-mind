"""Unified Story Understanding, Ownership Transfer, and Second-Order Theory-of-Mind Pipeline."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .false_belief import solve_false_belief

_AGENT_PAT = r"[A-Z][a-z]+(?:'[A-Za-z]+)?"
_DET_PAT = r"(?:the|a|an|his|her|their|my|its)"
_OBJ_PAT = r"[a-z][a-z0-9_-]*(?:\s+[a-z][a-z0-9_-]*)?"


def _clean_obj(raw_obj: str) -> str:
    s = re.sub(rf"^{_DET_PAT}\s+", "", (raw_obj or "").strip(), flags=re.IGNORECASE)
    return s.strip(" .!?,;:").lower()


class OwnershipTransferReasoner:
    """Tracks multi-hop ownership/possession transfers across any entities and objects."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind

    _GIVE_DITRANS = re.compile(
        rf"\b(?P<giver>{_AGENT_PAT}|[Hh]e|[Ss]he|[Tt]hey)\s+"
        r"(?P<verb>gave|gives|handed|hands|lent|lends|passed|passes|sold|sells|gifted|gifts|transferred|transfers|sent|sends)\s+"
        rf"(?P<recip>{_AGENT_PAT}|[Hh]im|[Hh]er|[Tt]hem)\s+"
        rf"(?:{_DET_PAT}\s+)?(?P<obj>{_OBJ_PAT})(?=\s*[.,;!?\n]|$)",
    )
    _GIVE_PREP = re.compile(
        rf"\b(?P<giver>{_AGENT_PAT}|[Hh]e|[Ss]he|[Tt]hey)\s+"
        r"(?P<verb>gave|gives|handed|hands|lent|lends|passed|passes|sold|sells|gifted|gifts|transferred|transfers|sent|sends)\s+"
        rf"(?:{_DET_PAT}\s+)?(?P<obj>{_OBJ_PAT})\s+to\s+(?P<recip>{_AGENT_PAT}|[Hh]im|[Hh]er|[Tt]hem)"
        r"(?:,\s*who\s+(?:later\s+)?(?P<rel_verb>gave|gives|handed|hands|lent|lends|passed|passes|sold|sells)\s+"
        rf"(?:{_DET_PAT}\s+|it\s+)?to\s+(?P<rel_recip>{_AGENT_PAT}))?(?=\s*[.,;!?\n]|$)",
    )
    _POSSESS = re.compile(
        rf"\b(?P<holder>{_AGENT_PAT})\s+(?:has|had|owns|owned|holds|held|keeps|kept)\s+"
        rf"(?:{_DET_PAT}\s+)?(?P<obj>{_OBJ_PAT})(?=\s*[.,;!?\n]|$)",
    )

    def solve(self, text: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if self._mind is None or not ensure_core_cycle(self._mind, "OwnershipTransferReasoner", "solve"):
            return None
        raw = (text or "").strip()
        if not raw or "?" not in raw:
            return None
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
        holders: Dict[str, str] = {}
        history: Dict[str, List[Tuple[str, str, str]]] = {}
        last_agent: Optional[str] = None
        last_obj: Optional[str] = None

        def _res_agent(tok: str) -> str:
            t = (tok or "").strip()
            tl = t.lower()
            if tl in {"he", "she", "they"} and last_agent:
                return last_agent
            return t

        initial_owner: Dict[str, str] = {}

        for s in sents:
            if s.endswith("?"):
                continue
            # Handle possessive intro first so "Arun owned a guitar. He gave it to Dev..." binds He -> Arun
            mp = self._POSSESS.search(s)
            if mp:
                holder = mp.group("holder").strip()
                obj_p = _clean_obj(mp.group("obj"))
                if obj_p:
                    holders[obj_p] = holder
                    initial_owner.setdefault(obj_p, holder)
                    history.setdefault(obj_p, [])
                    last_agent = holder
                    last_obj = obj_p
            for pat in (self._GIVE_PREP, self._GIVE_DITRANS):
                m = pat.search(s)
                if m:
                    giver = _res_agent(m.group("giver"))
                    recip = m.group("recip").strip()
                    obj = _clean_obj(m.group("obj"))
                    if obj in {"it", "them", "that", "one"} and last_obj:
                        obj = last_obj
                    if obj:
                        history.setdefault(obj, [])
                        initial_owner.setdefault(obj, giver)
                        holders[obj] = recip
                        history[obj].append((giver, recip, m.group("verb").lower()))
                        last_agent = recip
                        last_obj = obj
                        if pat is self._GIVE_PREP and m.groupdict().get("rel_recip"):
                            r2 = m.group("rel_recip").strip()
                            holders[obj] = r2
                            history[obj].append((recip, r2, (m.group("rel_verb") or "gave").lower()))
                            last_agent = r2
                        break

        if not history:
            return None

        q_sents = [s for s in sents if s.endswith("?")]
        if not q_sents:
            return None
        q = q_sents[-1].lower()

        def _match_obj(q_text: str) -> Optional[str]:
            for obj in holders:
                if re.search(rf"\b{re.escape(obj)}\b", q_text):
                    return obj
            if len(holders) == 1:
                return next(iter(holders))
            return last_obj if last_obj in holders else None

        obj = _match_obj(q)
        if not obj:
            return None
        chain = history.get(obj, [])
        cur = holders.get(obj)

        orig = initial_owner.get(obj) or (chain[0][0] if chain else cur)
        asks_orig = bool(re.search(r"\b(?:originally|initially|first)\b", q))
        asks_now = bool(re.search(r"\bwho\s+(?:currently\s+|now\s+|presently\s+)?(?:has|owns|holds|possesses)\b", q) or re.search(r"\bowns\s+it\s+now\b", q))

        if asks_orig and asks_now and orig and cur:
            seq = [chain[0][0]] + [step[1] for step in chain] if chain else [cur]
            return f"**{orig}** owned the {obj} originally, and **{cur}** owns it now (transfer chain: {' → '.join(seq)})."

        if asks_now:
            if chain:
                seq = [chain[0][0]] + [step[1] for step in chain]
                return f"**{cur}** has the {obj} now (transfer chain: {' → '.join(seq)})."
            if cur:
                return f"**{cur}** has the {obj}."

        if asks_orig and orig:
            return f"**{orig}** originally had the {obj}."

        m_before = re.search(r"\bwho\s+had\s+(?:the\s+)?[a-z0-9 _-]+\s+before\s+([A-Z][a-z]+)\b", q_sents[-1])
        if m_before and chain:
            target_p = m_before.group(1).strip().lower()
            for giver, recip, _v in chain:
                if recip.lower() == target_p:
                    return f"**{giver}** had the {obj} before {recip}."

        return None


class NestedToMReasoner:
    """Second-order Theory of Mind: tracks what Agent A thinks Agent B believes."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind

    def solve(self, text: str) -> Optional[str]:
        from ..cognitive_architecture import ensure_core_cycle

        if self._mind is None or not ensure_core_cycle(self._mind, "NestedToMReasoner", "solve"):
            return None
        raw = (text or "").strip()
        if not raw or "?" not in raw:
            return None
        m_nested = re.search(
            r"\bwhere\s+(?:does|would|will)\s+(?P<obs>[A-Z][a-z]+)\s+(?:think|believe)\s+"
            r"(?P<target>[A-Z][a-z]+)\s+(?:will\s+look|thinks|believes)\b"
            r"(?:\s+(?:for\s+)?(?:the\s+)?(?P<obj>[a-z][a-z0-9_-]*(?:\s+[a-z][a-z0-9_-]*)?))?",
            raw,
            re.IGNORECASE,
        )
        if not m_nested:
            return None
        obs = m_nested.group("obs").strip().title()
        target = m_nested.group("target").strip().title()
        obj_hint = (m_nested.group("obj") or "").strip().lower()

        # Reuse first-order false-belief state to inspect target's belief vs observer's awareness
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip() and not s.strip().endswith("?")]
        story = " ".join(sents)
        if not story:
            return None
        target_q = f"{story} Where will {target} look" + (f" for the {obj_hint}?" if obj_hint else "?")
        target_ans = solve_false_belief(target_q, mind=self._mind)
        if not target_ans:
            return None

        # Check if observer saw target leave or was absent during target's action
        m_told_target = re.search(
            rf"\b(?:tells|told|informs|informed)\s+{re.escape(target)}\b",
            story,
            re.IGNORECASE,
        )
        m_obs_left = re.search(
            rf"\b{re.escape(obs)}\s+(?:left|leaves|was\s+away)\b",
            story,
            re.IGNORECASE,
        )
        if m_told_target and not m_obs_left:
            return (
                f"**{obs}** knows {target} was informed, so **{obs}** thinks **{target}** "
                f"will look in the updated location: {target_ans}"
            )
        return (
            f"**{obs}** expects **{target}** to act on {target}'s own belief: {target_ans}"
        )


class StoryUnderstandingPipeline:
    """Unified story pipeline connecting OwnershipTransfer, NestedToM, and FalseBelief to Core."""

    def __init__(self, mind: Any = None) -> None:
        self._mind = mind
        self.ownership = OwnershipTransferReasoner(mind=mind)
        self.nested_tom = NestedToMReasoner(mind=mind)
        self.stories_processed: int = 0

    def run(self, text: str) -> Optional[Tuple[str, str, float]]:
        from ..cognitive_architecture import ensure_core_cycle

        if not ensure_core_cycle(self._mind, "StoryUnderstandingPipeline", "run"):
            return None
        raw = (text or "").strip()
        if not raw:
            return None

        nested_ans = self.nested_tom.solve(raw)
        if nested_ans:
            self.stories_processed += 1
            return nested_ans, "nested_theory_of_mind", 0.92

        own_ans = self.ownership.solve(raw)
        if own_ans:
            self.stories_processed += 1
            return own_ans, "ownership_transfer", 0.94

        fb_ans = solve_false_belief(raw, mind=self._mind)
        if fb_ans:
            self.stories_processed += 1
            return fb_ans, "false_belief_story", 0.94

        return None

    def stats(self) -> Dict[str, Any]:
        return {"stories_processed": self.stories_processed}
