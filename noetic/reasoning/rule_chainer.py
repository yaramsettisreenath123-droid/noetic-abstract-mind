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

    def infer_downstream(self, source_id: str, max_depth: int = 3) -> List[Dict[str, Any]]:
        """Forward-chain all reachable causal consequences up to max_depth."""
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
