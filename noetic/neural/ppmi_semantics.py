"""
Offline Distributional Semantics via Positive Pointwise Mutual Information (PPMI).

Learns mathematical word-to-word semantic associations directly from local
corpora (DailyDialog, Human-Like-DPO, Persona-Chat, and Semantic Lattice labels)
using pure-Python sparse co-occurrence counts and PPMI weighting — zero LLMs.
"""

from collections import Counter, defaultdict
import math
import re
from typing import Dict, List, Tuple


_PPMI_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on",
    "at", "for", "with", "and", "or", "but", "it", "this", "that", "i", "you",
    "my", "your", "me", "we", "they", "he", "she", "do", "did", "does", "so",
}


class PPMISemanticSpace:
    """Sparse PPMI distributional word vector space trained offline."""

    def __init__(self, window: int = 3):
        self.window = window
        self.word_counts: Counter = Counter()
        self.cooc_counts: Dict[str, Counter] = defaultdict(Counter)
        self.total_pairs: int = 0
        self.ppmi_vectors: Dict[str, Dict[str, float]] = {}
        self.norms: Dict[str, float] = {}
        self._trained = False

    def _tokenize(self, text: str) -> List[str]:
        return [
            w for w in re.findall(r"[a-z]{3,}", text.lower())
            if w not in _PPMI_STOP
        ]

    def train(self, documents: List[str]) -> int:
        for doc in documents:
            toks = self._tokenize(doc)
            for i, w in enumerate(toks):
                self.word_counts[w] += 1
                start = max(0, i - self.window)
                end = min(len(toks), i + self.window + 1)
                for j in range(start, end):
                    if i == j:
                        continue
                    ctx = toks[j]
                    self.cooc_counts[w][ctx] += 1
                    self.total_pairs += 1

        if self.total_pairs == 0:
            return 0

        total_words = sum(self.word_counts.values())
        self.ppmi_vectors.clear()
        self.norms.clear()

        for w, ctx_map in self.cooc_counts.items():
            if self.word_counts[w] < 2:
                continue
            p_w = self.word_counts[w] / total_words
            vec: Dict[str, float] = {}
            for ctx, count in ctx_map.items():
                if count < 1 or self.word_counts[ctx] < 2:
                    continue
                p_wc = count / self.total_pairs
                p_c = self.word_counts[ctx] / total_words
                pmi = math.log2((p_wc + 1e-12) / (p_w * p_c + 1e-12))
                if pmi > 0:
                    vec[ctx] = pmi
            if vec:
                norm = math.sqrt(sum(v * v for v in vec.values()))
                self.ppmi_vectors[w] = vec
                self.norms[w] = norm

        self._trained = len(self.ppmi_vectors) > 0
        return len(self.ppmi_vectors)

    def word_similarity(self, w1: str, w2: str) -> float:
        w1, w2 = w1.lower(), w2.lower()
        if w1 == w2:
            return 1.0
        v1 = self.ppmi_vectors.get(w1)
        v2 = self.ppmi_vectors.get(w2)
        if not v1 or not v2:
            return 0.0
        dot = sum(val * v2[k] for k, val in v1.items() if k in v2)
        denom = self.norms[w1] * self.norms[w2]
        return round(dot / denom, 4) if denom > 0 else 0.0

    def most_similar(self, word: str, top_k: int = 5) -> List[Tuple[str, float]]:
        w = word.lower()
        if w not in self.ppmi_vectors:
            return []
        scored = []
        for other in self.ppmi_vectors:
            if other == w:
                continue
            sim = self.word_similarity(w, other)
            if sim > 0.05:
                scored.append((other, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def phrase_similarity(self, phrase_a: str, phrase_b: str) -> float:
        toks_a = self._tokenize(phrase_a)
        toks_b = self._tokenize(phrase_b)
        if not toks_a or not toks_b:
            return 0.0
        sims = []
        for wa in toks_a[:5]:
            best = max((self.word_similarity(wa, wb) for wb in toks_b[:5]), default=0.0)
            sims.append(best)
        return round(sum(sims) / len(sims), 4) if sims else 0.0
