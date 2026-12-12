"""
Offline Grammar-Aware Trigram + Bigram Sentence Synthesizer.

Builds a smoothed trigram/bigram transition model from locally cached
Human-Like-DPO and DailyDialog corpora in pure Python, enabling fresh
sentence composition without any LLMs or external APIs.
"""

from collections import defaultdict
import random
import re
from typing import Dict, List, Optional, Tuple


class OfflineSentenceSynthesizer:
    """Pure-Python trigram + bigram backoff sentence generator."""

    def __init__(self, max_sentences: int = 1500):
        self.trigrams: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        self.transitions: Dict[str, List[str]] = defaultdict(list)
        self.starters: List[str] = []
        self._trained = False
        self._max_sentences = max_sentences

    def train_from_texts(self, texts: List[str]) -> int:
        count = 0
        for raw in texts:
            if count >= self._max_sentences:
                break
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if len(s.split()) >= 4]
            for s in sents:
                tokens = re.findall(r"[A-Za-z0-9']+|[.,!?]", s)
                if len(tokens) < 4:
                    continue
                self.starters.append(tokens[0])
                for i in range(len(tokens) - 1):
                    self.transitions[tokens[i].lower()].append(tokens[i + 1])
                    if i + 2 < len(tokens):
                        self.trigrams[(tokens[i].lower(), tokens[i + 1].lower())].append(tokens[i + 2])
                count += 1
        self._trained = count > 0
        return count

    def synthesize_sentence(self, seed_word: Optional[str] = None, max_words: int = 18, rng_seed: Optional[int] = None) -> Optional[str]:
        if not self._trained or not self.starters:
            return None
        rng = random.Random(rng_seed)
        curr = seed_word.lower() if (seed_word and seed_word.lower() in self.transitions) else rng.choice(self.starters)
        out = [curr.capitalize()]
        prev: Optional[str] = None

        for _ in range(max_words - 1):
            cands = (
                self.trigrams.get((prev.lower(), curr.lower()))
                if prev is not None else None
            ) or self.transitions.get(curr.lower())
            if not cands:
                break
            nxt = rng.choice(cands)
            if nxt in (".", "!", "?"):
                out[-1] = out[-1] + nxt
                break
            elif nxt == ",":
                out[-1] = out[-1] + ","
            else:
                out.append(nxt)
            prev = curr
            curr = nxt

        sent = " ".join(out).strip()
        if sent and sent[-1] not in ".!?":
            sent += "."
        return sent
