"""
Offline Persona-Chat Conversational Memory (from AlekseyKorshuk/persona-chat).

Loads locally cached human-to-human dialogues from `noetic/data/persona_chat_cache.json`
and retrieves natural, empathetic human replies using an inverted token/bigram index —
100% offline with zero LLMs and zero external APIs.
"""

from collections import defaultdict
import json
import os
import re
from typing import Dict, List, Optional, Set, Tuple


_CHAT_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "to", "of",
    "in", "on", "at", "for", "with", "and", "or", "but", "it", "this", "that",
    "i", "you", "my", "your", "me", "do", "did", "does", "so", "just", "really", "very",
    "what", "who", "how", "why", "when", "where", "like", "know", "think", "going", "doing",
}


class PersonaChatMemory:
    """
    Fast offline conversational retrieval engine backed by local Persona-Chat data.
    """

    def __init__(
        self,
        cache_path: Optional[str] = None,
        dailydialog_path: Optional[str] = None,
        human_dpo_path: Optional[str] = None,
    ):
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
        self.cache_path = cache_path or os.path.join(data_dir, "persona_chat_cache.json")
        self.dailydialog_path = dailydialog_path or os.path.join(data_dir, "dailydialog_cache.json")
        self.human_dpo_path = human_dpo_path or os.path.join(data_dir, "human_like_dpo_cache.json")
        self.human_intuition_path = os.path.join(data_dir, "human_intuition_dialogue_cache.json")
        self.turns: List[Dict[str, object]] = []
        self.personalities: List[List[str]] = []
        self.inverted_index: Dict[str, List[int]] = defaultdict(list)
        self._turn_tokens: List[Set[str]] = []
        self._loaded = False

        if os.path.exists(self.cache_path):
            self._load_cache(self.cache_path, source="persona_chat")
        if os.path.exists(self.dailydialog_path):
            self._load_cache(self.dailydialog_path, source="dailydialog")
        if os.path.exists(self.human_dpo_path):
            self._load_cache(self.human_dpo_path, source="human_like_dpo")
        if os.path.exists(self.human_intuition_path):
            self._load_cache(self.human_intuition_path, source="human_intuition")

    def _tokenize(self, text: str) -> Set[str]:
        words = re.findall(r"[a-z0-9']+", text.lower())
        return {w for w in words if w not in _CHAT_STOPWORDS and len(w) > 1}

    def _clean_human_sentence(self, text: str) -> str:
        # Clean spacing before punctuation common in Persona-Chat ("dogs . i love them !")
        cleaned = re.sub(r"\s+([.,!?;:])", r"\1", text.strip())
        cleaned = re.sub(r"\bi\b", "I", cleaned)
        cleaned = re.sub(r"\bi'm\b", "I'm", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bi've\b", "I've", cleaned, flags=re.IGNORECASE)
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]
        return cleaned

    def _load_cache(self, path: str, source: str = "persona_chat") -> None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            rows = [data] if isinstance(data, dict) else data
            for row in rows:
                pers = row.get("personality", [])
                if pers:
                    self.personalities.append(pers)
                for t in row.get("turns", []):
                    prompt = (t.get("prompt") or "").strip()
                    reply = (t.get("reply") or "").strip()
                    if not prompt or not reply:
                        continue
                    toks = self._tokenize(prompt)
                    if not toks:
                        continue
                    idx = len(self.turns)
                    self.turns.append({
                        "prompt": prompt,
                        "reply": reply,
                        "source": source,
                        "act": t.get("act"),
                        "emotion": t.get("emotion"),
                    })
                    self._turn_tokens.append(toks)
                    for tok in toks:
                        self.inverted_index[tok].append(idx)
            self._loaded = True
        except Exception:
            pass

    @property
    def is_loaded(self) -> bool:
        return self._loaded and len(self.turns) > 0

    def find_natural_reply(self, user_text: str, min_score: float = 0.44) -> Optional[Tuple[str, float]]:
        """
        Retrieve a natural human conversational reply from offline Persona-Chat / DailyDialog
        only when there is strong multi-word relevance (preventing random off-topic replies).
        """
        if not self.is_loaded:
            return None

        q_tokens = self._tokenize(user_text)
        if len(q_tokens) < 2:
            return None

        candidate_hits: Dict[int, int] = defaultdict(int)
        for tok in q_tokens:
            for idx in self.inverted_index.get(tok, ()):
                candidate_hits[idx] += 1

        if not candidate_hits:
            return None

        best_idx = -1
        best_score = 0.0
        for idx, overlap in candidate_hits.items():
            if overlap < 2:
                continue
            t_tokens = self._turn_tokens[idx]
            union_size = len(q_tokens | t_tokens)
            if union_size == 0:
                continue
            jaccard = overlap / union_size
            # Bonus for matching a high fraction of user's content words + preference for curated Human-Like-DPO & DailyDialog prose
            coverage = overlap / len(q_tokens)
            src = self.turns[idx].get("source")
            quality_bonus = 0.06 if src == "human_like_dpo" else (0.04 if src == "dailydialog" else 0.0)
            score = 0.55 * jaccard + 0.45 * coverage + quality_bonus
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx >= 0 and best_score >= min_score:
            reply = self._clean_human_sentence(str(self.turns[best_idx]["reply"]))
            return reply, round(best_score, 3)
        return None
