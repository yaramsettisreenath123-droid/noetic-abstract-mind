"""
Offline English Grammar Analyzer & Explainer.

Provides pure-Python, zero-API, zero-LLM grammatical analysis of English
sentences (sentence type, tense/aspect, active/passive voice, parts of speech,
subject/predicate structure, and usage tips) plus clear human explanations of
English grammar rules and concepts.
"""

import re
from typing import Dict, List, Optional, Tuple


_PRONOUNS = {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "mine", "yours", "hers", "ours", "theirs",
    "this", "that", "these", "those", "who", "whom", "whose", "which", "what",
    "myself", "yourself", "himself", "herself", "itself", "ourselves", "themselves",
}

_DETERMINERS = {
    "a", "an", "the", "some", "any", "every", "each", "many", "much", "few",
    "several", "all", "both", "no", "neither", "either",
}

_AUX_VERBS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
}

_COMMON_VERBS = {
    "run", "runs", "ran", "walk", "walks", "walked", "go", "goes", "went", "gone",
    "make", "makes", "made", "take", "takes", "took", "taken", "give", "gives", "gave",
    "see", "sees", "saw", "seen", "know", "knows", "knew", "known", "think", "thinks", "thought",
    "say", "says", "said", "tell", "tells", "told", "write", "writes", "wrote", "written",
    "read", "reads", "speak", "speaks", "spoke", "spoken", "learn", "learns", "learned",
    "jump", "jumps", "jumped", "eat", "eats", "ate", "eaten", "sleep", "sleeps", "slept",
    "work", "works", "worked", "play", "plays", "played", "love", "loves", "loved",
    "like", "likes", "liked", "cause", "causes", "caused", "create", "creates", "created",
    "build", "builds", "built", "feel", "feels", "felt", "become", "becomes", "became",
}

_PREPOSITIONS = {
    "in", "on", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "over", "under", "across", "behind", "beside", "near", "of", "off",
}

_CONJUNCTIONS = {
    "and", "but", "or", "nor", "for", "yet", "so",
    "because", "although", "though", "while", "since", "unless", "until", "if", "when",
}

_COMMON_ADJECTIVES = {
    "good", "bad", "big", "small", "large", "tiny", "quick", "fast", "slow", "brown",
    "lazy", "happy", "sad", "bright", "dark", "new", "old", "young", "high", "low",
    "strong", "weak", "hot", "cold", "warm", "cool", "clear", "simple", "complex",
    "red", "blue", "green", "black", "white", "beautiful", "smart", "human", "natural",
}

_COMMON_ADVERBS = {
    "very", "really", "quite", "too", "always", "never", "often", "sometimes",
    "usually", "already", "still", "yet", "here", "there", "now", "then", "soon",
    "well", "fast", "hard",
}

_GRAMMAR_GUIDE: Dict[str, str] = {
    "noun": (
        "**Nouns** name a person, place, thing, quality, or idea (e.g., *doctor*, *London*, *book*, *curiosity*). "
        "They usually serve as the **subject** doing an action or the **object** receiving an action."
    ),
    "pronoun": (
        "**Pronouns** stand in for nouns so you don't have to repeat them (e.g., *I, you, she, they, it, who*). "
        "Example: Instead of *'Sarah read Sarah's book'*, we say *'Sarah read **her** book'*."
    ),
    "verb": (
        "**Verbs** express an action (*run, think, build*), an occurrence (*happen, become*), or a state of being (*is, seem, exist*). "
        "Every complete English sentence needs at least one finite verb."
    ),
    "adjective": (
        "**Adjectives** describe or modify nouns and pronouns, answering *which one?*, *what kind?*, or *how many?* "
        "(e.g., *a **bright** idea*, *the **lazy** dog*)."
    ),
    "adverb": (
        "**Adverbs** modify verbs, adjectives, or other adverbs — telling *how, when, where,* or *to what degree* "
        "(e.g., *she spoke **clearly***, *it was **very** fast*). Many end in **-ly**."
    ),
    "preposition": (
        "**Prepositions** show relationships in space, time, or direction between a noun and the rest of the sentence "
        "(e.g., *on the table, before noon, through the tunnel*)."
    ),
    "conjunction": (
        "**Conjunctions** connect words, phrases, or clauses. Coordinating conjunctions (*for, and, nor, but, or, yet, so*) "
        "join equal parts; subordinating conjunctions (*because, although, if, when*) link dependent ideas."
    ),
    "article": (
        "**Articles** (*a, an, the*) are determiners that mark whether a noun is general or specific: "
        "use **a** before consonant sounds (*a book*), **an** before vowel sounds (*an apple*), and **the** for something specific."
    ),
    "tense": (
        "**Verb Tense & Aspect** place an action in time: **Past** (*walked*), **Present** (*walk / walks*), and **Future** (*will walk*). "
        "Aspect adds texture — **Continuous** (*is walking* for ongoing action) and **Perfect** (*has walked* for completed action)."
    ),
    "voice": (
        "**Active vs. Passive Voice**: In **active voice**, the subject performs the action (*'The chef cooked the meal'*). "
        "In **passive voice**, the subject receives the action (*'The meal was cooked by the chef'*). Active voice is usually clearer and more direct."
    ),
    "subject": (
        "Every complete English clause has two core halves: the **Subject** (who or what the sentence is about) "
        "and the **Predicate** (the verb and everything that says what the subject does or is)."
    ),
    "agreement": (
        "**Subject-Verb Agreement** means a singular subject takes a singular verb (*'The dog **runs**'*), "
        "while a plural subject takes a plural verb (*'The dogs **run**'*)."
    ),
    "punctuation": (
        "**Punctuation** gives written English rhythm and structure: **periods (.)** end statements, **question marks (?)** end questions, "
        "**commas (,)** separate clauses or items, and **apostrophes (')** show possession (*Maya's*) or contractions (*don't*)."
    ),
    "grammar": (
        "**English Grammar** is the system of rules that turns words into clear meaning. It rests on four pillars:\n"
        "  1. **Parts of Speech** (nouns, verbs, adjectives, adverbs, pronouns, prepositions, conjunctions, articles)\n"
        "  2. **Word Order (SVO)**: English normally follows **Subject + Verb + Object** (*'Maya wrote a letter'*)\n"
        "  3. **Tense & Agreement**: Verbs match the subject's number and anchor the action in time\n"
        "  4. **Punctuation & Clauses**: Combining independent and dependent thoughts cleanly."
    ),
}


class EnglishGrammarAnalyzer:
    """Offline English sentence parser, POS tagger, and grammar explainer."""

    def tag_word(self, word: str, prev_word: Optional[str] = None) -> str:
        w = word.lower().strip(".,!?;:\"'()")
        if not w:
            return "punct"
        if w in _PRONOUNS:
            return "pronoun"
        if w in _DETERMINERS:
            return "determiner/article"
        if w in _AUX_VERBS:
            return "auxiliary verb"
        if w in _PREPOSITIONS:
            return "preposition"
        if w in _CONJUNCTIONS:
            return "conjunction"
        if w in _COMMON_ADVERBS or (w.endswith("ly") and len(w) > 4):
            return "adverb"
        if w in _COMMON_ADJECTIVES or w.endswith(("ous", "ful", "less", "able", "ible", "ive")):
            return "adjective"
        if w in _COMMON_VERBS or w.endswith(("ed", "ing")) or prev_word in _AUX_VERBS or prev_word == "to":
            return "verb"
        return "noun"

    def analyze_sentence(self, sentence: str) -> str:
        text = sentence.strip()
        if not text:
            return "Share an English sentence after `analyze grammar:` and I'll break down its structure!"

        # 1. Sentence type
        if text.endswith("?"):
            sent_type = "Interrogative (asks a question)"
        elif text.endswith("!"):
            sent_type = "Exclamatory (expresses strong feeling)"
        elif re.match(r"^(?:please\s+)?(?:open|close|take|give|read|write|check|tell|show|run|stop|go|let's)\b", text.lower()):
            sent_type = "Imperative (gives a command or request)"
        else:
            sent_type = "Declarative (states a fact or idea)"

        # 2. Tokenize and POS tag
        raw_tokens = re.findall(r"[A-Za-z0-9']+", text)
        tagged: List[Tuple[str, str]] = []
        prev = None
        for tok in raw_tokens:
            pos = self.tag_word(tok, prev)
            tagged.append((tok, pos))
            prev = tok.lower()

        # 3. Tense & Voice heuristics
        low_words = [t.lower() for t in raw_tokens]
        if any(w in ("will", "shall") for w in low_words) or "going to" in text.lower():
            tense = "Future"
        elif any(w in ("was", "were", "had", "did") for w in low_words) or any(w.endswith("ed") for w in low_words):
            tense = "Past"
        else:
            tense = "Present"

        if any(w.endswith("ing") for w in low_words) and any(w in ("am", "is", "are", "was", "were", "be") for w in low_words):
            tense += " Continuous"
        elif any(w in ("have", "has", "had") for w in low_words):
            tense += " Perfect"

        is_passive = bool(
            re.search(r"\b(?:is|are|was|were|be|been)\s+\w+(?:ed|en|t)\b(?:\s+by\b)?", text.lower())
        )
        voice = "Passive Voice (subject receives the action)" if is_passive else "Active Voice (subject performs the action)"

        # 4. Subject & Predicate split around first verb
        verb_idx = next((i for i, (_, pos) in enumerate(tagged) if "verb" in pos), None)
        if verb_idx is not None and verb_idx > 0:
            subject_phrase = " ".join(w for w, _ in tagged[:verb_idx])
            predicate_phrase = " ".join(w for w, _ in tagged[verb_idx:])
        else:
            subject_phrase = tagged[0][0] if tagged else "N/A"
            predicate_phrase = " ".join(w for w, _ in tagged[1:]) if len(tagged) > 1 else "N/A"

        # 5. Grammar quick checks
        tips = []
        if not text[0].isupper():
            tips.append("Start the sentence with a capital letter.")
        if text[-1] not in ".!?":
            tips.append("End the sentence with terminal punctuation (`.`, `?`, or `!`).")
        for i in range(len(low_words) - 1):
            if low_words[i] == "a" and low_words[i + 1][0] in "aeiou":
                tips.append(f"Use **'an'** instead of **'a'** before vowel-starting word *'{raw_tokens[i + 1]}'*.")
            elif low_words[i] == "an" and low_words[i + 1][0] not in "aeiouh":
                tips.append(f"Use **'a'** instead of **'an'** before consonant-starting word *'{raw_tokens[i + 1]}'*.")
        if not tips:
            tips.append("Grammar, capitalization, and article usage look clean!")

        pos_lines = ", ".join(f"**{w}** (*{p}*)" for w, p in tagged[:16])
        return (
            f"📝 **English Grammar Breakdown:**\n"
            f"  • **Sentence Type:** {sent_type}\n"
            f"  • **Tense / Aspect:** {tense}\n"
            f"  • **Voice:** {voice}\n"
            f"  • **Subject:** `{subject_phrase}` | **Predicate:** `{predicate_phrase}`\n"
            f"  • **Parts of Speech:** {pos_lines}\n"
            f"  • **Grammar Check:** {' '.join(tips)}"
        )

    def explain_topic(self, query_lower: str) -> Optional[str]:
        """Return a clear offline explanation if the user is asking about an English grammar topic."""
        alias_map = {
            "noun": "noun", "nouns": "noun",
            "pronoun": "pronoun", "pronouns": "pronoun",
            "verb": "verb", "verbs": "verb",
            "adjective": "adjective", "adjectives": "adjective",
            "adverb": "adverb", "adverbs": "adverb",
            "preposition": "preposition", "prepositions": "preposition",
            "conjunction": "conjunction", "conjunctions": "conjunction",
            "article": "article", "articles": "article", "determiner": "article",
            "tense": "tense", "tenses": "tense", "past tense": "tense", "present tense": "tense", "future tense": "tense",
            "passive voice": "voice", "active voice": "voice",
            "subject": "subject", "predicate": "subject", "clause": "subject",
            "subject verb agreement": "agreement", "subject-verb agreement": "agreement",
            "punctuation": "punctuation", "comma": "punctuation", "semicolon": "punctuation", "apostrophe": "punctuation",
            "english grammar": "grammar", "grammar": "grammar", "english language": "grammar",
        }
        for phrase, key in sorted(alias_map.items(), key=lambda x: len(x[0]), reverse=True):
            if re.search(rf"\b{re.escape(phrase)}\b", query_lower):
                return _GRAMMAR_GUIDE[key]
        return None

    def parse_question_structure(self, text: str) -> Dict[str, Optional[str]]:
        """
        Use English grammar rules to identify what a sentence is asking:
        question_kind ('yes_no', 'what_is', 'why', 'how', 'statement'),
        grammatical_subject, main_verb, and grammatical_object.
        """
        clean = re.sub(r"^(?:do\s+you\s+think\s+(?:that\s+)?|can\s+you\s+tell\s+me\s+)", "", text.lower().strip()).strip(" ?!.")
        # Why / How first (so "how is X like Y" is never misparsed as yes/no)
        if clean.startswith("why "):
            return {"question_kind": "why", "subject": clean[4:].strip(), "verb": None, "object": None}
        if clean.startswith("how "):
            return {"question_kind": "how", "subject": clean[4:].strip(), "verb": None, "object": None}

        # Yes/No copula: "is india a country" / "india is a country?" (after stripping "do you think")
        m_yn = re.match(r"^(?:is|are|was|were)\s+(.+?)\s+(?:is\s+)?(?:an?|the)?\s*([a-z0-9\s]+)$", clean)
        if not m_yn and ("?" in text or "do you think" in text.lower()):
            m_yn = re.match(r"^([a-z0-9\s]+?)\s+(?:is|are|was|were)\s+(?:an?|the)?\s*([a-z0-9\s]+)$", clean)
        if m_yn:
            return {
                "question_kind": "yes_no",
                "subject": m_yn.group(1).strip(),
                "verb": "is",
                "object": m_yn.group(2).strip(),
            }
        # What is / What are
        m_what = re.match(r"^what\s+(?:is|are)\s+(?:an?|the)?\s*(.+)$", clean)
        if m_what:
            return {
                "question_kind": "what_is",
                "subject": m_what.group(1).strip(),
                "verb": "is",
                "object": None,
            }

        # General SVO split using POS tagger
        tokens = re.findall(r"[A-Za-z0-9']+", clean)
        prev = None
        tagged = []
        for tok in tokens:
            pos = self.tag_word(tok, prev)
            tagged.append((tok, pos))
            prev = tok
        v_idx = next((i for i, (_, p) in enumerate(tagged) if "verb" in p), None)
        if v_idx is not None and 0 < v_idx < len(tagged) - 1:
            return {
                "question_kind": "statement" if "?" not in text else "question",
                "subject": " ".join(w for w, _ in tagged[:v_idx]),
                "verb": tagged[v_idx][0],
                "object": " ".join(w for w, _ in tagged[v_idx + 1:]),
            }
        return {"question_kind": "question" if "?" in text else "statement", "subject": clean, "verb": None, "object": None}
