# NLU, Retrieval Filtering, and Dialogue Routing

This document covers the `noetic/language/` pipeline that turns raw user utterances into grounded cognitive operations and clean responses.

## Module Breakdown

- **`noetic/language/nlu.py` (`NaturalLanguageCortex`)**
  - Entry point: `converse(user_text: str) -> str`.
  - Maintains `self.context_window` (`ContextWindowManager`), `self.dialogue_history`, `self.active_topics`, and `self.dialogue_state`.
  - Handles text normalization, tokenization, domain scoping, concept grounding (`ground_concepts`), teaching/relation parsing, personal memory, direct QA lookup, and fallback synthesis.
- **`noetic/language/retrieval_filter.py`**
  - `is_metadata_node(node)`: filters internal provenance/ontology nodes (`provenance`, `epistemic_evidence`, `dataset_catalog`, `internal_system`, and prefixes such as `evidence_`, `belief_`, `src_`, `sem_`, `ast_fn_`, `arch_`).
  - `is_direct_qa_excluded(lower)`: ensures meta-queries, personal queries, and decomposition follow-ups (`"one by one"`, `"explain each"`, `"break it down"`) bypass raw `qa_index` interception.
  - `sanitize_qa_text(text)`: strips internal wrappers such as `From what I recall in my memory:`, `Q: ... A: ...`, `[FACT | ...]`, and trailing `(Wikipedia (...))` tags.
  - `arbitrate_candidate(...)`: rejects known dataset prompt leaks and zero-subject-overlap answers on definitional queries.
- **`noetic/language/dialogue_router.py`**
  - `handle_discourse_followup(cortex, text, lower)`:
    - Elaboration (`"why"`, `"what makes you think that"`)
    - Examples (`"give example"`, `"for example"`)
    - Disagreement (`"i disagree"` → updates `WorldStateModel` feedback)
    - Compound topic decomposition (`"explain one by one"`, `"explain each"`, `"break it down"` using `dialogue_state["pending_items"]` or splitting compound topic labels on `,`, `&`, or `and`)
    - Conversational hedges (`"ok maybe"`, `"fair enough"`, `"alright"`)
    - Multi-entity comparisons (`"who would win ..."`)
    - Clarifications (`"it's X not Y"`)
  - Single-value functional facts (creator, location, category) are mirrored into
    `mind.beliefs` when stated or corrected. Questions such as
    `"who created X"`, `"where does X live"`, and `"what are X"` consult the
    belief store when no legacy turn-local map has the answer, so corrections
    survive later turns and context reloads.
  - `handle_software_focus_followup(cortex, text, lower)`: keeps debugging follow-ups (`"fix that"`, `"not working"`) locked onto an active `software_development` task in `workspace.current_task`.
- **`noetic/language/qa_index.py` & `noetic/language/context_window.py`**
  - `qa_index.py`: indexes seeded Q&A, software corpus items, and learned conversational pairs for fast similarity lookup.
  - `context_window.py`: accumulates multi-turn situation state (goals, constraints, recent turns).

## `dialogue_state` Schema

```python
{
    "topic": Optional[str],        # Active ConceptNode label
    "subject": Optional[str],      # Active conversational subject
    "mode": str,                   # e.g. "general", "elaboration", "example", "debate"
    "last_reply": str,             # Truncated previous assistant reply
    "pending_items": List[str],    # Sub-topics extracted from compound labels for "explain one by one"
}
```

## Guidelines for Extending `nlu.py`

1. Put new retrieval/contamination guards in `retrieval_filter.py`, not inline in `converse()`.
2. Put new conversational follow-up handlers in `dialogue_router.py` so `converse()` remains a thin coordinator.
3. Always pass retrieved QA strings through `sanitize_qa_text()` and `arbitrate_candidate()` before returning them to the user.
