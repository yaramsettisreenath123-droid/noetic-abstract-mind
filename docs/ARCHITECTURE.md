# Noetic Abstract Mind — System Architecture

This document describes the core packages and runtime data flow of **Noetic Abstract Mind** (`noetic/`).

## High-Level Cognitive Loop

```text
User Input
   │
   ▼
NoeticMind.converse()                      [noetic/core.py]
   │
   ▼
PromptFirstPipeline.run()                  [noetic/reasoning/prompt_first_pipeline.py]
   ├── Security & Influence Gate           [noetic/language/security_gate.py]
   ├── Executive goal + attention budget   [noetic/executive.py]
   ├── Prompt decomposition & frame        [noetic/language/]
   ├── Executive subsystem selection       [noetic/executive.py]
   ├── NaturalLanguageCortex.converse()    [noetic/language/nlu.py]
   │     ├── Discourse & Follow-up Router  [noetic/language/dialogue_router.py]
   │     ├── SemanticLattice + Spreading   [noetic/memory/]
   │     ├── WorldStateModel & Governance  [noetic/world_model.py]
   │     └── Reasoning & Synthesis         [noetic/reasoning/, noetic/abstract_thinking/]
   ├── Response candidate proposal         [noetic/working_context.py]
   ├── Dual critics + executive selection [noetic/reasoning/cognitive_critic.py, noetic/executive.py]
   └── Shared working-context update       [noetic/working_context.py]
   │
   ▼
Response + State Persistence              [noetic/storage/persistence.py]
```

The belief store (`noetic/beliefs.py`) sits beside the world-state claim ledger:
world-state claims track evidence for retrieved knowledge, while beliefs track the
single currently trusted value for functional relations (creator, location,
category) plus its revision history.


## Core Packages

| Package / File | Responsibility |
| --- | --- |
| `noetic/core.py` | `NoeticMind` orchestrator: initializes memory, reasoning, NLU, workspace, beliefs, working context, persistence, and `converse()`. |
| `noetic/executive.py` | `ExecutiveController`: attention budgets, subsystem selection, goal/subgoal supervision, and post-answer belief consistency checks. |
| `noetic/beliefs.py` | `BeliefStore`: confidence/source/evidence records, functional-value revision, supersession chains, contradiction log, and snapshots. |
| `noetic/working_context.py` | `WorkingContext`: the bounded shared state for goals, beliefs, facts, constraints, active entities, dialogue state, retrieved knowledge, planned actions, decisions, response candidates, and the active design session. |
| `noetic/design_session.py` | Requirement-tracked design sessions: captures requirements, checks each added feature, reviews violations, and splits one pasted multi-step block into ordered steps. |
| `noetic/workspace.py` | `GlobalWorkspace`, `CognitiveBus`, `GoalHierarchy`, `AttentionManager`, `CuriosityEngine`, `StrategyAdapter`, and `form_abstract_concepts`. |
| `noetic/world_model.py` | `WorldStateModel`: tracks observations, claims, evidence provenance, feedback updates, and confidence. |
| `noetic/memory/` | `SemanticLattice` (`semantic_lattice.py`), `AssociativeNetwork` (`associative_network.py`), `SpreadingActivation` (`spreading_activation.py`), `MemoryGovernance` (`governance.py`), and `ConceptNode` (`models.py`). |
| `noetic/language/` | `NaturalLanguageCortex` (`nlu.py`), `retrieval_filter.py`, `dialogue_router.py`, `qa_index.py`, `context_window.py`, `nlg.py`, `synthesizer.py`, `verbalizer.py`, and `persona_memory.py`. |
| `noetic/reasoning/` | `tribrid_core.py`, `rule_chainer.py`, `fol_engine.py`, `bayesian_updater.py`, `opinion_engine.py`, `thought_synthesizer.py`, `autonomous_decision.py`, `offline_calculator.py`. |
| `noetic/abstract_thinking/` | `analogy_engine.py`, `conceptual_blender.py`, `deep_abstractor.py`, `gist_extractor.py`. |
| `noetic/understanding/` | `ast_parser.py`, `semantic_parser.py`, `grammar_analyzer.py`, `code_debugger_generator.py`, `sandbox.py`, `autonomous_understanding.py`. |
| `noetic/simulation/` | `world.py` and `executable_math_sim.py` for local simulation and verification. |
| `noetic/ingestion/` | `dataset_hub.py`, `dataset_graph_adapter.py`, and `data_api.py` for loading structured/unstructured corpora into the graph and indices. |
| `noetic/storage/persistence.py` | Local state serialization and reload across restarts. |
| `noetic/ui/` | `desktop_app.py` and `server.py` for the local desktop/web interface. |
| `noetic/application_builder.py` & `noetic/app_archetypes.py` | Scaffolding and inspection of local generated apps under `noetic_apps/`. |

### Turn-state and response flow

Subsystems may still use focused handlers, but they do not have final authority
over the user-visible answer. The NLU submits a `ResponseCandidate` to
`WorkingContext`; the prompt-first pipeline then runs the cognitive critic and
executive belief-consistency check before recording the selected response.
NLU dialogue state, tracked design constraints, capability claims, and active
entities are also mirrored into the same bounded context, making the turn's
inputs and decisions inspectable in one place. This is an incremental
orchestration refactor: existing reasoning, retrieval, and planning modules
remain in place.

Explicit world-state, forecast, and online-lookup requests are routed from the
active NLU into `analyze_intent_and_requirements()` and
`retrieve_reason_answer()` before general fallback handlers. Users can also
record a claim with “remember that …” and inspect its evidence with
“explain belief: …”; these responses still pass through the shared candidate,
critic, and executive-selection flow.

The core now owns one central turn dispatcher at
`NoeticMind.dispatch_user_turn()`. The prompt-first pipeline calls that
dispatcher before using `NaturalLanguageCortex`; it handles world-state,
forecast, online lookup, and functional belief operations, then preserves the
NLU's dedicated handlers as the general language fallback. `mind.nlu` aliases
`mind.language`, so the NLU, workspace, world model, beliefs, critics,
executive, and response pipeline share the same `NoeticMind` instance.

Associative recall is not a general answer fallback: graph topics must be
explicitly mentioned before the NLU returns a domain-specific match, and
persona-dialogue retrieval is skipped for information requests. The working
context retains the prior response candidate's evidence so “show the facts you
used” reports the actual previous retrieval (or explicitly reports that none
was recorded), rather than searching unrelated dialogue text.
After critic and executive review, the pipeline also rejects final answers
without sufficient overlap with the active request; it falls back to an
explicit uncertainty response instead of returning an unrelated reasoning or
retrieval candidate. Short comparative follow-ups reuse recent explicit
comparison premises through the core relational reasoner.
