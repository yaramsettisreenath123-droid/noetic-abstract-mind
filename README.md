# Noetic Abstract Mind

A cognitive AI core built around **non-linear human-like abstract thinking**, **brain-inspired associative memory**, **self-aware metacognition**, **Tree + Graph dual knowledge representation**, and a **Tribrid Reasoning Engine**.

Unlike linear token-by-token reasoning chains (`A -> B -> C`), Noetic Abstract Mind thinks through **spreading activation resonance**, **vertical abstraction climbing**, **cross-domain structural analogies**, **conceptual blending**, and **abductive/inductive/deductive hypothesis synthesis**, while tracking every internal cognitive shift inside itself.

---

## Core Architecture

```mermaid
flowchart TD
    Input[Sensory Cue / Observation] --> WM[Working Memory Buffer]
    WM -->|Hebbian Plasticity| Lattice[(Tree & Graph Semantic Lattice)]
    Input --> Spread[Spreading Activation Engine]
    Spread <--> Lattice

    Lattice -->|Vertical Climb| Gist[Gist & Archetype Extractor]
    Lattice -->|Lateral Isomorphism| Analogy[Structure-Mapping Analogy Engine]
    Analogy --> Blend[Conceptual Blender]

    Spread --> Tribrid[Tribrid Reasoning Core]
    Gist --> Tribrid
    Tribrid --> Abduce[Abduction: Generate Hypotheses]
    Tribrid --> Induce[Induction: Generalize Schemas]
    Tribrid --> Deduce[Deduction: Check Consistency]

    WM -.->|Telemetry| Meta[Metacognitive Monitor]
    Lattice -.->|Entropy & Dissonance| Meta
    Tribrid -.->|Belief Shifts| Meta
    Analogy -.->|Insight Events| Meta
```

---

## Key Capabilities

1. **Brain-Like Data Storing & Retrieval (`noetic/memory/`)**
   - **Working Memory Buffer**: Capacity-constrained focus pool (`7 ± 2` items). Co-active concepts automatically wire together via **Hebbian learning** (*"neurons that fire together, wire together"*).
   - **Episodic Memory**: Context-stamped experiential traces linking focal concepts and emotional valence.
   - **Tree + Graph Semantic Lattice**: Combines vertical taxonomic abstraction trees (`SENSORY -> CATEGORICAL -> SCHEMA -> ARCHETYPE`) with lateral multi-relational graphs (`causes`, `triggers`, `inhibits`, `analogous_to`, `contradicts`).
   - **Spreading Activation Retrieval**: Non-linear associative recall where activation energy radiates across graph links and produces super-linear resonance when multiple pathways converge.

2. **Internal State Awareness / Metacognition (`noetic/metacognition/`)**
   - Observes **what changes are happening inside the AI** in real time (`CognitiveEvent` stream).
   - Computes live **Cognitive Load**, **Internal Entropy** (convergent vs. divergent thought), and **Cognitive Dissonance** (when conflicting concepts fire simultaneously).
   - Generates human-readable self-reflection narratives and an audit trail of internal transitions.

3. **Tribrid Reasoning Core (`noetic/reasoning/`)**
   - **Abductive**: Traces backward along causal and resonant associative pathways to invent candidate explanations for surprising observations.
   - **Inductive**: Climbs the concept tree across multiple instances to synthesize shared invariants and generalized schemas.
   - **Deductive**: Validates candidate hypotheses against graph constraints, taxonomic lineage, and inhibitory/contradictory edges.

4. **Non-Linear Abstract Thinking (`noetic/abstract_thinking/`)**
   - **Structure-Mapping Analogy Engine**: Discovers deep cross-domain isomorphisms (e.g., *Immune System* <-> *Zero-Trust Network Defense*, *Solar System* <-> *Rutherford-Bohr Atom*) based on relational topology and structural roles rather than surface similarity.
   - **Gist Extractor**: Strips domain-specific surface attributes to isolate transferable archetypes.
   - **Conceptual Blender**: Merges two distant mental spaces via a generic space to produce emergent counterfactual concepts.

5. **Human Language Cortex (`noetic/language/`) & Seeded Knowledge (`noetic/data/`)**
   - **Natural Language Understanding & Grounding**: Maps everyday English phrases, synonyms, and questions onto concepts in the Tree + Graph lattice and routes them through spreading activation, analogy discovery, conceptual blending, and Tribrid reasoning.
   - **Conversational Learning**: Recognizes declarative statements like `"remember that X causes Y"` or `"X contradicts Y"`, encoding new concepts/synapses and reporting the resulting internal state shifts.
   - **Multi-Domain Knowledge Seed**: Preloads 45+ interconnected concepts across 8 domains (*human anatomy, immunology, neuroscience, cybersecurity, physics, ecology, economics, psychology*) under 5 universal archetypes.

6. **Human Anatomy & Physiology Cognitive Subsystem (`noetic/data/anatomy_seed.py`)**
   - **Anatomical Hierarchical Tree**: Organism (`Human Anatomical Organism`) -> Organ Systems -> Organs -> Microscopic functional units (`Nephrons`, `Alveoli`, `Vascular Tree`, `Heart Myocardium`, `Central Nervous System`, `Hepatic Sinusoids`).
   - **Brain Anatomy & Memory**: Includes hippocampus, entorhinal and prefrontal cortices, neocortex, thalamus, amygdala, cerebellum, basal ganglia, and brainstem, with cautious relationships for encoding, consolidation, retrieval, and abstraction. The model treats memory as distributed and retrieval as cue-dependent/reconstructive, not as a literal recording.
   - **Functional & Pathological Graph**: Physiological hemodynamics, autonomic antagonistic regulation, endocrine negative feedback, and disease cascades (`Atherosclerosis -> Myocardial Infarction -> Pulmonary Edema`).
   - **Cross-Domain Abstract Analogies**:
     - *Kidney Nephron Filter* `<==>` *Zero-Trust Network Firewall* (both selectively filter high-throughput ingress while preventing systemic leakage).
     - *Vascular Tree* `<==>` *River Basin* & *BGP Internet Routing Mesh* (Murray's law of branching fluid/packet distribution).
     - *Autonomic Nervous System* `<==>` *Central Bank Interest Rate Damping* (dual antagonistic acceleration/braking).
     - *Liver Detoxification* `<==>` *Security Sanitization & Cache Buffer*.

7. **SQLite Cognitive Persistence & Consolidation (`noetic/storage/`)**
   - Saves concepts, synaptic conductances, episodic traces, and introspective telemetry across sessions into `*.db`.
   - Neurobiological synaptic consolidation: prunes transient inactive synapses while cementing frequently fired links.

8. **Autonomous Lateral Problem Solver (`noetic/problem_solver/`)**
   - Deconstructs real-world dilemmas, maps them to universal archetypes, searches for isomorphic solutions in nature/biology/physics, and generates radical actionable blends.
   - Triggerable via code (`mind.solve_problem(...)`) or in chat (`solve: <problem>`).

9. **Bounded Autonomous Equation Discovery (`noetic/discovery/`)**
   - Runs CPU-only experiments over networking throughput and economic resource flow.
   - Uses active input selection, interpretable equation templates, and exhaustive verification over a finite integer grid.
   - Adds deterministic held-out fractional verification and preserves discovery reports in SQLite.
   - Saves rules only when both domains independently verify the same equation. This is bounded simulation evidence, not a universal theorem proof; it adds no third-party dependencies.

9. **Automated Knowledge Ingestion (`noetic/ingestion/`)**
   - Reads raw unstructured text, extracting concepts, taxonomies (`is_a`), causal links (`causes`, `inhibits`), and forming episodic reading traces.

10. **Interactive Visual Brain Web Dashboard (`noetic/ui/`)**
    - Live HTML5 Canvas force-directed graph with animated spreading activation wave pulses.
    - Metacognitive telemetry dials (Cognitive Load, Entropy, Dissonance) and live thought stream.
    - In-browser conversational console and node inspector.
    - REST API endpoints for `/api/state`, `/api/converse`, `/api/ast`, `/api/ingest_hf`, and `/api/multihop`.

11. **AST Code Understanding Layer (`noetic/understanding/ast_parser.py`)**
    - Extracts Python AST structural syntax: classes, inheritance hierarchies, member methods, loops, recursive calls, and exception boundary handling.
    - Synthesizes computational structures into universal abstract paradigms (e.g. recursion -> *Branching Resource Distribution Network*, try/except -> *Adaptive Boundary Defense System*).
    - Bridges software paradigms directly to biological and physical analogs (vascular bifurcations, immune phagocytosis).
    - Accessible conversationally via: `parse code: def factorial(n): return 1 if n<=1 else n*factorial(n-1)`

12. **Deep Non-Linear Abstract Thinking & Multi-Hop Analogy Chains (`noetic/abstract_thinking/deep_abstractor.py`)**
    - **Multi-Hop Analogy Bridges**: Connects conceptually distant domains through bridge concepts (e.g., *Software Code* -> *Biological Anatomy* -> *Urban Infrastructure*).
    - **Archetypal Compression**: Translates complex structural graphs into invariant archetypes (Governing Dynamics, Invariant Relational Rules, Systemic Failure Modes, and Evolutionary Lessons).

13. **Open Dataset Integration: Hugging Face & Kaggle (`noetic/ingestion/dataset_hub.py`)**
    - **Hugging Face Datasets API**: Directly streams knowledge rows from Hugging Face Datasets Server without requiring third-party library installations.
    - **Kaggle Local Dataset Parser**: Ingests Kaggle CSV / JSON reasoning datasets.
    - **Deep Proposition Extractor (`semantic_parser.py`)**: Automatically translates unstructured questions, answers, and causal statements into clean taxonomic and relational synapses (`is_a`, `causes`, `inhibits`, `produces`).
    - Accessible conversationally via: `fetch dataset from hugging face: sciq` or `ingest dataset: <name>`
    - **The Stack v2 code path** is separate from prose ingestion: `mind.ingest_stack_v2(max_files=20)` accepts at most 20 Python files (250 KB each), filters to files marked permissive with detected license metadata, adds source/license provenance to code RAG, and parses structure with the AST layer. It requires Hugging Face gate acceptance, `HF_TOKEN`, AWS credentials for Software Heritage S3, `boto3`, and `NOETIC_STACK_V2_TERMS_ACCEPTED=1`. Missing access returns a status without adding unrelated fallback facts; the 67.5 TB corpus is never bulk-downloaded.

14. **Executive Control, Beliefs & Shared Working Context (`noetic/executive.py`, `noetic/beliefs.py`, `noetic/working_context.py`)**
    - **Executive goal supervision**: tracks the active goal, pauses replaced goals, records follow-up instructions as subgoals, and exposes them through `mind.executive.goal_snapshot()`. Ask `what is the current goal?` or `what are the next steps?` in chat.
    - **Belief store with revision history**: each belief carries a confidence, source, evidence list, and status. Correcting a single-value belief (creator, location, category) marks the old value `superseded`, keeps it in history, and makes the new value authoritative. Inspect with `mind.recall_belief("python", "created_by")` and `mind.belief_summary()`.
    - **Shared working context**: one bounded snapshot of the current goal, trusted beliefs, active memories, planned actions, and recent decisions per turn (`mind.working_context_summary()`).
    - **Post-answer verification and critic override**: the cognitive critic and executive both check the final answer against active beliefs. A reply that still names a superseded value is revised before it reaches the user; other objective mismatches are recorded rather than silently rewritten.
    - **Long-horizon persistence**: goals, beliefs, and working context are saved with the active task context and restored on the next session.
    - **Requirement-tracked design and planning sessions** (`noetic/design_session.py`): briefs may state `Requirements:` or `Constraints:`, or capture a labeled project baseline; later feature additions and explicit plan changes are tracked and reviewed against that baseline. A whole pasted block is split into ordered steps, and the review surfaces requirement conflicts and unverified constraints. Tested by `tests/test_scenarios.py` and `benchmarks/fitness_app.py`.
    - **Bounded reasoning helpers**: personal travel logistics (`travel_planner.py`), shopping lists (`everyday_tasks.py`), Fermi estimates (`estimation.py`), pronoun-carrying analogies (`analogy.py`), and local definitions (`definitions.py`) each handle one clearly-scoped request instead of falling through to a generic concept template. Capability claims and corrections (`claim_logic.py`) update the belief ledger rather than creating new concepts. These are deliberate narrow capabilities, not general open-domain reasoning.

## Offline Chat & Memory

NoeticMind does not download or call a pretrained LLM. It uses its local concept graph, semantic rules, reasoning engines, and indexed documents to interpret input and compose evidence-based answers. It is offline and dependency-free, but its open-domain fluency and knowledge are more limited than a generative language model.

In the interactive chat, you can teach local profile details with phrases such as `my name is Ada`, `I prefer concise explanations`, and `I live in Chennai`, then ask `what is my name?`, `what do I prefer?`, `what city do I live in?`, or `what do you remember about me?`. Updating a recorded single-value profile fact such as a location retains the prior statement as challenged evidence and uses the new value for profile recall. Recent named people are tracked for pronoun follow-ups; when there is no clear single referent, Noetic asks you to restate the question or statement with a name. With the default `demo.py` setup, the profile is saved in `noetic_memory.db`; chat history is stored alongside it in `noetic_memory.db.context.json`. The latest 12 turns stay in the active context, and up to 500 earlier turns are retained for local recall. These files stay on your machine.

Learning, opinion formation, and hypothesis generation are enabled by default and can be individually disabled/enabled in chat with commands such as `disable learning`, `enable opinions`, or `disable hypothesis generation`. When a capability is disabled, the chat reports that instead of silently performing it. The preloaded brain facts are curated educational knowledge, not a medical reference or a simulation of human neural activity.

### Source-aware learning and belief revision

Claims learned from local conversations, curated seed facts, and supported dataset ingestion are stored with an evidence source, date, source confidence, and a supporting or challenging stance. Noetic groups evidence around a claim, updates its confidence as new independent sources arrive, marks claims contested when both sides have evidence, and retains the evidence links in the knowledge graph and local world-state file. Re-ingesting the same source claim on the same date is deduplicated. This confidence is an internal evidence score, not a guarantee that a claim is true.

Ask `what do you believe about <topic>` or `why do you believe <topic>` to see the closest stored claim and its evidence. `good answer` and `wrong answer` record feedback about the most recent grounded claim when learning is enabled. In code, `mind.record_claim(...)`, `mind.explain_belief(...)`, and `mind.revise_belief(claim_id, supports=...)` provide direct access. Noetic is offline-only: external APIs and internet retrieval are disabled. Ingest downloaded data from local files or folders.

Confirmed answers can be retained when you say `good answer`. For decisions, NoeticMind records its reasoning and waits for an explicit `decision succeeded` or `decision failed` report before learning from the outcome. Its local calculator supports arithmetic, common math/statistics functions, percentages, linear and quadratic equations, approximate numerical derivatives/integrals, and purchase/change calculations with optional discounts, sales tax, and a one-more-item follow-up (discount applied before tax); unsupported calculations are reported rather than guessed. Say `discover rules` to run a bounded CPU-only experiment comparing networking and economic flow. Indexed local documents and decision outcomes are saved in SQLite when persistence is enabled.

Noetic can also manage local reminders: say `remind me to call the dentist tomorrow at 9am`, `list reminders`, `complete reminder 1`, or `reopen reminder 1`. Reminders are stored in `noetic_notes/reminders.sqlite3` (under the configured notes folder), can be listed or reopened, and are not sent as desktop or phone notifications.

DailyDialog and the other conversational corpora are kept in the `episodic_chat` retriever and do not create semantic graph nodes. Existing databases are migrated by removing only parser-generated `sem_*` concepts in the `everyday_life` domain, while retaining the dialogue passages; a SQLite backup is created before the migration. Small-talk greetings are handled before graph grounding, and common action typos such as `crate`/`craete` are corrected before code-intent routing.

For Python, use `debug code: <snippet>`, `fix code: <snippet>`, `generate code: <requirements>`, or `recreate code: <behavior description>`. The offline code engine uses AST checks and known implementation patterns; it does not execute code during generation or debugging. `fix code` applies mechanical fixes for mutable defaults and bare `except` clauses, then returns code for review. To explicitly run a snippet, use `sandbox: <snippet>`; the subprocess sandbox applies AST restrictions and a timeout, but should not be treated as a security boundary for hostile code. A faithful reconstruction still needs clear inputs, outputs, constraints, and examples.

For application projects, say `build app: a task manager with due dates` or `create a web app: a contact manager named Field Notes`. Noetic creates a standalone project under `noetic_apps/` (or use `--output "folder path"`) with a Python standard-library server, browser UI, SQLite persistence, search, edit/delete, JSON/CSV import/export, and setup documentation. It selects starter fields for common task, contact, inventory, expense, and notes apps; describe other requirements in your brief. Existing project work is handled by the bounded software project worker below.

In `python demo.py --interactive`, Noetic also has a bounded software-project worker rooted at the directory containing `demo.py`. Try `project worker status`, `inspect project`, `list project files`, `search project for: <text>`, `read project file: <relative-path>`, or `run project tests`. When tests fail, it summarizes failing test names and exceptions and shows the relevant in-workspace traceback location and nearby code; this is evidence, not an asserted root cause or automatic fix. `replace project text:` accepts a relative path followed by `OLD:` and `NEW:` sections and applies the replacement only when the old text occurs exactly once. File operations stay inside the configured project root, exclude common credential files, and redact common secret assignments in displayed text. The test command runs only Python `unittest` discovery with a timeout; test code runs as a normal process with the current user's permissions, not inside Noetic's snippet sandbox. Network access remains disabled.

Knowledge retrieval keeps episodic dialogue out of factual document search by default and routes clear programming, anatomy, mathematics, physics, and chemistry queries into their matching concept domains. Mixed-domain comparisons remain available when requested. The semantic graph rejects self-loop edges, rebuilds domain indexes during integrity checks, and SQLite now indexes common domain and edge lookups. Say `sanitize knowledge graph` to repair the in-memory and persisted graph indexes.

Generated applications use local SQLite storage and localhost-only routes. They do not connect to external APIs or the internet. The scaffold is a development starting point; add authentication, authorization, backups, and deployment hardening before exposing an app publicly. The seeded knowledge base includes human psychology and communication, sciences, humanities, mathematics, and software engineering.

---

## Quick Start

Launch the **Interactive Visual Brain Web Dashboard**:

```bash
python demo.py --web
# Open http://127.0.0.1:8765 in your browser
```

Launch the **Conversational Cognitive REPL** in your terminal:

```bash
python demo.py --interactive
```

Run the full programmatic showcase demonstration:

```bash
python demo.py
```

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

Run the cognitive coherence suite (goals, beliefs, critic override, design sessions):

```bash
python -m unittest tests.test_cognitive tests.test_scenarios -v
```

Run the long-horizon and held-out generalization benchmarks:

```bash
python benchmarks/long_horizon.py
python benchmarks/generalization.py
python benchmarks/evaluate_noetic.py
```

Run the requirement-tracking scenario that checks a whole conversation rather than one answer:

```bash
python benchmarks/fitness_app.py
```

The pasteable multi-scenario suite is in `docs/SCENARIO_SUITE.txt`; score it with
`docs/SCORING_RUBRIC.md`. The fitness scenario is wired into
`tests/test_scenarios.py`, and S3-S7, S9, S10, and S12 are covered by
`tests/test_regressions.py` or `tests/test_scenarios.py`. S8 is partial and S11
is still an open failure. Run all S3-S12 probes with:

```bash
python benchmarks/scenario_probe.py
```
