# Data Corpora, Runtime, and Testing

## Seeded Data & Corpora (`noetic/data/`)

`NoeticMind.create_preloaded(...)` loads the local knowledge graph, Q&A index, software corpus, and reasoning rules from `noetic/data/`:

- **General & Domain Seeds:** `all_subjects_seed.py`, `anatomy_seed.py`, `curated_knowledge_seed.py`, `general_knowledge_seed.py`, `knowledge_seed.py`, `math_logic_seed.py`, `omni_seed.py`
- **Human & Language Understanding:** `datascience_of_the_mind_seed.py`, `english_grammar_seed.py`, `human_intuition_seed.py`, `human_language_seed.py`, `human_understanding_large_seed.py`, `jarvis_large_seed.py`
- **Software & Curated Datasets:** `coding_seed.py`, `app_architecture_seed.py`, `large_qa_software_seed.py`, `nani_curated_seed.py`, `swebench_seed.py`
- **Dataset Ingestion:** `noetic/ingestion/dataset_hub.py`, `dataset_graph_adapter.py`, `data_api.py`

## Running the Application

From the repository root (`noetic-abstract-mind`):

```powershell
# Launch the desktop UI (use pythonw.exe -B on Windows to avoid __pycache__ / console window)
pythonw.exe -B demo.py --app
```

## Running Tests

The main behavioural suite is `tests/test_noetic.py` (`TestNoeticAbstractMind`).
Two smaller suites cover work added after it:

- `tests/test_regressions.py` — constraint preservation, creation/correction
  routing, graph merge, and the offline network permission gate.
- `tests/test_cognitive.py` — belief revision and confidence, critic override of
  superseded values, executive goals/subgoals, task switching, working context,
  multi-step deduction, plan progress, and analogy transfer.
- `tests/test_scenarios.py` — end-to-end fitness-app conversation: requirement
  capture, feature constraint checks, violation review, pasted-block
  decomposition, persistence, and imperative-belief hygiene.

```powershell
# Run targeted tests (fast)
python.exe -B -m unittest tests.test_noetic.TestNoeticAbstractMind.test_explain_one_by_one_followup_decomposition tests.test_noetic.TestNoeticAbstractMind.test_retrieval_filter_and_qa_sanitization -v

# Run the whole discovery suite (all three files)
python.exe -B -m unittest discover -s tests -v

# Run only the cognitive coherence suite
python.exe -B -m unittest tests.test_cognitive -v
```

## Benchmarks

```powershell
# Reproducible capability benchmark & ablation study (writes benchmarks/latest_results.json)
python.exe -B benchmarks/evaluate_noetic.py

# 20-turn budget-app project: goal/subgoal retention and mid-conversation facts
python.exe -B benchmarks/long_horizon.py

# 100 held-out probes with generated names/paraphrases (writes benchmarks/generalization_results.json)
python.exe -B benchmarks/generalization.py

# Requirement-tracking end-to-end scenario (writes fitness_app_results.json)
python.exe -B benchmarks/fitness_app.py
```

The pasteable multi-scenario suite lives in `docs/SCENARIO_SUITE.txt`; score it
with `docs/SCORING_RUBRIC.md`. To print the S3-S12 probe transcripts, run:

```bash
python.exe -B benchmarks/scenario_probe.py
```

The generalization benchmark creates fresh entity names from a fixed seed, so a
pass there cannot come from memorising a development prompt. Scores should be
reported from a real run; they are not hardcoded.
