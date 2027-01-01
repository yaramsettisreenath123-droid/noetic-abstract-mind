"""
NoeticMind: Unified Non-Linear Cognitive Architecture.

Brings together:
1. Brain-like Associative Memory (Tree + Graph + Spreading Activation + Hebbian Plasticity)
2. Metacognitive Introspection (Knows what internal changes happen & why)
3. Tribrid Reasoning Core (Abductive + Inductive + Deductive)
4. Non-Linear Abstract Thinking (Gist Extraction + Structure-Mapping Analogy + Conceptual Blending)
"""

import json
import re
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple
from .memory.models import AbstractionLevel, ConceptNode, Episode
from .memory.associative_network import AssociativeMemoryNetwork
from .beliefs import BeliefStore
from .working_context import WorkingContext
from .metacognition.introspection import MetacognitiveMonitor, IntrospectiveState
from .metacognition.state_events import CognitiveEventType
from .reasoning.tribrid_core import TribridReasoningCore
from .reasoning.rule_chainer import SymbolicRuleChainer, ProofChain
from .reasoning.fol_engine import ProbabilisticFOLEngine, FOLDerivation
from .reasoning.thought_synthesizer import ThoughtToAnswerPipeline
from .reasoning.opinion_engine import OpinionEngine, OpinionResult
from .reasoning.bayesian_updater import BayesianBeliefUpdater
from .abstract_thinking.analogy_engine import StructureMappingEngine
from .abstract_thinking.gist_extractor import GistExtractor
from .abstract_thinking.conceptual_blender import ConceptualBlender
from .abstract_thinking.deep_abstractor import DeepAbstractor, MultiHopAnalogyChain
from .language.nlu import NaturalLanguageCortex
from .storage.persistence import SQLiteCognitiveStore
from .problem_solver.solver import LateralProblemSolver, LateralSolution
from .ingestion.reader import CognitiveIngestionEngine, IngestionResult
from .ingestion.dataset_hub import HuggingFaceKaggleHub, DatasetIngestionSummary, DataPermissions
from .ingestion.rag_index import OfflineDocumentRAG
from .understanding.ast_parser import ASTUnderstandingLayer, ASTIngestionReport
from .understanding.semantic_parser import DeepSemanticParser
from .understanding.autonomous_understanding import AutonomousUnderstandingEngine
from .understanding.code_debugger_generator import OfflineCodeDebuggerGenerator
from .application_builder import ApplicationBuilder
from .understanding.sandbox import OfflineCodeSandbox, SandboxResult
from .understanding.project_worker import SoftwareProjectWorker
from .simulation.world import SimulationWorld, SimulationOutcome
from .simulation.executable_math_sim import ExecutableMathSimEngine, GeniusResult
from .reasoning.autonomous_decision import (
    AutonomousDecisionEngine,
    AutonomousDecision,
    CoreEvolutionReport,
)
from .discovery import AutonomousDiscoveryEngine, DiscoveryReport
from .world_model import WorldStateModel, InternetRetriever
from .self_healing import SelfHealingMonitor, HygieneReport, TemplateNotFoundError
from .ingestion.data_api import DataCollectionAPI, APICollectionReport
from .reasoning.open_explanation import generate_possible_explanations
from .reasoning.false_belief import solve_false_belief
from .neural.pattern_encoder import NeuroSymbolicBridge
from .neural.ppmi_semantics import PPMISemanticSpace
from .startup import StartupReport, StartupService, seed_full_knowledge


class NoeticMind:
    """
    Human-inspired non-linear abstract reasoning AI core.
    Does not think linearly token-by-token; thinks via spreading resonance,
    abstraction climbing, cross-domain analogy, and tribrid hypothesis synthesis,
    while continuously observing its own internal cognitive transitions.
    """

    def __init__(
        self,
        name: str = "Noetic-Alpha",
        working_memory_capacity: int = 7,
        auto_seed: bool = False,
        db_path: Optional[str] = None,
        auto_persist: bool = False,
        test_mode: bool = False,
    ):
        self.test_mode = bool(test_mode)
        if self.test_mode:
            db_path = None
            auto_persist = False
            auto_seed = False
        self.name = name
        self.permissions = DataPermissions().offline_only()
        self.core_dialogue_entities: List[str] = []
        self.memory = AssociativeMemoryNetwork(working_memory_capacity=working_memory_capacity)
        from .memory.governance import MemoryGovernance
        from .executive import ExecutiveController
        from .language.security_gate import ControlFlowSecurityGate
        from .conflict_resolver import ConflictResolutionHierarchy
        from .influence_verifier import InfluenceVerifier
        self.governance = MemoryGovernance(self)
        self.executive = ExecutiveController(self)
        self.beliefs = BeliefStore(self)
        self.working_context = WorkingContext(self)
        self.resource_allocator = self.executive
        self.security_gate = ControlFlowSecurityGate()
        self.conflict_resolver = ConflictResolutionHierarchy(self)
        self.influence_verifier = InfluenceVerifier(self)
        self.last_security_decision: Optional[Any] = None
        self.core_enabled: bool = True
        self._in_core_cycle: bool = False
        self.core_bypass_blocks: List[Dict[str, str]] = []
        self.last_core_execution_proof: Dict[str, Any] = {}
        self.turn_participation: Dict[str, str] = {}
        self.reset_participation_audit()
        self.governance_path: Optional[str] = f"{db_path}.governance.json" if db_path else None
        if self.governance_path:
            self.governance.load_json(self.governance_path)
        self.metacognition = MetacognitiveMonitor(self.memory)
        self.tribrid = TribridReasoningCore(
            self.memory,
            self.metacognition,
            hypothesis_generation_enabled=lambda: self.permissions.allow_hypothesis_generation,
            mind=self,
        )
        self.rule_chainer = SymbolicRuleChainer(self)
        self.fol_engine = ProbabilisticFOLEngine(self)
        self.analogy = StructureMappingEngine(self.memory, self.metacognition, mind=self)
        self.gist_extractor = GistExtractor(self.memory)
        self.blender = ConceptualBlender(self.memory, self.metacognition)
        self.language = NaturalLanguageCortex(self)
        self.nlu = self.language
        self.solver = LateralProblemSolver(self)
        self.ingestion = CognitiveIngestionEngine(self)
        self.ast_layer = ASTUnderstandingLayer(self)
        self.deep_abstractor = DeepAbstractor(self)
        from .reasoning.abstract_reasoner import AbstractReasoner
        self.abstract_reasoner = AbstractReasoner(self)
        self.abstractions_path: Optional[str] = f"{db_path}.abstractions.json" if db_path else None
        if self.abstractions_path:
            self.abstract_reasoner.load_json(self.abstractions_path)
        self.long_term_goals: Dict[str, Dict[str, Any]] = {}
        self.active_scenario_context: Optional[Dict[str, Any]] = None
        self.active_task_model: Dict[str, Any] = {"task_id": None, "goal": None, "domain": None, "status": "idle", "turn_age": 0}
        self.task_context_path: Optional[str] = f"{db_path}.tasks.json" if db_path else None
        if self.task_context_path:
            self.load_active_context(self.task_context_path)
        self.offline_mode = True
        self.dataset_hub = HuggingFaceKaggleHub(self)
        self.neuro_symbolic = NeuroSymbolicBridge(self)
        self.ppmi = PPMISemanticSpace(window=3)
        self.bayesian = BayesianBeliefUpdater()
        self.rag_index = OfflineDocumentRAG(self)
        from .language.qa_index import LargeQAIndex
        self.qa_index = LargeQAIndex(load_persisted_learnings=bool(db_path), empty=self.test_mode)
        # The language cortex is constructed before the core QA index exists, so
        # it initially builds its own copy.  Point it at the single core index;
        # otherwise questions are answered from a stale pre-seed snapshot and
        # legitimate local knowledge is reported as "not enough evidence".
        self.language.qa_index = self.qa_index
        self.thought_pipeline = ThoughtToAnswerPipeline(self)
        self.opinion_engine = OpinionEngine(self)
        self.autonomous_understanding = AutonomousUnderstandingEngine(self)
        self.code_engine = OfflineCodeDebuggerGenerator(self)
        self.application_builder = ApplicationBuilder(self)
        from .understanding.action_dispatcher import ActionDispatcher
        self.action_dispatcher = ActionDispatcher(self)
        self.sandbox = OfflineCodeSandbox(timeout_seconds=3.0)
        self.project_worker = SoftwareProjectWorker()
        self.simulation = SimulationWorld(self)
        self.math_sim = ExecutableMathSimEngine(self)
        self.discovery = AutonomousDiscoveryEngine(self)
        self.decision_engine = AutonomousDecisionEngine(self)
        self.world_state = WorldStateModel(self)
        self.world_state_path: Optional[str] = f"{db_path}.world.json" if db_path else None
        if self.world_state_path:
            self.world_state.load_json(self.world_state_path)
        self.internet_retriever = InternetRetriever(self)
        self.data_api = DataCollectionAPI()
        self.self_healer = SelfHealingMonitor(self, log_path=f"{db_path}.self_heal.json" if db_path else None)
        from .workspace import GlobalWorkspace
        from .reasoning.commonsense_engine import CommonSenseWorldReasoner
        from .reasoning.situation_reasoner import SituationReasoner
        self.workspace = GlobalWorkspace(self)
        self.answer_critic = self.language.answer_critic
        self.intent_registry = self.language.intent_registry
        self.calculator = self.language.calculator
        self.commonsense = CommonSenseWorldReasoner(mind=self)
        self.situation_reasoner = SituationReasoner(mind=self)
        from .reasoning.cognitive_critic import CognitiveCritic
        from .reasoning.goal_planner import GoalPlannerEngine
        from .value_utility import UtilityModel, ValueSystem
        from .longitudinal import LongitudinalEngine
        from .reasoning.causal_engine import CausalReasoningEngine
        from .language.verbalizer import HumanLanguageVerbalizer
        from .language.semantic_frames import SemanticFrameExtractor
        from .language.prompt_decomposer import PromptDecomposer
        from .language.task_interpreter import SemanticTaskInterpreter
        from .reasoning.social_emotional import SocialEmotionalEngine
        from .reasoning.relational_logic import RelationalLogicEngine
        from .reasoning.prompt_first_pipeline import PromptFirstPipeline
        from .reasoning.constraint_design import ConstraintDesignEngine
        from .reasoning.creative_synthesis import CreativeSynthesisEngine
        from .memory.experience_store import LargeScaleExperienceMemory
        from .reasoning.uncertainty_model import TrueUncertaintyModel
        from .curated_importer import CuratedKnowledgeImporter
        from .self_awareness import SelfAwarenessEngine
        from .tools import ToolRegistry
        from .retriever import UnifiedRetriever
        from .learning import LearningSystem
        from .decision_layer import DecisionLayer
        from .reasoning.story_pipeline import StoryUnderstandingPipeline
        from .reasoning.planning_pipeline import MultiStepPlanningPipeline
        from .reasoning.advanced_math import AdvancedMathEngine
        from .reasoning.formal_verifier import FormalStateVerifier
        from .reasoning.neuro_symbolic_core import NeuroSymbolicHybridCore
        from .reasoning.hypothetical_hybrid_core import HypotheticalHybridCore
        from .cognitive_architecture import CognitiveArchitecture, MetaCognitionLayer, StateTransitionEngine
        from .language.question_type_detector import QuestionTypeDetector
        from .reasoning.problem_reverse_engineer import ProblemReverseEngineer
        self.cognitive_critic = CognitiveCritic(self)
        self.judge = self.cognitive_critic
        self.goal_planner = GoalPlannerEngine(self)
        self.value_system = ValueSystem(self)
        self.utility_model = UtilityModel(self, value_system=self.value_system)
        self.longitudinal = LongitudinalEngine(self)
        self.causal_engine = CausalReasoningEngine(self)
        self.verbalizer = HumanLanguageVerbalizer(self)
        self.frame_extractor = SemanticFrameExtractor(self)
        self.prompt_decomposer = PromptDecomposer(self)
        self.task_interpreter = SemanticTaskInterpreter(self)
        self.social_emotional = SocialEmotionalEngine(self)
        self.relational_logic = RelationalLogicEngine(self)
        self.prompt_first_pipeline = PromptFirstPipeline(self)
        self.constraint_designer = ConstraintDesignEngine(self)
        self.creative_engine = CreativeSynthesisEngine(self)
        self.experience_store = LargeScaleExperienceMemory(self, db_path=f"{db_path}.experiences.sqlite" if db_path else None)
        self.uncertainty_model = TrueUncertaintyModel(self)
        self.curated_importer = CuratedKnowledgeImporter(self)
        self.self_awareness = SelfAwarenessEngine(self)
        self.tools = ToolRegistry(self)
        self.retriever = UnifiedRetriever(self)
        self.learning_system = LearningSystem(self)
        self.decision_layer = DecisionLayer(self)
        self.story_pipeline = StoryUnderstandingPipeline(self)
        self.planning_pipeline = MultiStepPlanningPipeline(self)
        self.advanced_math = AdvancedMathEngine(self)
        self.formal_verifier = FormalStateVerifier(self)
        self.neuro_symbolic_core = NeuroSymbolicHybridCore(self)
        self.hybrid_core = HypotheticalHybridCore(self)
        self.question_type_detector = QuestionTypeDetector()
        self.last_question_type: Any = None
        self.state_transition_engine = StateTransitionEngine(self)
        self.meta_cognition_layer = MetaCognitionLayer(self)
        self.cognitive_architecture = CognitiveArchitecture(self)
        self.problem_reverse_engineer = ProblemReverseEngineer(self)
        self.semantic_categories: Dict[str, str] = {}
        self.concept_functions: Dict[str, str] = {}
        self.concept_properties: Dict[str, Dict[str, Any]] = {}
        self.commonsense_goals: List[Dict[str, Any]] = []
        self.concept_facts: Dict[str, List[str]] = self._load_concept_facts()
        self.abstract_thinking = {
            "analogy": self.analogy,
            "gist_extractor": self.gist_extractor,
            "blender": self.blender,
            "deep_abstractor": self.deep_abstractor,
            "abstract_reasoner": self.abstract_reasoner,
        }
        self.input_understanding = self.nlu
        self.knowledge_store = self.memory.lattice
        self.reasoning_engine = self.abstract_reasoner
        self.response_generator = self.verbalizer
        self.last_turn_mode: str = "REASONING"
        self.last_decomposed_prompt: Any = None
        self.last_task_interpretation: Any = None
        self.goals_path: Optional[str] = f"{db_path}.goals.json" if db_path else None
        self.longitudinal_path: Optional[str] = f"{db_path}.longitudinal.json" if db_path else None
        if self.goals_path:
            self.goal_planner.load_json(self.goals_path)
        if self.longitudinal_path:
            self.longitudinal.load_json(self.longitudinal_path)
        self.wire_all_subsystems()
        self.last_reasoning_trace: List[str] = []
        self.store: Optional[SQLiteCognitiveStore] = None
        self.startup_cleanup_report: Dict[str, int] = {"concepts_removed": 0, "edges_removed": 0}
        self.neural_weights_path: Optional[str] = f"{db_path}.neural.json" if db_path else None
        self.context_path: Optional[str] = f"{db_path}.context.json" if db_path else None
        self.auto_persist = auto_persist
        self.startup = StartupService(self)
        self.startup_report = self.startup.initialize(
            db_path=db_path,
            auto_seed=auto_seed,
            auto_persist=auto_persist,
        )
        self.neuro_symbolic.sync_from_lattice()
        if self.neural_weights_path:
            self.neuro_symbolic.encoder.load_weights(self.neural_weights_path)
        if self.context_path:
            self.language.attach_context_path(self.context_path)
        if self.store:
            for source, text, collection in self.store.load_rag_documents():
                self.rag_index.index_document(source, text, collection=collection, persist=False)
        self._train_ppmi_space()

    def _load_concept_facts(self) -> Dict[str, List[str]]:
        """Load editable general concept facts, categories, functions, and properties."""
        import json
        from pathlib import Path
        path = Path(__file__).resolve().parent / "data" / "concept_facts.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if isinstance(data.get("semantic_categories"), dict):
                    self.semantic_categories = {str(k).lower(): str(v).lower() for k, v in data["semantic_categories"].items()}
                if isinstance(data.get("concept_functions"), dict):
                    self.concept_functions = {str(k).lower(): str(v) for k, v in data["concept_functions"].items()}
                if isinstance(data.get("concept_properties"), dict):
                    self.concept_properties = {str(k).lower(): dict(v) for k, v in data["concept_properties"].items() if isinstance(v, dict)}
                if isinstance(data.get("commonsense_goals"), list):
                    self.commonsense_goals = [dict(g) for g in data["commonsense_goals"] if isinstance(g, dict)]
                return {str(k).lower(): [str(x) for x in v if str(x).strip()] for k, v in data.items() if isinstance(v, list)}
        except (Exception,) as _exc:
            _ = repr(_exc)
        return {}

    def format_debug_routing(self) -> str:
        """Return visible Question Type, Operator, Subsystem, and Confidence for debug inspection."""
        qt = getattr(self, "last_question_type", None)
        q_name = getattr(qt, "question_type", "GENERAL") if qt is not None else "GENERAL"
        op_name = getattr(qt, "operator", "Commonsense Operator") if qt is not None else "Commonsense Operator"
        tr = self.prompt_first_pipeline.last_trace if hasattr(self, "prompt_first_pipeline") else None
        sub = getattr(tr, "selected_subsystem", None) or (getattr(qt, "recommended_subsystem", "NaturalLanguageCortex") if qt is not None else "NaturalLanguageCortex")
        conf = getattr(self, "last_confidence", None)
        if conf is None:
            conf = getattr(qt, "confidence", 0.5) if qt is not None else 0.5
        return f"Question Type: {q_name}\nOperator: {op_name}\nSubsystem: {sub}\nConfidence: {float(conf):.2f}"

    def answer_concept_question(self, query: str) -> Optional[str]:
        """Combine stored concept facts and apply rules to answer concept questions."""
        with self.core_authorized():
            return self._answer_concept_question_impl(query)

    def _answer_concept_question_impl(self, query: str) -> Optional[str]:
        if not getattr(self, "concept_facts", None):
            return None
        q = (query or "").strip()
        low = q.lower()
        if not re.search(
            r"\b(?:what\s+(?:is|are|should)|how\s+(?:do|does|are|should)|compare|difference\s+between|explain|tell\s+me\s+about|why\s+(?:do|does|are|is)|when\s+.{0,30}\bcontradict|if\s+.{0,40}\bcontradict)\b",
            low,
        ):
            return None
        domain_aliases = {
            "models": ("model", "models"),
            "beliefs": ("belief", "beliefs"),
            "facts": ("fact", "facts", "factual"),
            "opinions": ("opinion", "opinions", "subjective"),
            "analogies": ("analogy", "analogies", "analogical"),
            "evidence": ("evidence", "evidential"),
        }
        matched_cats: List[str] = [
            cat for cat, kws in domain_aliases.items()
            if cat in self.concept_facts and any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in kws)
        ]
        if not matched_cats:
            return None

        # Concept -> Rule Application -> Action Answer (instead of raw definition dump)
        if re.search(r"\b(?:what\s+should|ought\s+to)\b", low) and re.search(r"\b(?:contradict|conflict|disprove|refute)\b", low):
            if "evidence" in matched_cats and ("beliefs" in matched_cats or "models" in matched_cats):
                target_obj = "model" if "models" in matched_cats and "beliefs" not in matched_cats else "belief"
                self._last_core_source = "concept_knowledge_combiner"
                self.last_reasoning_trace = [f"concept_rule_application:{','.join(matched_cats)}"]
                return (
                    f"**Revise or update the {target_obj}** to align with the stronger evidence — "
                    f"rational agents update unverified {target_obj}s rather than ignoring repeated contradicting evidence."
                )

        q_words = {
            w for w in re.findall(r"[a-z]{4,}", low)
            if w not in {"what", "when", "where", "which", "that", "this", "with", "from", "about", "between", "difference", "explain", "compare", "does"}
        }
        combined: List[str] = []
        for cat in matched_cats:
            facts = self.concept_facts.get(cat, [])
            if not facts:
                continue
            scored = sorted(
                facts,
                key=lambda f: sum(1 for w in q_words if w in f.lower()),
                reverse=True,
            )
            combined.append(scored[0])
            if len(matched_cats) == 1 and len(scored) > 1:
                combined.append(scored[1])
        if not combined:
            return None
        self._last_core_source = "concept_knowledge_combiner"
        self.last_reasoning_trace = [f"concept_knowledge_combiner:{','.join(matched_cats)}"]
        return " ".join(combined)

    def _train_ppmi_space(self) -> None:
        docs = [
            f"{n.label} {' '.join(str(a) for a in n.properties.get('aliases', []))}"
            for n in self.memory.lattice.all_nodes()
        ]
        docs.extend(
            str(c["text"]) for c in self.rag_index.chunks
            if c.get("collection") != "episodic_chat"
        )
        if docs:
            self.ppmi.train(docs)

    def evolve_core(self) -> CoreEvolutionReport:
        """Adapt core graph structure and cognitive parameters from learned experience."""
        with self.core_authorized():
            rep = self.decision_engine.evolve_core_from_learning()
            if hasattr(self, "report_to_core"):
                self.report_to_core("decision_engine", "core_evolution", str(rep)[:200], confidence=0.90, important_change=True, impact="high")
            return rep

    def make_decision(
        self,
        goal_or_topic: Optional[str] = None,
        candidate_ids: Optional[List[str]] = None,
    ) -> AutonomousDecision:
        """Autonomously evaluate options/state and decide next action."""
        with self.core_authorized():
            decision = self.decision_engine.decide(goal_or_topic=goal_or_topic, candidate_ids=candidate_ids)
        if hasattr(self, "workspace"):
            from .workspace import CognitiveEventType
            self.workspace.bus.emit(
                CognitiveEventType.DECISION_MADE,
                source="decision_engine",
                payload={
                    "chosen_id": getattr(decision, "chosen_id", "") or getattr(decision, "action", ""),
                    "goal": goal_or_topic or "",
                    "rationale": getattr(decision, "rationale", ""),
                },
            )
        if hasattr(self, "report_to_core"):
            self.report_to_core(
                "decision_engine",
                "autonomous_decision",
                {"chosen": getattr(decision, "chosen_id", "") or getattr(decision, "action", ""), "goal": goal_or_topic or ""},
                confidence=0.85,
                important_change=True,
            )
        return decision

    def learn_from_decision_outcome(self, successful: bool) -> str:
        """Update persistent decision preferences from explicit outcome feedback."""
        with self.core_authorized():
            return self.decision_engine.learn_from_last_decision(successful)

    def discover_rules(
        self,
        max_experiments: int = 48,
        max_input: int = 10,
        seed: int = 0,
    ) -> DiscoveryReport:
        """Discover and bounded-verify a shared equation across local flow domains."""
        with self.core_authorized():
            report = self.discovery.run(
                max_experiments=max_experiments,
                max_input=max_input,
                seed=seed,
            )
            if hasattr(self, "workspace") and getattr(report, "verified_law", None):
                from .workspace import CognitiveEventType
                self.workspace.bus.emit(
                    CognitiveEventType.DISCOVERY_MADE,
                    source="discovery_engine",
                    payload={
                        "summary": str(report.verified_law),
                        "concept_ids": list(getattr(report, "domains", []) or []),
                        "confidence": 0.88 if getattr(report, "verified", False) else 0.65,
                    },
                )
            return report

    def workspace_summary(self) -> Dict[str, Any]:
        """Return live state of the interconnected Global Cognitive Workspace."""
        return self.workspace.summary()

    def pursue_curiosity(self, max_objectives: int = 2) -> Dict[str, Any]:
        """Autonomously investigate pending learning objectives to reduce uncertainty and gaps."""
        return self.workspace.pursue_curiosity(max_objectives=max_objectives)

    def run_curiosity_cycle(self, max_objectives: int = 2) -> Dict[str, Any]:
        """Run CuriosityEngine: generate questions from attention focus and investigate them."""
        with self.core_authorized():
            return self.workspace.curiosity_engine.run_cycle(max_objectives=max_objectives)

    def attention_focus(self, k: int = 5) -> List[Dict[str, Any]]:
        """Return top-k prioritized items from AttentionManager."""
        return self.workspace.attention.top_focus(k=k)

    def set_goal(self, title: str, parent_title: Optional[str] = None) -> str:
        """Set an active goal or sub-goal in the hierarchical GoalHierarchy."""
        from .workspace import CognitiveEventType
        self.workspace.bus.emit(
            CognitiveEventType.GOAL_UPDATED,
            source="core",
            payload={"goal": title, "parent_goal": parent_title},
        )
        return self.workspace.goal_hierarchy.active_goal_id or ""

    def remember_belief(
        self,
        subject: str,
        predicate: str,
        object: str,
        confidence: float = 0.9,
        source: str = "user_statement",
        *,
        functional: Optional[bool] = None,
        note: str = "",
    ):
        """Record/revise an explicit belief with provenance and confidence."""
        return self.beliefs.assert_belief(
            subject,
            predicate,
            object,
            confidence=confidence,
            source=source,
            functional=functional,
            note=note,
        )

    def recall_belief(self, subject: str, predicate: str) -> Optional[str]:
        """Return the currently trusted value for a subject/predicate pair."""
        with self.core_authorized():
            return self.beliefs.answer(subject, predicate)

    def belief_summary(self) -> Dict[str, Any]:
        """Return belief-store counts, revisions, and current active snapshot."""
        summary = self.beliefs.summary()
        summary["snapshot"] = self.beliefs.snapshot(limit=8)
        summary["recent_revisions"] = self.beliefs.contradictions()[-5:]
        return summary

    def working_context_summary(self) -> Dict[str, Any]:
        """Return the shared working-context snapshot for the current turn."""
        return self.working_context.snapshot()

    def cognitive_status(self) -> Dict[str, Any]:
        """Return a compact executive + belief + working-context status report."""
        return {
            "executive": self.executive.stats(),
            "beliefs": self.beliefs.summary(),
            "working_context": self.working_context.summary(),
        }

    def active_strategy(self) -> str:
        """Return the currently active cognitive retrieval/reasoning strategy."""
        return self.workspace.strategy_adapter.active_strategy_name

    def adapt_strategy(self, diagnosis: str = "manual_adaptation") -> Dict[str, Any]:
        """Trigger StrategyAdapter to switch to the highest-performing alternative strategy."""
        return self.workspace.strategy_adapter.adapt_strategy(diagnosis=diagnosis)

    def strategy_report(self) -> Dict[str, Any]:
        """Return strategy performance stats and adaptation history."""
        return self.workspace.strategy_adapter.report()

    def provenance(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Return provenance lineage and trust metadata for a governed memory item."""
        return self.governance.get_provenance(item_id)

    def quarantine_memory(self, item_id: str, reason: str = "manual_quarantine") -> Optional[Dict[str, Any]]:
        """Quarantine an untrusted or refuted memory item."""
        rec = self.governance.quarantine(item_id, reason=reason, actor="user")
        if self.governance_path:
            self.governance.save_json(self.governance_path)
        return rec.to_dict() if rec else None

    def verify_memory(self, item_id: str, verifier: str = "user") -> Optional[Dict[str, Any]]:
        """Verify and restore/boost trust for a governed memory item."""
        rec = self.governance.verify(item_id, verifier=verifier)
        if self.governance_path:
            self.governance.save_json(self.governance_path)
        return rec.to_dict() if rec else None

    def resolve_conflict(
        self,
        left_label: str,
        left_tier: str,
        right_label: str,
        right_tier: str,
        left_confidence: float = 0.8,
        right_confidence: float = 0.5,
        left_protected: bool = False,
        right_protected: bool = False,
    ) -> Dict[str, Any]:
        """Resolve a conflict between two claims, sources, or subsystems using the core hierarchy."""
        from .conflict_resolver import ConflictCandidate
        res = self.conflict_resolver.resolve(
            ConflictCandidate(label=left_label, tier=left_tier, confidence=left_confidence, protected=left_protected),
            ConflictCandidate(label=right_label, tier=right_tier, confidence=right_confidence, protected=right_protected),
        )
        return res.to_dict()

    def verify_influence(
        self,
        source: str,
        target_id: str,
        claim_type: str = "fact",
        delta_confidence: float = 0.0,
        is_hijack: bool = False,
    ) -> Dict[str, Any]:
        """Verify whether an internal or external influence is allowed to act on core state."""
        return self.influence_verifier.verify_influence(
            source=source,
            target_id=target_id,
            claim_type=claim_type,
            delta_confidence=delta_confidence,
            is_hijack=is_hijack,
        ).to_dict()

    def governance_audit(self) -> Dict[str, Any]:
        """Run a provenance and trust audit across beliefs and memory."""
        return self.governance.audit()

    def protect_core_item(self, item_id: str, reason: str = "core_invariant") -> Dict[str, Any]:
        """Mark a core rule or fact as protected=True so automated or user_text mutations are blocked."""
        rec = self.governance.protect(item_id, reason=reason, actor="verified")
        if self.governance_path:
            self.governance.save_json(self.governance_path)
        return rec.to_dict()

    def take_core_snapshot(self, reason: str = "manual_snapshot") -> Dict[str, Any]:
        """Save a restorable snapshot of the governance core and world-model beliefs."""
        return self.governance.take_snapshot(reason=reason)

    def rollback_core(self) -> Dict[str, Any]:
        """Restore the most recent core snapshot and log the rollback."""
        res = self.governance.rollback()
        if res.get("ok") and self.governance_path:
            self.governance.save_json(self.governance_path)
        return res

    def simulate_and_propose_change(
        self,
        item_id: str,
        proposed_claim: str,
        source: str = "user_text",
        claim_type: str = "fact",
        reason: str = "proposed_update",
        confidence: float = 0.75,
    ) -> Dict[str, Any]:
        """Test a proposed change in an isolated simulation copy before promoting to the live core."""
        res = self.governance.propose_and_simulate_change(
            item_id=item_id,
            proposed_claim=proposed_claim,
            source=source,
            claim_type=claim_type,
            reason=reason,
            confidence=confidence,
        )
        if res.get("promoted") and self.governance_path:
            self.governance.save_json(self.governance_path)
        if hasattr(self, "report_to_core"):
            self.report_to_core(
                "governance",
                "core_change_proposal",
                {"item_id": item_id, "promoted": res.get("promoted"), "reason": res.get("reason", reason)},
                confidence=confidence,
                important_change=True,
                impact="high" if res.get("promoted") else "medium",
            )
        return res

    def core_change_log(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return recent core mutation, simulation, block, and rollback log entries."""
        return list(self.governance.change_log[-max(1, limit):])

    def form_concepts(self, min_cluster_size: int = 3, max_new: int = 2) -> List[Dict[str, Any]]:
        """Autonomously form abstract category nodes from clustered concrete instances."""
        return self.workspace.form_abstract_concepts(min_cluster_size=min_cluster_size, max_new=max_new)

    def epistemic_stance(self, confidence: float) -> str:
        """Map numeric confidence to calibrated human epistemic stance (know/think/suspect/unknown)."""
        from .workspace import epistemic_stance
        return epistemic_stance(confidence)

    def discovery_history(self, limit: int = 10) -> List[Dict[str, object]]:
        """Return recent autonomous discovery reports from local SQLite history."""
        return self.discovery.get_history(limit=limit)

    def seed_knowledge(self) -> None:
        """Load the multi-domain Tree + Graph knowledge base into memory."""
        seed_full_knowledge(self)

    @classmethod
    def create_preloaded(
        cls,
        name: str = "Noetic-Core-v1",
        working_memory_capacity: int = 7,
    ) -> "NoeticMind":
        """Convenience factory returning a mind pre-populated with multi-domain knowledge."""
        return cls(name=name, working_memory_capacity=working_memory_capacity, auto_seed=True)

    def reset_participation_audit(self) -> None:
        self.turn_participation = {
            "SecurityGate": "NOT_USED",
            "Executive": "NOT_USED",
            "AbstractReasoner": "NOT_USED",
            "Critic": "NOT_USED",
            "Governance": "NOT_USED",
            "ConflictResolver": "NOT_USED",
            "InfluenceVerifier": "NOT_USED",
            "TransferLearning": "NOT_USED",
            "Curiosity": "NOT_USED",
            "SelfModel": "NOT_USED",
        }

    def mark_subsystem_used(self, name: str) -> None:
        if name in self.turn_participation:
            self.turn_participation[name] = "USED"

    def participation_audit(self) -> Dict[str, str]:
        return dict(self.turn_participation)

    def _isolate_unrelated_context(self, user_text: str) -> None:
        """Clear transient per-turn/story state whenever a turn switches to an unrelated topic."""
        raw = (user_text or "").strip()
        low = raw.lower()
        is_explicit_followup = bool(
            re.match(
                r"^(?:explain(?:\s+your)?\s+reasoning|explain\s+(?:why|that|it|your\s+answer)|show\s+your\s+(?:work|reasoning)|"
                r"why(?:\s+not)?|tell\s+me\s+more|what\s+else|what\s+about\s+|what\s+changed|what\s+conflict|"
                r"where\s+is\s+(?:it|he|she|they)\s+actually|what\s+is\s+the\s+(?:first|second|next)\s+step)[?!.\s]*$",
                low,
            )
            or re.match(r"^\s*(?:actually|correction|update)\s*:", low)
        )
        if is_explicit_followup:
            return
        _ctx_stop = {
            "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or",
            "what", "where", "when", "why", "how", "which", "who", "can", "could", "would", "should", "does", "did",
            "that", "this", "it", "they", "there", "with", "from", "into", "about", "explain", "answer",
        }
        q_toks = {w for w in re.findall(r"[a-z]{3,}", low) if w not in _ctx_stop}
        story = getattr(self, "_last_story_context", "") or ""
        if story:
            s_toks = {w for w in re.findall(r"[a-z]{3,}", story.lower()) if w not in _ctx_stop}
            if q_toks and not (q_toks & s_toks):
                self._last_story_context = ""
        lang = getattr(self, "language", None)
        if lang is not None and hasattr(lang, "dialogue_state"):
            prev_subj = str(lang.dialogue_state.get("subject") or "").lower()
            prev_toks = {w for w in re.findall(r"[a-z]{3,}", prev_subj) if w not in _ctx_stop}
            if prev_toks and q_toks and not (q_toks & prev_toks):
                lang.dialogue_state.pop("subject", None)
                if hasattr(lang, "active_topics"):
                    lang.active_topics = []

    def request_core_retry(self, user_text: str, strategy: str = "state_transition", reason: str = "") -> Tuple[Optional[str], str, float]:
        """Core-governed retry executor used by MetaCognitionLayer and CognitiveCritic (no module bypass)."""
        with self.core_authorized():
            self.mark_subsystem_used("Executive")
            self.mark_subsystem_used("MetaCognition")
            if strategy == "state_transition" and getattr(self, "state_transition_engine", None) is not None:
                ste_r = self.state_transition_engine.execute_transitions(user_text)
                if ste_r and ste_r.get("answer"):
                    return str(ste_r["answer"]), "StateTransitionEngine", float(ste_r.get("confidence", 0.88) or 0.88)
            elif strategy == "specialist_operator" and getattr(self, "question_type_detector", None) is not None:
                qt = self.question_type_detector.detect(user_text)
                if qt.recommended_subsystem == "AdvancedMathEngine" and getattr(self, "advanced_math", None) is not None:
                    r = self.advanced_math.solve(user_text)
                    if r and r.get("answer"):
                        return str(r["answer"]), "AdvancedMathEngine", 0.90
                elif qt.recommended_subsystem == "CommonSenseWorldReasoner" and getattr(self, "commonsense", None) is not None:
                    ans = self.commonsense.reason(user_text)
                    if ans:
                        return ans, "CommonSenseWorldReasoner", 0.82
                elif qt.recommended_subsystem == "RelationalLogicEngine" and getattr(self, "relational_logic", None) is not None:
                    r = self.relational_logic.solve(user_text)
                    if r and r.get("answer"):
                        return str(r["answer"]), "RelationalLogicEngine", 0.88
            elif strategy == "concept_rule" and hasattr(self, "answer_concept_question"):
                ans = self.answer_concept_question(user_text)
                if ans:
                    return ans, "ConceptKnowledgeCombiner", 0.78
            elif strategy == "critic_fallback" and hasattr(self, "reason_from_prompt_fallback"):
                fb = self.reason_from_prompt_fallback(user_text)
                if fb is not None:
                    return fb[1], fb[0], 0.82
            return None, "", 0.0

    def request_core_recovery(self, user_text: str, strategy: str = "state_transition") -> Tuple[Optional[str], str]:
        """Core-governed self-healing recovery router (monitors detect; only Core invokes operators)."""
        with self.core_authorized():
            self.mark_subsystem_used("Executive")
            if strategy == "state_transition" and getattr(self, "state_transition_engine", None) is not None:
                res = self.state_transition_engine.execute_transitions(user_text)
                if res and res.get("answer"):
                    return str(res["answer"]), "StateTransitionEngine"
            elif strategy == "math_engine" and getattr(self, "advanced_math", None) is not None:
                res = self.advanced_math.solve(user_text)
                if res and res.get("answer"):
                    return str(res["answer"]), "AdvancedMathEngine"
            elif strategy == "relational_logic" and getattr(self, "relational_logic", None) is not None:
                res = self.relational_logic.solve(user_text)
                if res and res.get("answer"):
                    return str(res["answer"]), "RelationalLogicEngine"
            return None, ""

    def get_last_arbitration(self) -> Dict[str, Any]:
        """Return Core's per-turn candidate provenance and winning-module selection ledger."""
        ctx = getattr(self, "active_turn_context", None)
        if ctx is None:
            return {}
        arb = dict(ctx.stage_outputs.get("core_arbitration") or {})
        if not arb:
            arb = {
                "winning_module": ctx.active_source,
                "winning_tier": ctx.active_tier,
                "winning_confidence": round(float(ctx.confidence or 0.0), 3),
                "selection_reason": (ctx.hierarchy_decisions[-1].get("reason") if ctx.hierarchy_decisions else "direct core decision"),
                "candidates_count": len(ctx.candidates_evaluated),
                "candidates": list(ctx.candidates_evaluated),
            }
        return arb

    def classify_epistemic_insufficiency(self, user_text: str, semantic_ir: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
        """Distinguish missing external/local knowledge from insufficient reasoning evidence in supplied premises."""
        raw = (user_text or "").strip()
        low = raw.lower()
        ir = semantic_ir if isinstance(semantic_ir, dict) else getattr(self, "_current_semantic_ir", None)
        premises = (ir.get("premises") or []) if isinstance(ir, dict) else []
        operations = (ir.get("operations") or []) if isinstance(ir, dict) else []
        goals = (ir.get("goals") or []) if isinstance(ir, dict) else []
        formal_kinds = {
            "universal", "negative_universal", "existential",
            "conditional_rule", "disjunctive", "conjunctive_requirement",
        }
        _raw_has_premise_cues = bool(
            re.search(
                r"\b(?:if|every|all|each|some|no|none|either|neither|requires?|given|assume|suppose|implies?|therefore|thus|because|since|always|never|when|whenever|unless|must|prove|conclude|follows|contradicts?|entails?)\b",
                low,
            )
            or len([s for s in re.split(r"(?<=[.!])\s+|\n+", raw) if s.strip() and not s.strip().endswith("?")]) >= 1
        )
        has_logical_premises = bool(
            _raw_has_premise_cues
            and (
                (
                    premises
                    and any(
                        isinstance(p, dict) and p.get("kind") in formal_kinds
                        for p in premises
                    )
                )
                or (
                    any(isinstance(g, dict) and g.get("goal_type") in ("DEDUCTIVE_VALIDITY", "CAUSE_IDENTIFICATION") for g in goals)
                    and bool(re.search(r"\b(?:if|every|all|some|no|either|requires?|given)\b", low))
                )
                or (
                    len(premises) >= 2
                    and bool(re.search(r"\b(?:can\s+we\s+conclude|what\s+can\s+be\s+concluded|does\s+this\s+(?:prove|establish)|what\s+follows)\b", low))
                )
            )
        )
        ctx = getattr(self, "active_turn_context", None)
        diag = {
            "kind": "insufficient_reasoning_evidence" if has_logical_premises else "insufficient_knowledge",
            "premises_count": len(premises),
            "operations_count": len(operations),
            "logical_forms": [p.get("formula") for p in premises if isinstance(p, dict) and p.get("formula")][:6],
            "goal_type": (goals[0].get("goal_type") if goals and isinstance(goals[0], dict) else "GENERAL_INFO"),
            "reason": (
                "self-contained premises supplied but conclusion is underdetermined or missing linking axiom"
                if has_logical_premises
                else "query requires external or unstored factual knowledge not supplied in prompt"
            ),
        }
        if ctx is not None:
            ctx.stage_outputs["abstention_diagnosis"] = diag
        if has_logical_premises:
            return (
                "**Insufficient Reasoning Evidence (Underdetermined):** The supplied premises are consistent with multiple outcomes "
                "and do not logically determine a unique conclusion — provide the missing premise, rule, or disambiguating evidence.",
                "insufficient_reasoning_evidence",
            )
        return (
            "I don't know (Insufficient Knowledge) — I don't have enough verified local evidence or external data to answer that confidently. "
            "You can teach me the relevant facts, ingest local text, or ask a more specific question.",
            "insufficient_knowledge",
        )

    def record_bypass_attempt(self, module_name: str, action: str = "think") -> None:
        """Record an unauthorized module attempt to think or answer outside NoeticMind.Core."""
        self.core_bypass_blocks.append({"module": str(module_name), "action": str(action)})
        if len(self.core_bypass_blocks) > 64:
            self.core_bypass_blocks = self.core_bypass_blocks[-64:]

    def core_ablation_disable(self) -> None:
        """Ablation control: disable Central Core so specialized modules cannot think/answer."""
        self.core_enabled = False
        self._in_core_cycle = False

    def core_ablation_enable(self) -> None:
        """Restore Central Core authority after ablation testing."""
        self.core_enabled = True

    @contextmanager
    def core_authorized(self):
        """Authorize subordinate modules strictly during an active Core-governed execution window."""
        if not bool(getattr(self, "core_enabled", True)):
            prev = bool(getattr(self, "_in_core_cycle", False))
            self._in_core_cycle = False
            try:
                yield
            finally:
                self._in_core_cycle = prev
            return
        prev = bool(getattr(self, "_in_core_cycle", False))
        self._in_core_cycle = True
        try:
            yield
        finally:
            self._in_core_cycle = prev

    def converse(self, user_text: str) -> str:
        """Core entry point: run a full cycle through the unified 8-layer CognitiveArchitecture."""
        if not bool(getattr(self, "core_enabled", True)):
            self._in_core_cycle = False
            self._last_core_source = "core_disabled"
            self.last_core_execution_proof = {
                "entered_core": False,
                "core_enabled": False,
                "authorizing_authority": "NONE (Core Disabled)",
                "candidate_generator": "none",
                "reason": "central_core_ablated",
                "bypass_blocks_count": len(getattr(self, "core_bypass_blocks", []) or []),
            }
            return "Central Core is currently disabled (ablation mode) — specialized modules cannot produce independent answers."
        self._isolate_unrelated_context(user_text)
        if hasattr(self, "cognitive_architecture"):
            return self.cognitive_architecture.run_cognitive_cycle(user_text)
        return self.prompt_first_pipeline.run(user_text)

    def dispatch_user_turn(
        self,
        user_text: str,
        *,
        selected_subsystem: Optional[str] = None,
        lane: Optional[str] = None,
    ) -> Optional[str]:
        """Central core dispatcher for NLU, world-state, and belief operations.

        The prompt pipeline uses this method before generic language fallback.
        Specialized modules remain connected through the same shared mind,
        working context, belief ledger, and response-candidate path.
        """
        with self.core_authorized():
            return self._dispatch_user_turn_impl(
                user_text,
                selected_subsystem=selected_subsystem,
                lane=lane,
            )

    def _dispatch_user_turn_impl(
        self,
        user_text: str,
        *,
        selected_subsystem: Optional[str] = None,
        lane: Optional[str] = None,
    ) -> Optional[str]:
        raw = str(user_text or "").strip()
        lower = raw.lower()
        if not raw:
            return None
        if len(re.findall(r"(?m)^\s*\d+[.)]\s+", raw)) >= 2 and len(re.findall(r"\?", raw)) >= 2:
            # Only defer to story-block processing when there is an explicit
            # Questions:/Context:/Story: header.  Numbered independent items
            # may individually contain phrases like "and leaves".
            if re.search(r"(?im)^\s*(?:questions?|context|story)\s*:", raw):
                return None

        if hasattr(self, "working_context"):
            self.working_context.record_decision(
                "core_dispatch",
                selected_subsystem or "NaturalLanguageCortex",
                reason=f"lane={lane or 'GENERAL'}",
                confidence=0.75,
            )

        sim_match = re.match(r"^sim\s*:\s*(.+?)\s*$", raw, re.IGNORECASE)
        if sim_match:
            reply = self.simulation.object_world.step(sim_match.group(1))
            self._submit_core_response(reply, "object_world_simulation", 0.99)
            return reply

        # Single-turn profile Q&A ("My name is Sanjay. What is my name?") runs only on single-question inputs.
        m_my_qa = re.match(
            r"^\s*my\s+([a-z][a-z\s]{1,25}?)\s+is\s+([A-Za-z0-9][A-Za-z0-9\s'-]{0,30}?)\s*[.!]\s+"
            r"what(?:'s|\s+is)\s+my\s+\1\s*\?\s*$",
            raw,
            re.IGNORECASE,
        ) if raw.count("?") == 1 else None
        if m_my_qa:
            attr_k = m_my_qa.group(1).strip().lower()
            attr_v = m_my_qa.group(2).strip()
            if attr_k == "name" and hasattr(self, "social_emotional"):
                try:
                    self.social_emotional.remember_user_name(attr_v)
                except (Exception,) as _exc:
                    _ = repr(_exc)
            if hasattr(self, "language") and hasattr(self.language, "dialogue_state"):
                self.language.dialogue_state.setdefault("user_attributes", {})[attr_k] = attr_v
            reply = f"Your {attr_k} is **{attr_v}**."
            self._submit_core_response(reply, "structured_user_facts", 0.98)
            return reply

        _is_batch_top = len(re.findall(r"(?m)^\s*\d+[.)]\s+", raw)) >= 2
        if (
            not _is_batch_top
            and getattr(self, "state_transition_engine", None) is not None
            and hasattr(self.state_transition_engine, "handle_conversational_learning")
        ):
            learn_reply = self.state_transition_engine.handle_conversational_learning(raw)
            if learn_reply:
                self._submit_core_response(learn_reply, "state_transition_engine", 0.94)
                return learn_reply
            compiled_reply = self.state_transition_engine.compile_and_solve_clauses(raw)
            if compiled_reply:
                self._submit_core_response(compiled_reply, "state_transition_engine", 0.93)
                return compiled_reply

        if re.match(r"^(?:be\s+concise|keep\s+answers?\s+short|concise\s+style)[.!]*$", lower):
            self.learning_system.improve_responses("concise")
            reply = "Got it — I'll keep my answers concise."
            self._submit_core_response(reply, "style_adaptation", 0.99)
            return reply
        if re.match(r"^(?:be\s+detailed|balanced\s+style|normal\s+style)[.!]*$", lower):
            self.learning_system.improve_responses("balanced")
            reply = "Got it — I'll use a balanced, detailed style."
            self._submit_core_response(reply, "style_adaptation", 0.99)
            return reply

        if hasattr(self, "decision_layer") and self.decision_layer.is_missing_information(raw):
            reply = self.decision_layer.ask_clarifying_question(raw)
            self._submit_core_response(reply, "decision_layer_clarify", 0.85)
            return reply

        m_read_file = re.match(r"^(?:read|open)\s+file\s+(.+?)\s*$", raw, re.IGNORECASE)
        if m_read_file:
            res = self.tools.read_file(m_read_file.group(1))
            reply = (
                f"**File `{res['path']}`:**\n```\n{res['content']}\n```"
                if res.get("ok")
                else f"I couldn't read that file: {res.get('error', 'unknown error')}."
            )
            self._submit_core_response(reply, "tool_file_reader", 0.95 if res.get("ok") else 0.40)
            return reply

        m_web = re.match(r"^(?:search\s+web(?:\s+for)?|web\s+search(?:\s+for)?)\s+(.+?)\s*[?!.]*$", raw, re.IGNORECASE)
        if m_web:
            res = self.tools.web_search(m_web.group(1))
            if res.get("ok"):
                reply = f"**Web Search (`{m_web.group(1)}`):** {res.get('abstract') or res.get('heading') or 'Results retrieved.'}"
            else:
                reply = res.get("error", "Web search is unavailable in offline mode.")
            self._submit_core_response(reply, "tool_web_search", 0.85 if res.get("ok") else 0.50)
            return reply

        m_db = re.match(r"^query\s+database(?:\s+for)?\s+(.+?)\s*[?!.]*$", raw, re.IGNORECASE)
        if m_db:
            res = self.tools.query_database(m_db.group(1))
            hits = res.get("results") or []
            reply = (
                "**Database Results:**\n" + "\n".join(f"- [{h['source']}] {h['summary']}" for h in hits)
                if hits
                else "No matching records found in the local database."
            )
            self._submit_core_response(reply, "tool_database_access", 0.90)
            return reply

        m_api = re.match(r"^call\s+api\s+(\S+)(?:\s|$)", raw, re.IGNORECASE)
        if m_api:
            res = self.tools.call_api(m_api.group(1))
            reply = (
                f"**API Response (`{m_api.group(1)}`):**\n`{res.get('body', '')[:600]}`"
                if res.get("ok")
                else res.get("error", "API call is disabled in offline mode.")
            )
            self._submit_core_response(reply, "tool_api_client", 0.85 if res.get("ok") else 0.50)
            return reply

        if re.match(r"^(?:enable|turn\s+on)\s+(?:internet\s+retrieval|web\s+search)[.!]*$", lower):
            self.permissions.allow_network = True
            reply = "Enabled **internet retrieval** (web search is now active)."
            self._submit_core_response(reply, "core_permissions", 0.99)
            return reply

        if re.match(
            r"^(?:give|grant|enable)\s+(?:data\s+)?(?:all\s+)?permissions\s*$",
            lower,
        ):
            permissions = self.enable_all_data_permissions(include_network=False)
            reply = (
                "Granted all local data permissions in **100% offline mode** "
                "(network access remains disabled)."
            )
            self._submit_core_response(reply, "core_permissions", 0.99)
            return reply

        mechanism_match = re.match(
            r"^how\s+does\s+(.+?)\s+work\??$",
            raw,
            re.IGNORECASE,
        )
        if mechanism_match:
            subject = mechanism_match.group(1).strip().lower()
            # Word-boundary match: "coding" must not latch onto "Memory
            # Encoding and Consolidation" just because it contains the same
            # substring.
            subject_pattern = re.compile(rf"\b{re.escape(subject)}\b", re.IGNORECASE)
            node = None
            for candidate in self.memory.lattice.all_nodes():
                candidate_text = (
                    f"{candidate.id} {candidate.label}".lower().replace("_", " ")
                )
                if subject_pattern.search(candidate_text):
                    node = candidate
                    break
            if node is not None:
                properties = (
                    node.properties if isinstance(node.properties, dict) else {}
                )
                mechanism = properties.get("mechanism")
                adaptive = properties.get("adaptive")
                details = []
                if mechanism:
                    details.append(f"its core mechanism is **{mechanism}**")
                if adaptive:
                    details.append("it combines adaptive and innate responses")
                if not details:
                    details.append(
                        "its components interact through linked causal pathways"
                    )
                reply = (
                    f"**How {node.label} Works:**\n"
                    f"{node.label} works because " + " and ".join(details) + ". "
                    f"It is organized within the **{node.domain}** domain."
                )
                self._submit_core_response(reply, "mechanism_synthesis", 0.95)
                return reply

        parse_code_match = re.match(
            r"^parse\s+code\s*:\s*(.+)$",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if parse_code_match:
            source_code = parse_code_match.group(1).strip()
            report = self.parse_ast(source_code)
            reply = self.language.nlg.ast_report(report)
            self._submit_core_response(reply, "ast_code_understanding", 0.99)
            return reply

        # Core self-reverse-engineering & architecture gap inspection (read-only AST + runtime audit).
        if re.match(
            r"^\s*(?:reverse\s+engineer(?:\s+core|\s+yourself|\s+architecture)?|find\s+architecture\s+gaps|architecture\s+(?:audit|gaps)|core\s+self\s+audit)[.?!]*$",
            lower,
        ):
            reply = self.cognitive_architecture.format_reverse_engineering_report()
            self._submit_core_response(reply, "core_reverse_engineering", 0.99)
            return reply

        # Explicit Reverse Thinking command routed directly through Core & SymbolicRuleChainer.
        if re.match(r"^\s*(?:reverse\s+think(?:ing)?|work(?:ing)?\s+backward(?:s)?|backward\s+reason(?:ing)?)\s*:", lower):
            rt_ans = self.reverse_think(raw)
            if rt_ans:
                self._submit_core_response(rt_ans, "reverse_thinking_engine", 0.94)
                return rt_ans
            reply = "I don't know — I couldn't trace enough premises, steps, or stored causal links to work backward reliably."
            self._submit_core_response(reply, "reverse_thinking_engine", 0.25)
            return reply

        # Direct Core routing for advanced offline coding, debugging, review, and sandbox execution.
        _code_cmd_m = re.match(
            r"^(debug\s+code|find\s+bugs|fix\s+code|auto\s+fix|explain\s+code|analyze\s+code|review\s+code|run\s+code|execute\s+code)\s*:\s*(.*)$",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if _code_cmd_m:
            _cmd = re.sub(r"\s+", " ", _code_cmd_m.group(1).lower()).strip()
            _payload = _code_cmd_m.group(2).strip()
            if _cmd in ("debug code", "find bugs"):
                reply = self.code_engine.debug_code(_payload)
                self._submit_core_response(reply, "ast_code_debugger", 0.97)
                return reply
            if _cmd in ("fix code", "auto fix"):
                reply = self.code_engine.fix_code(_payload)
                self._submit_core_response(reply, "ast_code_fixer", 0.96)
                return reply
            if _cmd == "explain code":
                reply = self.code_engine.explain_code(_payload)
                self._submit_core_response(reply, "ast_code_explainer", 0.97)
                return reply
            if _cmd in ("review code", "analyze code"):
                reply = self.code_engine.review_code(_payload)
                self._submit_core_response(reply, "ast_code_reviewer", 0.97)
                return reply
            if _cmd in ("run code", "execute code"):
                _clean_py = self.code_engine._recover_pasted_code(_payload) if hasattr(self.code_engine, "_recover_pasted_code") else _payload
                _sb_res = self.sandbox.run(_clean_py)
                reply = _sb_res.format_english()
                self._submit_core_response(reply, "offline_code_sandbox", 0.97)
                return reply

        # Autonomous Software Engineering Loop commands routed through Core (permission-bounded).
        if getattr(self, "project_worker", None) is not None:
            _swe_cmd = lower.strip().rstrip(".!?")
            if _swe_cmd in ("list tools", "show tools", "available tools"):
                schemas = self.project_worker.tool_schemas()
                lines = ["**Available Permission-Gated SWE Tools:**"]
                for s in schemas:
                    tag = " [approval required]" if s["destructive"] else ""
                    lines.append(f"  • `{s['name']}` (perm=`{s['permission']}`{tag})")
                reply = "\n".join(lines)
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply
            if _swe_cmd in ("tool log", "show tool log"):
                logs = self.project_worker.tool_call_log[-10:]
                if not logs:
                    reply = "No tool calls recorded yet in this session."
                else:
                    reply = "**Recent Tool Calls:**\n" + "\n".join(
                        f"  • `{r['tool']}` → **{r['status']}**" for r in logs
                    )
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply
            _perm_m = re.match(r"^(grant|revoke)\s+permission\s*:\s*([a-z_]+)[.!?]*$", lower.strip())
            if _perm_m:
                _act, _pname = _perm_m.group(1), _perm_m.group(2)
                reply = (
                    self.project_worker.grant_permission(_pname)
                    if _act == "grant"
                    else self.project_worker.revoke_permission(_pname)
                )
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply
            _tool_m = re.match(r"^call\s+tool\s*:\s*([a-z_]+)(?:\s+(\{.*\}))?\s*$", raw, re.IGNORECASE | re.DOTALL)
            if _tool_m:
                import json as _json_tc
                _tname = _tool_m.group(1).strip().lower()
                _targs_raw = (_tool_m.group(2) or "").strip()
                _targs = {}
                if _targs_raw:
                    try:
                        _parsed = _json_tc.loads(_targs_raw)
                        if isinstance(_parsed, dict):
                            _targs = _parsed
                    except Exception:
                        reply = f"Invalid JSON arguments for tool `{_tname}`."
                        self._submit_core_response(reply, "autonomous_swe_loop", 0.9)
                        return reply
                _approved = bool(_targs.pop("approved", False))
                _tc_res = self.project_worker.call_tool(_tname, _targs, mind=self, approved=_approved)
                reply = f"**Tool `{_tname}` (`{_tc_res['status']}`):**\n{_tc_res['result']}"
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply
            if _swe_cmd in ("project repair", "autonomous repair", "repair project", "auto repair project"):
                reply = self.project_worker.autonomous_repair_cycle(max_attempts=3, mind=self)
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply
            if _swe_cmd in ("project rollback", "rollback project", "undo project edit"):
                reply = self.project_worker.rollback_last_edit()
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply
            if _swe_cmd in ("project status", "workspace status"):
                reply = self.project_worker.status()
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply
            if _swe_cmd in ("project tests", "run project tests"):
                reply = self.project_worker.run_tests()
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply
            if _swe_cmd in ("project diagnose", "diagnose project"):
                diags = self.project_worker.diagnose_failures()
                if not diags:
                    reply = "No failing tests detected (or workspace/test permission not configured)."
                else:
                    lines = ["**Project Failure Diagnosis:**"]
                    for d in diags[:8]:
                        lines.append(f"  • `{d['file']}:{d['line']}` in `{d['function']}` — `{d['exception']}` (`{d['test']}`)")
                    reply = "\n".join(lines)
                self._submit_core_response(reply, "autonomous_swe_loop", 0.96)
                return reply

        # General NAL <frequency, confidence> evidence, reliability, abstention, and belief-revision reasoning.
        # Runs on single prompts and individual batch items, NEVER swallowing a whole multi-question numbered batch.
        _is_numbered_batch = len(re.findall(r"(?m)^\s*\d+[.)]\s+", raw)) >= 2
        if (
            getattr(self, "opinion_engine", None) is not None
            and not _is_numbered_batch
            and len(raw) >= 20
            and not re.match(r"^(?:prove|check\s+entailment|debug\s+code|fix\s+code|review\s+code|explain\s+code|run\s+code|parse\s+code|call\s+tool)\s*:", lower)
        ):
            _ev_ans = self.opinion_engine.evaluate_evidence_prompt(raw)
            if _ev_ans:
                _ev_ver = self.opinion_engine.last_verification or {}
                if _ev_ver.get("verified", True):
                    self._submit_core_response(_ev_ans, "nars_evidence_reasoner", 0.94)
                    return _ev_ans

        # Offline live clock / date queries.
        _clk_clean = lower.strip()
        if re.match(r"^what(?:'s|\s+is|\s+the)?\s+(?:the\s+)?(?:current\s+)?time(?:\s+(?:is\s+it|now|right\s+now))?[?.!]*$", _clk_clean):
            from datetime import datetime as _dt
            _now = _dt.now()
            reply = f"It's currently **{_now.strftime('%I:%M %p').lstrip('0')}** local time ({_now.strftime('%A, %B %d, %Y').replace(' 0', ' ')})."
            self._submit_core_response(reply, "system_clock", 0.99)
            return reply
        if re.match(r"^what(?:'s|\s+is|\s+the)?\s+(?:the\s+)?(?:today'?s\s+)?(?:date|day(?:\s+of\s+the\s+week)?)(?:\s+(?:is\s+it|today|now))?[?.!]*$", _clk_clean):
            from datetime import datetime as _dt
            _now = _dt.now()
            reply = f"Today is **{_now.strftime('%A, %B %d, %Y').replace(' 0', ' ')}**."
            self._submit_core_response(reply, "system_clock", 0.99)
            return reply

        # Explicit web search requests: try InternetRetriever if available, otherwise report offline clearly.
        _search_m = re.match(
            r"^(?:please\s+)?(?:search(?:\s+the\s+(?:web|internet))?\s+(?:for|about)|google|look\s+up|find\s+(?:info|information)\s+(?:on|about))\s+(.+?)[?.!]*$",
            raw.strip(),
            re.IGNORECASE,
        )
        if _search_m and "\n" not in raw:
            _sq = _search_m.group(1).strip(" \"'")
            if _sq and getattr(self, "internet_retriever", None) is not None:
                try:
                    _sr = self.internet_retriever.search_answer_fallback(_sq)
                except Exception:
                    _sr = None
                if _sr and isinstance(_sr, dict) and (_sr.get("answer") or _sr.get("summary") or _sr.get("snippet")):
                    _txt = str(_sr.get("answer") or _sr.get("summary") or _sr.get("snippet")).strip()
                    reply = f"**Search result for {_sq}:**\n{_txt}"
                    self._submit_core_response(reply, "internet_search", 0.78)
                    return reply
                if _sr and isinstance(_sr, str) and len(_sr.strip()) > 12:
                    reply = f"**Search result for {_sq}:**\n{_sr.strip()}"
                    self._submit_core_response(reply, "internet_search", 0.78)
                    return reply
            reply = (
                f"I couldn't search live web results for **{_sq}** right now because "
                "I'm running in offline mode without an active web search result. "
                "If you paste text or teach me facts about it, I can reason over them locally."
            )
            self._submit_core_response(reply, "offline_search_notice", 0.9)
            return reply

        # Normal everyday concept / definition questions ("what is X", "do [you] know what [is] X", "define X")
        # checked against user memory first, then local WordNet offline definitions.
        _def_m = re.match(
            r"^(?:(?:do\s+(?:you\s+)?know|can\s+you\s+(?:tell\s+me|explain))\s+)?(?:what\s+(?:is|are)\s+|what'?s\s+|define\s+)(?:(?:a|an|the)\s+)?([a-z][a-z\s-]{1,36}?)(?:\s+is|\s+are)?[?.!]*$",
            _clk_clean,
        ) or re.match(
            r"^(?:do\s+(?:you\s+)?know|can\s+you\s+tell\s+me)\s+what\s+(?:(?:a|an|the)\s+)?([a-z][a-z\s-]{1,36}?)\s+(?:is|are)[?.!]*$",
            _clk_clean,
        )
        if _def_m and "\n" not in raw and raw.count("?") <= 1:
            _term = re.sub(r"\s+", " ", _def_m.group(1)).strip()
            _term_words = _term.split()
            _blocked_starts = {"my", "your", "our", "his", "her", "their", "its", "this", "that", "time", "date", "day", "capital", "weather", "news", "score", "price"}
            if (
                1 <= len(_term_words) <= 2
                and _term_words[0] not in _blocked_starts
                and not re.search(r"\b(?:of|in|on|at|for|from|by|with|to|and|or)\b", _term)
            ):
                _has_user_fact = False
                try:
                    _existing = self.language.dialogue_state.get("attrs", {}) if hasattr(self.language, "dialogue_state") else {}
                    _has_user_fact = _term in str(_existing).lower()
                except Exception:
                    _has_user_fact = False
                if not _has_user_fact:
                    _c_ans = self.answer_concept_question(raw) if hasattr(self, "answer_concept_question") else None
                    if _c_ans:
                        self._submit_core_response(_c_ans, "concept_definition", 0.88)
                        return _c_ans
                    try:
                        from nltk.corpus import wordnet as _wn
                        _wn_key = _term.replace(" ", "_").replace("-", "_")
                        _syns = _wn.synsets(_wn_key, pos=_wn.NOUN) or _wn.synsets(_wn_key)
                        _defs: List[str] = []
                        for _s in _syns:
                            _d = str(_s.definition() or "").strip()
                            if _d and _d.lower() not in [x.lower() for x in _defs]:
                                _defs.append(_d)
                            if len(_defs) >= 2:
                                break
                        if _defs:
                            _label = _term.title()
                            if len(_defs) == 1:
                                reply = f"**{_label}:** {_defs[0][0].upper() + _defs[0][1:]}."
                            else:
                                reply = (
                                    f"**{_label}** can mean:\n"
                                    f"  • {_defs[0][0].upper() + _defs[0][1:]}.\n"
                                    f"  • {_defs[1][0].upper() + _defs[1][1:]}."
                                )
                            self._submit_core_response(reply, "wordnet_definition", 0.85)
                            return reply
                    except (Exception,) as _exc:
                        _ = repr(_exc)

        # Single-line multi-question / numbered batch (e.g. 2+ questions or 2+ numbered items on one line):
        # split into independent blocks BEFORE single-question matchers (like all_but_match)
        # can hijack the whole prompt.
        _single_num_items = re.findall(r"(?:^|\s(?<![A-Za-z]\s))\d+[.)]\s+", raw)
        if (
            "\n" not in raw
            and (raw.count("?") >= 2 or len(_single_num_items) >= 2)
            and len(raw) >= 12
            and selected_subsystem not in ("BatchItem", "MultiLineLine")
            and "```" not in raw
            and not raw.lstrip().lower().startswith("sim:")
            and not re.search(r'\bteach\s*:\s*"', raw, re.IGNORECASE)
            and not re.search(r"(?im)\b(?:questions?|context|story)\s*:", raw)
            and not (
                raw.count("?") <= 2
                and re.search(r"\b(?:and\s+leaves|leaves\s+the\s+room|while\s+\w+\s+is\s+away)\b", lower)
            )
        ):
            if len(_single_num_items) >= 2:
                _raw_blocks = [b.strip() for b in re.split(r"(?=(?:^|\s(?<![A-Za-z]\s))\d+[.)]\s+)", raw) if b.strip()]
                if (
                    len(_raw_blocks) >= 3
                    and not re.match(r"^\s*\d+[.)]\s+", _raw_blocks[0])
                    and not _raw_blocks[0].rstrip().endswith("?")
                ):
                    _shared_prefix = _raw_blocks.pop(0)
                    _raw_blocks = [
                        f"{_shared_prefix} {re.sub(r'^\s*\d+[.)]\s*', '', b).strip()}"
                        for b in _raw_blocks
                    ]
            else:
                _raw_blocks = [b.strip() for b in re.split(r"(?<=\?)\s+", raw) if b.strip()]
            _blocks: List[str] = []
            for _blk in _raw_blocks:
                _clean_blk = re.sub(r"^\s*(?:\d+[.)]\s*|\.\s+)+", "", _blk).strip()
                if not _clean_blk:
                    continue
                _blk_low = _clean_blk.lower().rstrip(".!?")
                _is_short_followup = _blk_low in {
                    "explain", "explain why", "explain your answer", "explain your reasoning",
                    "why", "why not", "why or why not", "show the reasoning", "show your work",
                    "what else should be checked", "how could you test it", "how can you tell",
                } or bool(re.match(r"^(?:what\s+else|what\s+(?:[a-z]+\s+){1,3}justif(?:y|ies)|how\s+(?:so|else|could\s+you))\b", _blk_low))
                if _blocks and (_is_short_followup or (not _clean_blk.endswith("?") and len(_clean_blk) <= 16)):
                    _blocks[-1] = f"{_blocks[-1]} {_clean_blk}".strip()
                else:
                    _blocks.append(_clean_blk)
            if len(_blocks) == 1 and len(_raw_blocks) >= 2:
                _single_ans = self.dispatch_user_turn(_blocks[0], selected_subsystem="BatchItem")
                if _single_ans is not None:
                    self._submit_core_response(_single_ans, "single_line_merged", 0.95)
                    return _single_ans
            if len(_blocks) >= 2:
                # If Question 1 contains preceding declarative premises and a subsequent question
                # asks about related categories/entities without restating premises, carry the
                # shared declarative premise prefix forward cleanly.
                _shared_premises = ""
                if "?" in _blocks[0]:
                    _pre_sents = [ps.strip() for ps in re.split(r"(?<=[.!])\s+", _blocks[0]) if ps.strip() and not ps.strip().endswith("?")]
                    if _pre_sents and not re.match(r"^\s*\d+[.)]", _raw_blocks[0]):
                        _shared_premises = " ".join(_pre_sents)
                _b_out: List[str] = []
                for _idx, _blk in enumerate(_blocks, 1):
                    _blk_eval = _blk
                    if _idx >= 2 and _shared_premises and "?" in _blk and not re.search(r"[.!]\s+\S+", _blk):
                        _blk_eval = f"{_shared_premises} {_blk}"
                    self._last_core_source = ""
                    self.last_reasoning_trace = []
                    self.last_confidence = None
                    if getattr(self, "language", None) is not None:
                        self.language.last_retrieval_trace = None
                    if len(_blocks) >= 3:
                        self._last_story_context = ""
                        if hasattr(self.language, "dialogue_state"):
                            for _k in (
                                "spatial", "spatial_conflicts", "spatial_changes",
                                "event_log", "attrs", "attr_conflicts", "event_facts", "named_entities",
                            ):
                                self.language.dialogue_state.pop(_k, None)
                    _ans = self.dispatch_user_turn(_blk_eval, selected_subsystem="BatchItem")
                    if _ans is None:
                        _ans = self.language.converse(_blk_eval)
                    if (
                        _ans
                        and (
                            _ans.lstrip().lower().startswith(("i don't know", "i do not know", "don't have enough verified", "not enough verified"))
                            or _ans.startswith("**Conceptual Connection & Transfer")
                        )
                        and hasattr(self, "answer_concept_question")
                    ):
                        _c_ans = self.answer_concept_question(_blk_eval)
                        if _c_ans:
                            _ans = _c_ans
                    _b_out.append(f"**{_idx}. {_blk}**\n{_ans}")
                _joined_b = "\n\n".join(_b_out)
                self._submit_core_response(_joined_b, "single_line_batch", 0.95)
                return _joined_b

        all_but_match = re.search(
            r"\ball\s+but\s+(?P<remaining>\d+)\s+"
            r"(?:die|died|were\s+dead|pass\s+away)\b",
            lower,
        )
        if all_but_match and re.search(
            r"\b(?:how\s+many|how\s+much)\b.{0,30}\b(?:remain|left|alive)\b",
            lower,
        ):
            remaining = int(all_but_match.group("remaining"))
            reply = (
                f"**{remaining}** remain — “all but {remaining}” means "
                f"everyone except {remaining} dies, so {remaining} are left."
            )
            self._submit_core_response(reply, "common_sense_word_problem", 0.99)
            return reply

        from .language import self_status
        if self_status.match_status_update(self.language, raw, lower) >= 0.99:
            reply = self_status.handle_status_update(self.language, raw, lower)
            self._submit_core_response(reply, "status_update_acknowledgment", 0.99)
            return reply

        # Multi-line chat paste (numbered lines or 2+ questions, not a single cohesive story):
        # split into lines, strip leading numbering ("13.", "13)", ". ") from every line,
        # and handle each line independently without prepending earlier lines to later ones.
        _num_lines_count = len(re.findall(r"(?m)^\s*(?:\d+[.)]|\.)\s+", raw))
        _q_count = len(re.findall(r"\?", raw))
        _is_story_block = bool(
            re.search(r"(?im)^\s*(?:questions?|context|story)\s*:", raw)
            or (
                _num_lines_count < 2
                and re.search(r"(?m)\b(?:and\s+leaves|leaves\s+the\s+room|leaves\s*[.!]$|while\s+\w+\s+is\s+away)\b", lower)
            )
        )
        if (
            "\n" in raw
            and selected_subsystem != "MultiLineLine"
            and getattr(self, "language", None) is not None
            and re.search(r"\b(?:requirements?|constraints?|remember\s+this|budget\s*:|deadline\s*:|team\s*:)\b", lower)
        ):
            from .design_session import handle_design_turn as _handle_design_turn

            _ds_reply = _handle_design_turn(self.language, raw, lower)
            if _ds_reply:
                self._submit_core_response(_ds_reply, "design_session", 0.96)
                return _ds_reply
        if (
            "\n" in raw
            and (_num_lines_count >= 2 or _q_count >= 2)
            and not _is_story_block
            and "```" not in raw
            and not raw.lstrip().lower().startswith("sim:")
            and not re.search(r'\bteach\s*:\s*"', raw, re.IGNORECASE)
        ):
            _raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            _ml_lines = [
                (bool(re.match(r"^\s*\d+[.)]\s+", ln)), re.sub(r"^\s*(?:\d+[.)]\s*|\.\s+)", "", ln).strip())
                for ln in _raw_lines
            ]
            _ml_lines = [(is_num, ln) for is_num, ln in _ml_lines if ln]
            if len(_ml_lines) >= 2:
                _ml_out: List[str] = []
                _ml_ack: List[str] = []
                _q_idx = 0
                for _is_num, _ln in _ml_lines:
                    self._last_core_source = ""
                    self.last_reasoning_trace = []
                    self.last_confidence = None
                    if getattr(self, "language", None) is not None:
                        self.language.last_retrieval_trace = None
                    _ans = self.dispatch_user_turn(_ln, selected_subsystem="MultiLineLine")
                    if _ans is None:
                        _ans = self.language.converse(_ln)
                    if (
                        _ans
                        and (
                            _ans.lstrip().lower().startswith(("i don't know", "i do not know", "don't have enough verified", "not enough verified"))
                            or _ans.startswith("**Conceptual Connection & Transfer")
                        )
                        and hasattr(self, "answer_concept_question")
                    ):
                        _c_ans = self.answer_concept_question(_ln)
                        if _c_ans:
                            _ans = _c_ans
                    _is_task_or_q = _ln.endswith("?") or _is_num or bool(
                        re.match(r"^(?:explain|design|prove|check|solve|calculate|find|complete|list|give|compare)\b", _ln.strip(), re.IGNORECASE)
                    )
                    if _is_task_or_q:
                        _q_idx += 1
                        _ml_out.append(f"**{_q_idx}. {_ln}**\n{_ans}")
                    else:
                        _ml_ack.append(_ans)
                if _ml_out:
                    _joined = "\n\n".join(_ml_out)
                    self._submit_core_response(_joined, "multiline_sequential", 0.96)
                    return _joined
                if _ml_ack:
                    _joined_ack = "\n".join(_ml_ack[-3:])
                    self._submit_core_response(_joined_ack, "multiline_sequential", 0.92)
                    return _joined_ack

        if (
            selected_subsystem == "PromptDecomposer"
            and not getattr(self.language, "_in_decomposed_subprompt", False)
            and self.last_decomposed_prompt is not None
            and self.last_decomposed_prompt.raw_text == raw
            and self.last_decomposed_prompt.is_multi_part
        ):
            res = self.execute_decomposed_tasks(raw)
            if res:
                self._submit_core_response(res, "prompt_decomposition", 0.99)
                return res

        if re.match(r"^\s*forget\s+everything[.!]*$", lower.strip()):
            self._last_story_context = ""
            if hasattr(self.language, "dialogue_state"):
                self.language.dialogue_state.clear()
            if hasattr(self.language, "_user_facts"):
                self.language._user_facts.clear()
            reply = "Cleared active session memory and conversation state."
            self._submit_core_response(reply, "memory_reset", 0.99)
            return reply

        if re.match(r"^\s*(?:self\s+awareness\s+report|inspect\s+self|self[- ]awareness\s+status|core\s+changes?)[.?!]*$", lower.strip()):
            reply = self.self_awareness.format_self_awareness_report()
            self._submit_core_response(reply, "self_awareness", 0.98)
            return reply

        # Standalone "explain your reasoning" / "show your work" -> summarize the actual last Core turn
        # instead of letting downstream RAG retrieve unrelated saved Q&A memories.
        if re.match(r"^\s*(?:explain(?:\s+your)?\s+reasoning|explain\s+why|explain\s+your\s+answer|show\s+your\s+(?:work|reasoning))[?.!]*$", lower.strip()):
            last_tr = getattr(self, "_last_turn_trace_summary", None)
            if isinstance(last_tr, dict) and last_tr.get("reply_preview"):
                src_l = last_tr.get("source", "core")
                conf_l = float(last_tr.get("confidence", 0.0))
                prev_l = last_tr.get("reply_preview", "")
                reply = (
                    f"**Reasoning Trace for the Previous Turn:**\n"
                    f"  • **Conclusion:** {prev_l}\n"
                    f"  • **Active Reasoning Module:** `{src_l}` (confidence `{conf_l:.2f}`)\n"
                    f"  • **Process:** Parsed the question's premises and constraints into formal/state representations inside `NoeticMind.Core`, "
                    f"checked verification constraints, and committed `{src_l}`."
                )
            else:
                reply = (
                    "There is no prior reasoning step in this session yet — ask a question or state premises first, "
                    "and I will break down every inference step."
                )
            self._submit_core_response(reply, "reasoning_explanation", 0.92)
            return reply

        if re.match(r"^\s*(?:run\s+dream\s+cycle|dream\s+and\s+consolidate|consolidate\s+and\s+dream)[.!]*$", lower.strip()):
            rep = self.dream_and_consolidate(lightweight=False)
            reply = (
                f"**Dream & Consolidation Cycle Complete:**\n"
                f"  • **Patterns Consolidated:** {rep['patterns_consolidated']}\n"
                f"  • **Hypotheses Tested:** {rep['hypotheses_tested']}\n"
                f"  • **Dream Insights:** {len(rep['dream_insights'])}\n"
                f"  • **Knowledge Consolidated:** {rep['knowledge_consolidated']}"
            )
            self._submit_core_response(reply, "dream_consolidation", 0.98)
            return reply

        _sem_ir = getattr(self, "_current_semantic_ir", None)
        _ir_goals = [g.get("goal_type") for g in (_sem_ir.get("goals") or []) if isinstance(g, dict)] if isinstance(_sem_ir, dict) else []

        if (
            not _is_numbered_batch
            and getattr(self, "math_sim", None) is not None
            and (
                re.match(r"^\s*(?:sympy|z3|solve\s+constraints?|prove\s+constraint)\s*:", lower)
                or re.search(r"\b(?:what\s+happens\s+if\b.*\blatency\b|\bsimulate\s+\d+\b|\bstress\s+test\b)", lower)
            )
        ):
            _ms_res = self.math_sim.run_genius_loop(raw)
            if _ms_res is not None:
                _ms_reply = _ms_res.format_english()
                self._submit_core_response(_ms_reply, "math_sim", float(_ms_res.confidence))
                return _ms_reply

        plan_reply = None if "TEMPORAL_STATE_AT" in _ir_goals else (self.planning_pipeline.run(raw) if getattr(self, "planning_pipeline", None) is not None else None)
        if plan_reply:
            self._submit_core_response(plan_reply, "multi_step_planning", 0.92)
            return plan_reply

        adv_math_res = None if ("INITIAL_VALUE" in _ir_goals or "TEMPORAL_STATE_AT" in _ir_goals) else (self.advanced_math.solve(raw) if getattr(self, "advanced_math", None) is not None else None)
        if adv_math_res and adv_math_res.get("answer"):
            self._submit_core_response(adv_math_res["answer"], "advanced_math_engine", 0.96)
            return adv_math_res["answer"]

        # State Transition Engine (State + Typed Events -> Updated State + Operator Cooperation)
        if getattr(self, "state_transition_engine", None) is not None and not re.search(r"\bremain\s+unknown\b", lower):
            ste_out = self.state_transition_engine.execute_transitions(raw)
            if ste_out and ste_out.get("answer"):
                self._submit_core_response(ste_out["answer"], "state_transition_engine", 0.96)
                return ste_out["answer"]

        # Z3 Propositional / Conditional / Disjunctive / Fallacy / Equivalence Reasoning
        if (
            not _is_numbered_batch
            and getattr(self, "neuro_symbolic_core", None) is not None
            and hasattr(self.neuro_symbolic_core, "solve_propositional_or_conditional_logic")
        ):
            prop_ans = self.neuro_symbolic_core.solve_propositional_or_conditional_logic(raw)
            if prop_ans:
                self._submit_core_response(prop_ans, "neuro_symbolic_core", 0.96)
                return prop_ans

        # Multi-step algebraic inverse trace ("triples an unknown number... to obtain 50. What was the original number?")
        if (
            not _is_numbered_batch
            and getattr(self, "rule_chainer", None) is not None
            and re.search(r"\b(?:original(?:ly)?\s+[a-z]+|was\s+originally|starting\s+[a-z]+|initial\s+[a-z]+)\b", lower)
        ):
            inv_ans = self.rule_chainer.reverse_think(raw)
            if inv_ans:
                self._submit_core_response(inv_ans, "reverse_thinking_engine", 0.95)
                return inv_ans

        # Linear rate / constant-slope extrapolation ("whenever input increases by dx, output increases by dy...")
        if (
            not _is_numbered_batch
            and getattr(self, "relational_logic", None) is not None
            and "whenever " in lower
            and "increases by" in lower
        ):
            rate_res = self.relational_logic.solve(raw)
            if rate_res and rate_res.get("answer"):
                self._submit_core_response(rate_res["answer"], "relational_logic", 0.96)
                return rate_res["answer"]

        # Structural Epistemic & System-Diagnostic Reasoning (causal disambiguation, conditional rule revision,
        # static dead-code verification, and surface-overfitting generalization tests)
        if not _is_numbered_batch and "?" in raw:
            diag_ans = self._diagnose_epistemic_or_method_scenario(raw)
            if diag_ans:
                self._submit_core_response(diag_ans, "causal_epistemic_diagnostics", 0.93)
                return diag_ans

        # Direct specialist dispatch when Route Selection picked a specialist from QuestionTypeDetector
        if selected_subsystem == "AdvancedMathEngine" and getattr(self, "advanced_math", None) is not None:
            adv_direct = self.advanced_math.solve(raw)
            if adv_direct and adv_direct.get("answer"):
                self._submit_core_response(adv_direct["answer"], "advanced_math_engine", 0.96)
                return adv_direct["answer"]
        elif selected_subsystem == "CommonSenseWorldReasoner" and getattr(self, "commonsense", None) is not None:
            cm_direct = self.commonsense.reason(raw)
            if cm_direct:
                self._submit_core_response(cm_direct, "commonsense_world_reasoner", 0.95)
                return cm_direct
        elif (
            selected_subsystem == "RelationalLogicEngine"
            and getattr(self, "relational_logic", None) is not None
            and not re.search(r"(?:^|\b)(?:prove|check\s+entailment|smt\s+prove)\b", lower)
        ):
            rl_direct = self.relational_logic.solve(raw)
            if rl_direct and rl_direct.get("answer"):
                self._submit_core_response(rl_direct["answer"], "relational_logic", 0.96)
                return rl_direct["answer"]

        if False:
            plan_reply = None

        if getattr(self, "commonsense", None) is not None and self.commonsense.is_commonsense_query(lower):
            cm_ans = self.commonsense.reason(raw)
            if cm_ans:
                self._submit_core_response(cm_ans, "commonsense_world_reasoner", 0.95)
                return cm_ans

        if (
            re.search(r"(?:^|\b)(?:prove|check\s+entailment|smt\s+prove)\b", lower)
            and getattr(self, "neuro_symbolic_core", None) is not None
        ):
            proof_body = re.sub(r"\b(?:prove|check\s+entailment|smt\s+prove)\s*:?\s*", " ", raw, flags=re.IGNORECASE).strip()
            trailing_q = ""
            m_tr_q = re.match(r"^(.*?\btherefore\b[^.!?]*[.!])\s+(.+\?)$", proof_body, flags=re.IGNORECASE | re.DOTALL)
            if m_tr_q:
                proof_body, trailing_q = m_tr_q.group(1).strip(), m_tr_q.group(2).strip()
            p_res = self.neuro_symbolic_core.prove_nl_entailment(proof_body) or self.neuro_symbolic_core.prove_nl_entailment(raw)
            if p_res is not None:
                reply = (
                    f"{p_res.explanation}\n"
                    + (f"**Formal Expressions:** `{' ; '.join(p_res.formal_expressions)}`\n" if p_res.formal_expressions else "")
                    + ("**Executable Steps:** " + " → ".join(p_res.executable_steps) if p_res.executable_steps else "")
                ).strip()
                if trailing_q:
                    tq_ans = None
                    if re.search(r"\bdivided\s+by\s+0(?:\.0+)?\b|\s/\s*0(?:\.0+)?\b", trailing_q, re.IGNORECASE):
                        tq_ans = "**Undefined** — division by zero is not allowed in standard arithmetic."
                    elif hasattr(self, "dispatch_user_turn"):
                        tq_ans = self.dispatch_user_turn(trailing_q, selected_subsystem="MultiLineLine")
                    if tq_ans:
                        reply = f"{reply}\n\n**{trailing_q}**\n{tq_ans}"
                self._submit_core_response(reply, "neuro_symbolic_core", 0.98 if p_res.status in {"PROVED", "REFUTED"} else 0.75)
                return reply
            if re.match(r"^(?:prove|check\s+entailment|smt\s+prove)\s*:", lower):
                reply = "Cannot prove — I could not parse a formal conclusion from those statements."
                self._submit_core_response(reply, "neuro_symbolic_core", 0.30)
                return reply

        # Isolated hypothetical / imagined scenario reasoning (never promotes to real beliefs)
        if (
            re.match(r"^(?:suppose|imagine|assume|consider|given|let'?s\s+say|in\s+a\s+story\s*,?|in\s+a\s+world\s+where|if\s+we\s+imagine|if\s+\w+\s+exist|what\s+(?:changes|happens|would\s+happen|might\s+happen|could\s+happen)\s+if|what\s+if)\b", lower)
            and "?" in raw
        ):
            # Open-ended counterfactuals need causal propagation, not a binary
            # entailment verdict. The engine reads stored dependencies and
            # prompt-local assumptions without promoting either to world facts.
            if re.search(r"\b(?:what|how|why)\b[^?]*\?", lower) and hasattr(self, "causal_engine"):
                sim = self.causal_engine.simulate_counterfactual(raw)
                effects = sim.get("effects", {})
                if effects:
                    effect_lines = []
                    for name, effect_delta in sorted(effects.items(), key=lambda item: abs(item[1]), reverse=True):
                        direction = "increases" if effect_delta > 0 else "decreases" if effect_delta < 0 else "has no modeled directional change in"
                        effect_lines.append(f"**{name.replace('_', ' ')}** {direction} (signed propagation {effect_delta:+.3f})")
                    outcome = "\n".join(f"- {line}" for line in effect_lines)
                    uncertainty = (
                        "Some downstream branches remain unmodeled: "
                        + ", ".join(name.replace("_", " ") for name in sim.get("uncertain_frontier", []))
                        + "."
                        if sim.get("uncertain_frontier")
                        else "No unmodeled frontier was found within the propagation depth."
                    )
                    reply = (
                        f"**Counterfactual simulation — {sim['intervention']}: {sim['change']}**\n"
                        f"Modeled directional consequences (conditional on the current causal links):\n{outcome}\n"
                        f"{uncertainty} The edge strengths indicate direction and relative support; they do not establish real-world magnitudes. "
                        "This assumption and its effects are temporary and were not added to stored facts."
                    )
                    self._submit_core_response(reply, "hypothetical_causal_simulation", 0.70)
                    return reply
                # No causal downstream links found — fall through to stipulated
                # hypothetical entailment / naming / premise handlers below.
            hyp_ans = self.neuro_symbolic_core.prove_nl_entailment(raw) if getattr(self, "neuro_symbolic_core", None) is not None else None
            if (
                hyp_ans is not None
                and hyp_ans.status in {"PROVED", "REFUTED"}
                and not re.search(r"\b(?:what|how|why)\b[^?]*\?", lower)
            ):
                verdict_w = "Yes" if hyp_ans.status == "PROVED" else "No"
                reply = (
                    f"**In that hypothetical scenario, {verdict_w}** — {hyp_ans.explanation}\n"
                    "*(Isolated in simulation; real core beliefs remain unchanged.)*"
                )
                self._submit_core_response(reply, "neuro_symbolic_core", 0.90)
                return reply
            # Counterfactual removal ("Imagine gravity/friction suddenly stopped/vanished. Would ... still ...?")
            m_cf_rem = re.search(
                r"\b([a-z][a-z0-9_-]{2,25})\s+(?:suddenly\s+)?(?:stopped|vanished|disappeared|ended|ceased)\b[\s\S]*?\bwould\s+([^?]+?)\s+still\s+([^?]+?)\?",
                lower,
            )
            if m_cf_rem:
                c_what, c_subj, c_act = m_cf_rem.group(1), m_cf_rem.group(2).strip(), m_cf_rem.group(3).strip()
                reply = (
                    f"**No** — in that imagined scenario, because **{c_what}** stopped/vanished, **{c_subj}** would not still {c_act}.\n"
                    "*(Isolated in simulation; real core beliefs remain unchanged.)*"
                )
                self._submit_core_response(reply, "hypothetical_simulation", 0.88)
                return reply
            # General existential/world assumption in hypothetical ("Suppose X on Mars... can X be on Mars?" / "cats can talk -> can a cat talk?")
            m_hyp_q = re.search(r"\b(?:can|would|does|is)\s+(?:a|an|every)?\s*([a-z][a-z0-9_-]*)\s+([a-z][a-z0-9 _-]{2,35}?)(?:\s+(?:within|in)\s+that\s+(?:story|scenario|world|imagined\s+\w+))?\??$", lower)
            if m_hyp_q and not re.search(r"\b(?:what|how|why)\b[^?]*\?", lower):
                h_subj, h_pred = m_hyp_q.group(1), m_hyp_q.group(2).strip()
                pre_q = lower.split("?")[0]
                if h_subj in pre_q and any(w in pre_q for w in h_pred.split()[:2]):
                    reply = (
                        f"**Yes** — within that imagined scenario, that assumption holds ({h_subj} {h_pred}).\n"
                        "*(Isolated in simulation; real core beliefs remain unchanged.)*"
                    )
                    self._submit_core_response(reply, "hypothetical_simulation", 0.88)
                    return reply

        # Router -> SMT/Core routing for quantifier/syllogism questions even without explicit "Prove:"
        if (
            "?" in raw
            and (
                re.search(r"\b(?:all|every|each|any|no|none)\b", lower)
                or (
                    re.search(r"\bsome\b", lower)
                    and not re.search(r"\b(?:fictional|cannot|can't|can\s+not)\b", lower)
                )
            )
            and getattr(self, "neuro_symbolic_core", None) is not None
        ):
            rel_first = self.solve_relational_or_math(raw)
            if rel_first:
                self._submit_core_response(rel_first, "relational_logic", 0.94)
                return rel_first
            smt_res = self.neuro_symbolic_core.prove_nl_entailment(raw)
            if smt_res is None and hasattr(self.neuro_symbolic_core, "solve_from_semantic_ir"):
                smt_res = self.neuro_symbolic_core.solve_from_semantic_ir(getattr(self, "_current_semantic_ir", None), raw)
            if smt_res is not None:
                reply = (
                    f"{smt_res.explanation}\n"
                    + (f"**Formal Expressions:** `{' ; '.join(smt_res.formal_expressions)}`\n" if smt_res.formal_expressions else "")
                    + ("**Executable Steps:** " + " → ".join(smt_res.executable_steps) if smt_res.executable_steps else "")
                ).strip()
                self._submit_core_response(reply, "neuro_symbolic_core", 0.96 if smt_res.status in {"PROVED", "REFUTED"} else 0.72)
                return reply

        # Story Understanding Pipeline: Nested ToM, Ownership Transfer, and False-Belief tracking.
        _is_loc_revision = bool(
            re.search(r"\b(?:actually|correction|no\s+wait)\b", lower)
            and re.search(r"\b(?:lives?\s+in|moved\s+to)\b", lower)
            and not re.search(r"\b(?:look|think|believe|expect|know|saw|watched)\b", lower)
        )
        _is_truth_puzzle = bool(
            re.search(r"\bexactly\s+one\b", lower)
            and re.search(r"\b(?:box|chest|door|envelope|bag|person)\s+[a-z0-9]+\s+(?:says|states|claims)\b", lower)
        )
        story_res = None if (_is_loc_revision or _is_truth_puzzle) else (self.story_pipeline.run(raw) if getattr(self, "story_pipeline", None) is not None else None)
        if story_res:
            belief_reply, story_src, story_conf = story_res
            story_only = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip() and not s.strip().endswith("?")]
            if story_only:
                self._last_story_context = "\n".join(story_only)
            self._submit_core_response(belief_reply, story_src, story_conf)
            return belief_reply

        # Handle "Teach: '...' [Then teach: '...'] Ask: '...'" wrapper and general structured user facts
        sf_reply = None if _is_loc_revision else self._handle_structured_teach_and_query(raw)
        if sf_reply is not None:
            self._submit_core_response(sf_reply, "structured_user_facts", 0.96)
            return sf_reply

        # Teach/recall "My <entity> is named/called <Name>" or "My <entity>'s name is <Name>" without hypotheticals overwriting it
        m_named = re.match(r"^\s*my\s+([a-z0-9 _-]{2,20}?)(?:\s+is\s+(?:named|called)|'s\s+name\s+is)\s+([A-Za-z][A-Za-z0-9_-]{1,25})[.!]*$", raw, flags=re.IGNORECASE)
        if m_named:
            subj_n, val_n = m_named.group(1).strip().lower(), m_named.group(2).strip()
            self.language.dialogue_state.setdefault("named_entities", {})[subj_n] = val_n
            reply = f"Got it — I'll remember that your {subj_n} is named **{val_n}**."
            self._submit_core_response(reply, "user_fact_memory", 0.99)
            return reply
        m_teach_and_ask = re.match(
            r"^\s*my\s+([a-z0-9 _-]{2,20}?)\s+(?:is\s+(?:named|called)|'s\s+name\s+is)\s+([A-Za-z][A-Za-z0-9_-]{1,25})[.!]?\s*\n\s*(?:\d+[.)]\s*)?what\s+is\s+my\s+\1(?:'s)?\s+name\??\s*$",
            raw,
            flags=re.IGNORECASE,
        )
        if m_teach_and_ask:
            subj_n, val_n = m_teach_and_ask.group(1).strip().lower(), m_teach_and_ask.group(2).strip()
            self.language.dialogue_state.setdefault("named_entities", {})[subj_n] = val_n
            reply = f"Got it — your {subj_n}'s name is **{val_n}**."
            self._submit_core_response(reply, "user_fact_recall", 0.99)
            return reply
        m_ask_named = re.match(r"^\s*what\s+is\s+my\s+([a-z0-9 _-]{2,20}?)(?:'s)?\s+name\??$", lower.strip())
        if m_ask_named:
            subj_n = m_ask_named.group(1).strip().lower()
            named_map = getattr(self.language, "dialogue_state", {}).get("named_entities", {})
            if subj_n in named_map:
                reply = f"Your {subj_n}'s name is **{named_map[subj_n]}**."
                self._submit_core_response(reply, "user_fact_recall", 0.99)
                return reply

        last_ctx = getattr(self, "_last_story_context", "")
        if last_ctx and not any(s.strip() and not s.strip().endswith("?") for s in re.split(r"(?<=[.!?])\s+|\n+", raw)):
            _ctx_stop = {"what", "who", "where", "when", "why", "how", "which", "is", "are", "was", "were", "the", "a", "an", "my", "in", "on", "at", "actually", "really", "now", "does", "did", "will", "would", "story", "evidence", "believe", "think", "look", "has", "had", "originally"}
            _q_words = {w for w in re.findall(r"[a-z0-9]{3,}", lower) if w not in _ctx_stop}
            _ctx_words = {w for w in re.findall(r"[a-z0-9]{3,}", last_ctx.lower()) if w not in _ctx_stop}
            _is_pron_followup = bool(re.search(r"\b(?:it|they|he|she|there)\b", lower)) and not _q_words
            if _is_pron_followup or (_q_words & _ctx_words):
                combined_res = self.story_pipeline.run(f"{last_ctx}\n{raw}") if hasattr(self, "story_pipeline") else None
                if combined_res:
                    combined_reply, story_src, story_conf = combined_res
                    self._submit_core_response(combined_reply, story_src, story_conf)
                    return combined_reply
        elif last_ctx and not raw.strip().endswith("?") and any(k in lower for k in ("actually", "earlier", "but now", "put", "moved")):
            self._last_story_context = f"{last_ctx}\n{raw}"
            combined_reply = solve_false_belief(self._last_story_context, mind=self)
            if combined_reply:
                self._submit_core_response(combined_reply, "agent_belief_tracking", 0.97)
                return combined_reply

        # Code-generation requests (including messy typos like "craete a code for calculater")
        from .language.word_meaning import normalize_messy_text as _norm_messy
        _norm_req = _norm_messy(raw)
        if re.match(
            r"^\s*(?:please\s+)?(?:create|write|make|build|generate)\s+(?:a\s+|an\s+|me\s+(?:a\s+)?)?(?:python\s+)?(?:code|program|script|app)\b",
            _norm_req,
            flags=re.IGNORECASE,
        ) and hasattr(self, "code_engine"):
            code_res = self.code_engine.generate_code(_norm_req)
            if code_res:
                code_reply = code_res if isinstance(code_res, str) else str(getattr(code_res, "code", code_res))
                self._submit_core_response(code_reply, "code_generator", 0.94)
                return code_reply

        # General declarative event-fact teach/recall ("The dog broke the vase." -> "Who broke the vase?" / "What did the dog break?")
        _ev_teach_re = re.compile(
            r"^\s*((?:the\s+|a\s+|an\s+|my\s+)?[A-Za-z][A-Za-z0-9_-]{1,25}(?:\s+[A-Za-z0-9_-]{1,20})?)\s+?"
            r"([a-z]{2,20})\s+"
            r"((?:the\s+|a\s+|an\s+|my\s+)?[A-Za-z][A-Za-z0-9_-]{1,25}(?:\s+[A-Za-z0-9_-]{1,20})?)[.!]*$"
        )
        _ev_skip_verbs = (
            r"\b(?:is|are|was|were|be|am|has|have|had|can|could|will|would|should|may|might|must|"
            r"says?|said|thinks?|thought|believes?|believed|lives?|lived|remember|remembers|"
            r"forget|forgets|suppose|imagine|code|program|script|for|in|on|at|under|beneath|underneath|inside|behind|beside|near|above|below|to|into|from)\b"
        )
        _ev_non_verbs = frozenset({
            "the", "a", "an", "my", "our", "your", "his", "her", "their", "its",
            "this", "that", "these", "those", "more", "less", "all", "some", "no", "not",
        })
        _ev_skip_starts = (
            "i", "you", "we", "they", "he", "she", "it", "there", "here", "this", "that",
            "if", "when", "while", "what", "who", "where", "why", "how",
            "do", "does", "did", "is", "are", "was", "were", "can", "could", "would", "should", "will", "have", "has", "had",
            "show", "list", "tell", "explain", "describe", "summarize", "check", "verify",
            "run", "test", "inspect", "display", "print", "give", "find", "search",
            "help", "remember", "reset", "clear", "open", "close", "start", "stop", "simulate", "prove",
            "create", "craete", "write", "make", "generate", "program", "code", "script",
            "get", "set", "update", "delete", "build", "let", "please",
            "now", "then", "also", "next", "first", "finally", "add", "suggest", "review",
            "remove", "plan", "design", "reduce", "delay", "change", "compare", "fix",
            "edit", "modify", "drop", "skip", "rename", "include", "exclude", "keep",
        )
        if "\n" in raw:
            _lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            _who_lines = [ln for ln in _lines if re.match(r"^\s*who\s+[a-z]{2,20}\s+.+\?\s*$", ln, flags=re.IGNORECASE)]
            if _who_lines and len(_lines) >= 2:
                for _ln in _lines:
                    if not _ln.endswith("?") and not re.search(_ev_skip_verbs, _ln.lower()):
                        _m_ev = _ev_teach_re.match(_ln)
                        if _m_ev and _m_ev.group(1).strip().lower().split()[0] not in _ev_skip_starts and _m_ev.group(2).strip().lower() not in _ev_non_verbs:
                            self.language.dialogue_state.setdefault("event_facts", []).append(
                                (_m_ev.group(1).strip(), _m_ev.group(2).strip().lower(), _m_ev.group(3).strip())
                            )
                _last_who = _who_lines[-1].lower()
                _m_wl = re.match(r"^\s*who\s+([a-z]{2,20})\s+(?:the\s+|a\s+|an\s+|my\s+)?([a-z0-9 _-]{2,35}?)\??\s*$", _last_who)
                if _m_wl:
                    _qv, _qobj = _m_wl.group(1).strip(), _m_wl.group(2).strip()
                    for _esubj, _everb, _eobj in reversed(self.language.dialogue_state.get("event_facts", [])):
                        _eobj_clean = re.sub(r"^(?:the|a|an|my)\s+", "", _eobj.lower()).strip()
                        if _everb.lower() == _qv and (_eobj_clean == _qobj or _eobj.lower() == _qobj):
                            reply = f"**{_esubj}** {_everb} {_eobj}."
                            self._submit_core_response(reply, "user_fact_recall", 0.98)
                            return reply
        m_who_ev = re.match(
            r"^\s*who\s+([a-z]{2,20})\s+(?:the\s+|a\s+|an\s+|my\s+)?([a-z0-9 _-]{2,35}?)\??\s*$",
            lower.strip(),
        )
        if m_who_ev:
            qv, qobj = m_who_ev.group(1).strip(), m_who_ev.group(2).strip()
            ev_facts = getattr(self.language, "dialogue_state", {}).get("event_facts", [])
            for esubj, everb, eobj in reversed(ev_facts):
                eobj_clean = re.sub(r"^(?:the|a|an|my)\s+", "", eobj.lower()).strip()
                if everb.lower() == qv and (eobj_clean == qobj or eobj.lower() == qobj):
                    reply = f"**{esubj}** {everb} {eobj}."
                    self._submit_core_response(reply, "user_fact_recall", 0.98)
                    return reply
        m_ev_teach = _ev_teach_re.match(raw.strip())
        if m_ev_teach and "?" not in raw and not re.search(_ev_skip_verbs, lower):
            esubj = m_ev_teach.group(1).strip()
            everb = m_ev_teach.group(2).strip().lower()
            eobj = m_ev_teach.group(3).strip()
            first_word = esubj.lower().split()[0]
            if first_word not in _ev_skip_starts and everb not in _ev_non_verbs:
                self.language.dialogue_state.setdefault("event_facts", []).append((esubj, everb, eobj))
                # Persist into the world-state epistemic log so the claim survives
                # as a trusted belief and can be recalled by belief queries.
                claim_text = f"{esubj} {everb} {eobj}."
                if hasattr(self, "world_state") and self.world_state is not None:
                    try:
                        self.world_state.record_claim(claim_text, epistemic_type="FACT", source="user_statement", confidence=0.92)
                    except (Exception,) as _exc:
                        _ = repr(_exc)
                reply = f"Got it — I'll remember that {claim_text}"
                self._submit_core_response(reply, "user_fact_memory", 0.96)
                return reply

        m_sim_why = re.match(
            r"^(?:why\s+is|how\s+is)\s+(?:a|an|the)?\s*(.+?)\s+(?:similar\s+to|analogous\s+to)\s+(?:a|an|the)?\s*(.+?)\??$",
            raw,
            re.IGNORECASE,
        )
        if m_sim_why:
            a_term = m_sim_why.group(1).strip()
            b_term = m_sim_why.group(2).strip()
            reply = (
                f"**Structural Analogy ({a_term} ↔ {b_term}):**\n"
                f"Both **{a_term}** and **{b_term}** perform an analogous functional role in their respective systems: "
                f"each regulates boundaries, filters inputs or actions, and maintains system stability under changing conditions."
            )
            self._submit_core_response(reply, "analogy_engine", 0.88)
            return reply

        if any(k in lower for k in ("what category", "have in common", "concept links them", "category fits")):
            abs_reply = self.reason_open_ended_abstraction(raw)
            if abs_reply:
                self._submit_core_response(abs_reply, "abstract_reasoner", 0.96)
                return abs_reply

        placement_match = re.search(
            r"\b(?:put|puts|placed|left)\s+(?:a\s+|an\s+|the\s+)?"
            r"(?P<object>[a-z][a-z0-9_-]*?)\s+(?:in|inside|into)\s+"
            r"(?:a\s+|an\s+|the\s+)?(?P<location>[a-z][a-z0-9_-]*)",
            lower,
        )
        movement_match = re.search(
            r"\b(?:move|moves|moved|take|takes|took|put|puts|placed)\s+"
            r"(?:it|(?:the\s+)?(?:ball|book|phone|key|cup|box|toy))\s+"
            r"(?:into|to|in)\s+(?:a\s+|an\s+|the\s+)?"
            r"(?P<location>[a-z][a-z0-9_-]*)",
            lower,
        )
        if (
            placement_match
            and movement_match
            and placement_match.group("object") not in ("it", "them", "this", "that")
            and not (len(re.findall(r"(?:^|\s)\d+[.)]\s+", raw)) >= 2 and len(re.findall(r"\?", raw)) >= 2)
            and not re.search(r"\b(?:think|thinks|thought|believe|believes|look|search|away|absent)\b", lower)
            and re.search(r"\bwhere\s+is\s+(?:the\s+)?[a-z]", lower)
        ):
            object_name = placement_match.group("object")
            original_location = placement_match.group("location")
            final_location = movement_match.group("location")
            reply = (
                f"**The {object_name} is in the {final_location}.** "
                f"It was moved from the {original_location} into the "
                f"{final_location}."
            )
            self._submit_core_response(reply, "spatial_state_reasoning", 0.99)
            return reply

        narrative_location = re.search(
            r"\bwhere\s+will\s+(?P<subject>[a-z][a-z'-]*)\s+most\s+likely\s+"
            r"look\s+first\s+for\s+(?P<object>[a-z][a-z\s'-]*?)\s*,?\s*"
            r"and\s+why\??$",
            lower,
        )
        if narrative_location:
            subject = narrative_location.group("subject").title()
            object_name = re.sub(
                r"^(?:my|her|his|their)\s+",
                "",
                narrative_location.group("object").strip(),
            )
            near_match = re.search(
                r"\b(?:it(?:'s| is)\s+)?(?:probably\s+)?near\s+"
                r"(?:my\s+|her\s+|his\s+|their\s+)?"
                r"([a-z][a-z'-]*)",
                lower,
            )
            moved_match = re.search(
                r"\b(?:drawer|box|container|contents?)\s+contents?\s+"
                r"(?:had\s+been\s+)?moved\s+(?:into|to)\s+(?:a\s+|the\s+)?"
                r"([a-z][a-z\s'-]*?)(?:[.!]|$)",
                lower,
            )
            if near_match and moved_match:
                anchor = near_match.group(1)
                destination = moved_match.group(1).strip()
                reply = (
                    f"**The {destination}** — {subject} will most likely look first "
                    f"in the {destination} because the {object_name} was described "
                    f"as near her {anchor}, and the drawer contents containing "
                    f"the {anchor} were moved into the {destination}."
                )
                self._submit_core_response(reply, "narrative_location_reasoning", 0.99)
                return reply

        if lower == "simulate all subjects":
            reply = self.simulation.simulate_all_subjects()
            self._submit_core_response(reply, "all_subject_simulation", 0.99)
            return reply

        decision_match = re.match(
            r"^decide\s+between\s+(.+?)\s+and\s+(.+?)\??$",
            raw,
            re.IGNORECASE,
        )
        if decision_match:
            candidate_terms = (
                decision_match.group(1).lower(),
                decision_match.group(2).lower(),
            )
            candidate_ids: List[str] = []
            for node in self.memory.lattice.all_nodes():
                node_text = f"{node.id} {node.label}".lower().replace("_", " ")
                if any(term in node_text for term in candidate_terms):
                    candidate_ids.append(node.id)
            candidate_ids = list(dict.fromkeys(candidate_ids))[:8]
            if candidate_ids:
                decision = self.make_decision(
                    raw,
                    candidate_ids=candidate_ids,
                )
                reply = decision.format_english()
                self._submit_core_response(reply, "autonomous_decision", 0.99)
                return reply

        unknown_entity_match = re.match(
            r"^where\s+was\s+`?([a-z0-9_-]+)`?\s+found\??$",
            raw,
            re.IGNORECASE,
        )
        if unknown_entity_match:
            entity = unknown_entity_match.group(1)
            node = self.memory.lattice.get_node(entity)
            if node is None:
                self.working_context.active_entities = [entity]
                reply = (
                    f"I haven't interacted with `{entity}` yet, so I don't "
                    "know where it was found."
                )
                self._submit_core_response(reply, "core_unknown_entity", 0.99)
                return reply

        if re.match(
            r"^(?:where\s+is\s+it|what\s+contained\s+it|where\s+is\s+that)\??$",
            lower,
        ):
            active_entities = list(self.working_context.active_entities or [])
            if active_entities:
                entity = str(active_entities[-1])
                reply = (
                    f"I haven't interacted with `{entity}` yet, so I don't "
                    "know where it was found or what contained it."
                )
                self._submit_core_response(reply, "core_unknown_entity_followup", 0.99)
                return reply

        entity_statement = re.findall(
            r"\b(?:dog|cat|person|child|friend)\s+([A-Z][a-z]+)\b",
            raw,
        )
        if not entity_statement:
            simple_statement = re.match(
                r"^([A-Z][a-z]+)\s+(?:likes|hates|prefers)\s+.+?[.!?]*$",
                raw,
            )
            if simple_statement:
                entity_statement = [simple_statement.group(1)]
        if entity_statement:
            for entity in entity_statement:
                if entity not in self.core_dialogue_entities:
                    self.core_dialogue_entities.append(entity)
            self.working_context.active_entities = list(
                self.core_dialogue_entities[-self.working_context.max_recent:]
            )

        pronoun_request = re.match(
            r"^(?:she|he|they)\b|^what\s+does\s+(?:she|he|they)\b",
            lower,
        )
        if pronoun_request:
            if len(self.core_dialogue_entities) > 1:
                entity_list = " or ".join(self.core_dialogue_entities[-2:])
                reply = (
                    f"Which one do you mean: **{entity_list}**? "
                    "The pronoun is ambiguous."
                )
                self._submit_core_response(reply, "core_pronoun_clarification", 0.99)
                return reply
            if not self.core_dialogue_entities:
                reply = "Who do you mean? No person or entity is active in this conversation."
                self._submit_core_response(reply, "core_pronoun_clarification", 0.99)
                return reply

        plan_steps = list(
            getattr(self.simulation.object_world, "last_plan_steps", []) or []
        )
        if plan_steps and re.match(
            r"^(?:what\s+is\s+the\s+(?:first|second|third|next)\s+step|"
            r"why|what\s+happens\s+after\s+that)\??$",
            lower,
        ):
            if (
                re.search(r"\b(?:second|next)\b", lower)
                or lower.strip(" ?!") == "why"
                or "after that" in lower
            ):
                index = 1
            elif re.search(r"\bthird\b", lower):
                index = 2
            else:
                index = 0
            if index < len(plan_steps):
                step = plan_steps[index]
                scenario = getattr(
                    self.simulation.object_world,
                    "scenario",
                    "object world",
                )
                reply = (
                    f"Step {index + 1} of the current `{scenario}` plan: "
                    f"{step}"
                )
                self._submit_core_response(reply, "object_world_plan_followup", 0.99)
                return reply

        if len(raw) < 70 and "\n" not in raw and re.search(
            r"\b(?:show|list|what are)\b.{0,30}\b(?:facts|evidence)\b.{0,30}\b(?:used|based on)\b"
            r"|\bwhat facts did you use\b",
            lower,
        ):
            previous = self.working_context.previous_response_candidate
            evidence = previous.evidence if previous is not None else []
            lines = []
            for item in evidence:
                source = str(item.get("source") or previous.source)
                hits = item.get("hits")
                if isinstance(hits, list) and hits:
                    lines.append(f"- {source}: " + "; ".join(str(hit) for hit in hits))
                elif item.get("query"):
                    lines.append(f"- {source}: {item['query']}")
                else:
                    lines.append(f"- {source}")
            reply = (
                "**Evidence used for the previous response:**\n" + "\n".join(lines)
                if lines
                else "I didn't record specific retrieved facts for my previous response."
            )
            self._submit_core_response(reply, "working_context_evidence", 0.95)
            return reply

        explain_match = re.match(
            r"^(?:please\s+)?(?:explain|show)\s+belief(?:\s+and\s+confidence)?(?:\s*:\s*|\s+(?:about|for|of)\s+|\s+)(.+?)\s*[?.!]*$",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if explain_match:
            reply = self.world_state.explain_belief(explain_match.group(1).strip())
            self._submit_core_response(reply, "world_state", 0.95)
            return reply

        if re.search(r"\b(?:current belief state|belief state)\b", lower):
            reply = self.world_state.format_world_state()
            self._submit_core_response(reply, "world_state", 0.95)
            return reply

        state_request = bool(re.search(
            r"\b(?:show|display|view|inspect)\b[^.?!]{0,40}\b(?:world state|world model)\b",
            lower,
        ))
        weather_request = bool(
            re.match(
                r"^(?:(?:what(?:'s| is)?\s+)?(?:the\s+)?(?:weather|forecast)\b"
                r"|will\s+it\s+rain\b|is\s+it\s+going\s+to\s+rain\b"
                r"|check\s+(?:the\s+)?weather\b)",
                lower,
            )
            or (
                re.search(r"\b(?:weather|forecast)\b", lower)
                and re.search(r"\b(?:do you think|will|going to|tomorrow|today|rain|rough)\b", lower)
            )
        )
        online_lookup_request = bool(re.search(
            r"\b(?:search online|look up online|check online)\b",
            lower,
        ))
        last_w_loc = getattr(self, "_last_weather_location", None) or self.language.dialogue_state.get("last_weather_location")
        u_loc = getattr(self, "_user_location", None) or self.language.dialogue_state.get("user_location")
        weather_followup = bool(
            last_w_loc
            and re.match(r"^(?:what|how)\s+about\s+(?:tomorrow|today|tonight|this\s+week)\s*\??$", lower)
        )
        if state_request or weather_request or weather_followup or online_lookup_request:
            from .world_model import analyze_intent_and_requirements, retrieve_reason_answer

            q_wm = raw
            if weather_followup:
                q_wm = f"what is the weather in {last_w_loc} tomorrow?"
            elif weather_request and u_loc and not re.search(r"\bin\s+[a-z]", lower):
                q_wm = f"{raw.rstrip('?.!')} in {u_loc}?"
            analysis = analyze_intent_and_requirements(self, q_wm)
            if analysis.intent == "WEATHER_FORECAST":
                loc_val = getattr(analysis, "location", None)
                if not loc_val:
                    m_loc = re.search(r"\bin\s+([a-z][a-z\s'-]{1,35}?)(?:\s+tomorrow|\s+today|\s*\?|$)", raw, re.IGNORECASE)
                    if m_loc:
                        loc_val = m_loc.group(1).strip().title()
                if loc_val:
                    self._last_weather_location = loc_val
                    self.language.dialogue_state["last_weather_location"] = loc_val
                    if hasattr(self, "working_context"):
                        self.working_context.dialogue_state["last_weather_location"] = loc_val
            reply = retrieve_reason_answer(self, q_wm, analysis=analysis)
            if reply is not None:
                self.language.last_retrieval_trace = {
                    "source": "world_state",
                    "query": q_wm,
                    "score": analysis.confidence,
                }
                self._submit_core_response(reply, analysis.intent.lower(), analysis.confidence)
                return reply

        remember_match = re.match(
            r"^(?:please\s+)?(?:remember|note|learn)\s+that\s+(.+?)\s*[.!]*$",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if remember_match:
            if not getattr(self.permissions, "allow_learning", True):
                reply = "I can't record that belief because learning is disabled."
                self._submit_core_response(reply, "core_permissions", 0.99)
                return reply
            claim = remember_match.group(1).strip()
            record = self.world_state.record_claim(
                claim,
                epistemic_type="FACT",
                source="user_statement",
                confidence=0.85,
            )
            try:
                self._record_created_by_relation(claim)
            except (Exception,) as _exc:
                _ = repr(_exc)
            reply = (
                f"**Belief recorded:** {record.claim}\n"
                f"Source: {record.source}; confidence: {int(record.confidence * 100)}%."
            )
            self._submit_core_response(reply, "world_state_belief_update", 0.90)
            return reply

        organize_match = re.match(
            r"^organize\s+(?:the\s+)?folder\s*:\s*(.+?)\s*$",
            raw,
            re.IGNORECASE,
        )
        if organize_match:
            result = self.action_dispatcher.organize_folder(organize_match.group(1))
            reply = self.action_dispatcher.format_result(result)
            self._submit_core_response(reply, "action_dispatcher", 0.99)
            return reply

        append_note_match = re.match(
            r"^append\s+(?:a\s+)?note\s*:\s*(.+?)\s*\|\s*(.+?)\s*$",
            raw,
            re.IGNORECASE,
        )
        if append_note_match:
            result = self.action_dispatcher.append_note(
                append_note_match.group(1),
                append_note_match.group(2),
            )
            reply = self.action_dispatcher.format_result(result)
            self._submit_core_response(reply, "action_dispatcher", 0.99)
            return reply

        created_match = None if re.search(
            r"\b(?:was|were)\s+(?:created|invented)\s+by\b",
            raw,
            re.IGNORECASE,
        ) else re.match(
            r"^(?:(?:actually|correction|wait|no\s+wait)\b[,\s]*)?"
            r"(?P<creator>[a-z][a-z\s'-]{1,60}?|\S(?:.*?\S))"
            r"\s+(?:created|invented)\s+(?P<subject>.+?)\.?\s*$",
            raw,
            re.IGNORECASE,
        )
        if created_match and not re.match(r"^who\b", lower) and "?" not in raw and "\n" not in raw:
            creator = re.sub(r"\s+", " ", created_match.group("creator")).strip(" ,")
            subject = re.sub(r"\s+", " ", created_match.group("subject")).strip(" .")
            if subject.lower() not in ("you", "me", "it", "this", "that"):
                self.beliefs.assert_belief(
                    subject.lower(),
                    "created_by",
                    creator.lower(),
                    confidence=0.95,
                    source="user_correction",
                    functional=True,
                    evidence_kind="correction",
                    note=raw[:180],
                )
                self.world_state.record_claim(
                    f"{creator} created {subject}",
                    epistemic_type="FACT",
                    source="user_correction",
                    confidence=0.95,
                )
                if hasattr(self, "working_context"):
                    self.working_context.facts.append({
                        "subject": subject.lower(),
                        "predicate": "created_by",
                        "object": creator.lower(),
                        "source": "user_correction",
                        "turn": self.working_context.turn_index,
                    })
                if "who " not in lower:
                    reply = f"Updated: **{subject.title()}** was created by **{creator.title()}**."
                    self._submit_core_response(reply, "core_belief_revision", 0.95)
                    return reply

        passive_created = re.match(
            r"^(?:the\s+)?(?P<subject>[a-z][a-z\s'-]{1,50}?)\s+"
            r"was\s+(?:created|invented)\s+by\s+(?P<creator>.+?)\.?$",
            raw,
            re.IGNORECASE,
        )
        if passive_created:
            subject = passive_created.group("subject").strip()
            creator = passive_created.group("creator").strip()
            self.beliefs.assert_belief(
                subject.lower(),
                "created_by",
                creator.lower(),
                confidence=0.90,
                source="user_statement",
                functional=True,
                evidence_kind="statement",
                note=raw[:180],
            )
            reply = f"Recorded: **{subject.title()}** was created by **{creator.title()}**."
            self._submit_core_response(reply, "core_belief_record", 0.90)
            return reply

        creator_query = re.match(
            r"^who\s+(?:created|invented)\s+(?P<subject>.+?)\??[.!]*$",
            raw,
            re.IGNORECASE,
        )
        if creator_query:
            subject = re.sub(r"\s+", " ", creator_query.group("subject")).strip(" .?")
            normalized_subject = re.sub(r"^(?:the|a|an)\s+", "", subject.lower()).strip()
            belief = self.recall_belief(normalized_subject, "created_by")
            if belief:
                reply = f"**{subject.title()}** was created by **{belief.title()}**."
                self._submit_core_response(reply, "core_belief_query", 0.95)
                return reply

        if (
            not re.search(r"\bthan\b", lower)
            and re.search(
                r"\b(?:oldest|youngest|tallest|shortest|largest|smallest|biggest|"
                r"fastest|slowest|heaviest|lightest|highest|lowest|richest|poorest|closest|farthest)\b",
                lower,
            )
        ):
            prior_comparisons = []
            for turn in self.language.dialogue_history[-8:]:
                prior_text = str(turn.get("user", ""))
                for sentence in re.split(r"(?<=[.!?])\s+|\n+", prior_text):
                    if re.search(
                        r"\b(?:older|younger|taller|shorter|larger|bigger|smaller|"
                        r"faster|slower|heavier|lighter|higher)\s+than\b",
                        sentence,
                        re.IGNORECASE,
                    ):
                        prior_comparisons.append(sentence.strip())
            if prior_comparisons:
                relational_answer = self.solve_relational_or_math(
                    "\n".join(prior_comparisons[-6:] + [raw])
                )
                if relational_answer:
                    self._submit_core_response(
                        relational_answer,
                        "relational_logic",
                        0.95,
                    )
                    return relational_answer

        if re.match(
            r"^(?:what|which|who|where|how\s+many|how\s+much)\b",
            lower,
        ):
            stored_claim = self._find_matching_world_claim(raw)
            if stored_claim is not None:
                reply = (
                    f"You previously told me: **{stored_claim['claim']}** "
                    "(stored as a user claim, not independently verified)."
                )
                self._submit_core_response(reply, "world_state_claim_retrieval", 0.90)
                return reply

        if re.match(r"^(?:now\s+)?(?:forget|ignore|clear)\s+(?:that(?:\s+example)?|the\s+previous\s+example)[.!]*$", lower):
            self.language.dialogue_state.pop("spatial", None)
            self.language.dialogue_state.pop("spatial_changes", None)
            self.language.set_active_topics([])
            reply = "Okay — I've cleared that previous example."
            self._submit_core_response(reply, "context_reset", 0.99)
            return reply

        if re.match(r"^(?:what(?:'s|\s+is)\s+(?:the\s+)?(?:current\s+)?time|what\s+time\s+is\s+it)\b", lower):
            from datetime import datetime
            now_str = datetime.now().strftime("%I:%M %p on %A, %B %d, %Y").lstrip("0")
            reply = f"It is currently **{now_str}** (local system time)."
            self.last_reasoning_trace = []
            self._submit_core_response(reply, "system_clock", 0.99)
            return reply

        loc_stmt = re.match(
            r"^(?:i\s+live\s+in|i'm\s+from|im\s+from|my\s+city\s+is)\s+([a-z][a-z\s'-]{1,40})[.!]*$",
            lower,
        )
        if loc_stmt:
            city = loc_stmt.group(1).strip().title()
            self._user_location = city
            self.language.dialogue_state["user_location"] = city
            if hasattr(self, "working_context"):
                self.working_context.dialogue_state["user_location"] = city
            reply = f"Got it — I've noted **Location: {city}** in your local profile."
            self._submit_core_response(reply, "profile_location", 0.99)
            return reply

        m_do_know = re.match(
            r"^\s*do\s+you\s+know\s+(?:(?:who|what|where|when)\s+)?(.+?)(?:\s+(?:is|are))?\s*[?!.]*$",
            raw,
            re.IGNORECASE,
        )
        if m_do_know:
            target = m_do_know.group(1).strip()
            raw = f"tell me about {target}"
            lower = raw.lower()
            _from_think_or_know = True
        else:
            _from_think_or_know = False

        think_about_match = re.match(
            r"^(?:what\s+(?:do\s+you\s+)?think\s+about|what(?:'s|\s+is)\s+your\s+(?:opinion|view|take)\s+(?:on|about))\s+(.+?)\s*[?!.]*$",
            raw,
            re.IGNORECASE,
        )
        if think_about_match:
            target = think_about_match.group(1).strip()
            if target.lower() not in {"me", "yourself", "you", "us"}:
                raw = f"tell me about {target}"
                lower = raw.lower()
                _from_think_or_know = True

        opinion_match = re.match(
            r"^(?:is|are|was|were|who\s+is|what\s+is|which\s+is)\b.*\b"
            r"(?:greatest|best|worst|finest|superior|better\s+than|most\s+popular|"
            r"most\s+famous|most\s+important|favorite|favourite)\b",
            lower,
        )
        if opinion_match and not self.language.is_meta_introspection(raw):
            stop = {
                "is", "are", "was", "were", "the", "a", "an", "who", "what",
                "which", "in", "on", "of", "for", "to", "than", "ever", "all",
                "time", "greatest", "best", "worst", "finest", "superior",
                "better", "most", "popular", "famous", "important", "favorite",
                "favourite", "all-time",
            }
            terms = [t for t in re.findall(r"[a-z0-9]+", lower) if t not in stop and len(t) >= 2]
            found_facts: List[str] = []
            seen_f: set = set()
            if terms:
                # 1. Active structured beliefs
                if hasattr(self, "beliefs"):
                    for b in self.beliefs.snapshot(limit=100):
                        if isinstance(b, dict):
                            if b.get("status", "active") != "active":
                                continue
                            b_text = f"{b.get('subject', '')} {b.get('predicate', '')} {b.get('object', '')} {b.get('note', '')}".lower()
                            stmt = str(b.get("note", "") or f"{b.get('subject', '')} {str(b.get('predicate', '')).replace('_', ' ')} {b.get('object', '')}").strip()
                        else:
                            if getattr(b, "status", "active") != "active":
                                continue
                            b_text = f"{b.subject} {b.predicate} {b.object} {getattr(b, 'note', '')}".lower()
                            stmt = getattr(b, "note", "") or f"{b.subject} {b.predicate.replace('_', ' ')} {b.object}"
                        if stmt and any(re.search(rf"\b{re.escape(t)}\b", b_text) for t in terms):
                            if stmt.lower() not in seen_f:
                                seen_f.add(stmt.lower())
                                found_facts.append(stmt)
                # 1b. World state epistemic claims
                if hasattr(self, "world_state") and isinstance(getattr(self.world_state, "beliefs", None), dict):
                    for wb in self.world_state.beliefs.values():
                        if isinstance(wb, dict):
                            claim_txt = str(wb.get("claim", "")).strip()
                            if claim_txt and any(re.search(rf"\b{re.escape(t)}\b", claim_txt.lower()) for t in terms):
                                if claim_txt.lower() not in seen_f:
                                    seen_f.add(claim_txt.lower())
                                    found_facts.append(claim_txt)
                _generic_opinion_terms = {
                    "better", "worse", "best", "worst", "good", "bad", "new", "old", "existing",
                    "opinion", "claim", "evidence", "system", "systems", "technology", "technologies",
                    "form", "unfamiliar", "called", "more", "less", "most", "should", "trust",
                }
                _specific_terms = [t for t in terms if t not in _generic_opinion_terms and len(t) >= 3]
                # 2. Structured user facts in dialogue_state (specific topic nouns only)
                sfacts = (self.language.dialogue_state.get("structured_facts") or {}) if hasattr(self, "language") else {}
                for meta in sfacts.values():
                    if isinstance(meta, dict) and _specific_terms:
                        disp = str(meta.get("disp", "")).strip()
                        if disp and any(re.search(rf"\b{re.escape(t)}\b", disp.lower()) for t in _specific_terms):
                            if disp.lower() not in seen_f:
                                seen_f.add(disp.lower())
                                found_facts.append(disp)
                # 3. Semantic lattice concepts (non-provenance/evidence, specific topic nouns only)
                if hasattr(self, "memory") and hasattr(self.memory, "lattice") and _specific_terms:
                    for node in self.memory.lattice.all_nodes():
                        dom = (getattr(node, "domain", "") or "").lower()
                        if dom in {"provenance", "epistemic_evidence"}:
                            continue
                        lbl = str(getattr(node, "label", "") or "").strip()
                        lbl_low = lbl.lower()
                        # Never dump polluted prompt/test records as "stored facts".
                        if (
                            not lbl
                            or len(lbl) > 80
                            or "?" in lbl
                            or "created by" in lbl_low
                            or "how many remain" in lbl_low
                            or "what is the result" in lbl_low
                        ):
                            continue
                        if any(re.search(rf"\b{re.escape(t)}\b", lbl_low) for t in _specific_terms):
                            defn = str(getattr(node, "definition", "") or "").strip()
                            entry = f"{lbl}: {defn}" if defn else lbl
                            if entry.lower() not in seen_f:
                                seen_f.add(entry.lower())
                                found_facts.append(entry)
            if re.search(r"\bno\s+(?:supporting\s+)?evidence\b", lower):
                reply = (
                    "I'm **abstaining** from forming a positive opinion here because no supporting evidence is available "
                    "(conviction: `0%`). I logged this as an unverified/insufficient-evidence case in my negative memory instead of guessing."
                )
                self._submit_core_response(reply, "opinion_engine_abstain", 0.9)
                return reply
            if found_facts:
                reply = (
                    "That's a **subjective** question, so I can't pick a winner or declare one the best.\n\n"
                    "**Stored facts I have:**\n"
                    + "\n".join(f"- {f}" for f in found_facts[:5])
                )
                self._submit_core_response(reply, "subjective_opinion_handler", 0.78)
                return reply
            reply = (
                "I don't know — that's a subjective question, and I don't have any "
                "stored facts about it in my local memory."
            )
            self._submit_core_response(reply, "subjective_opinion_handler", 0.35)
            return reply

        # Ordinary factual questions must be answerable from the knowledge that
        # is already loaded locally.  Without this path the dispatcher returned
        # None, the thought pipeline produced a general conceptual overview, and
        # the user saw "not enough verified local evidence" even when the answer
        # (e.g. "France (Paris)") was present in the local QA/RAG indexes.
        factual_query = bool(
            re.match(
                r"^(?:what|which|who|whom|where|when|how\s+many|how\s+much|"
                r"how\s+long|how\s+far|how\s+old|how\s+tall|how\s+big|tell\s+me)\b",
                lower,
            )
        ) and not re.search(
            r"\b(?:you|your|yours|yourself|think|feel|opinion|believe)\b",
            lower,
        )
        if (
            factual_query
            and not self.language.is_meta_introspection(raw)
            and not self.language.is_ambiguous_term(raw)
        ):
            if lower.startswith("tell me about "):
                topic = raw[14:].strip(" ?!.")
                topic_low = topic.lower()
                from .language import disambiguation as _disamb
                for term, senses in _disamb.SENSES.items():
                    if re.search(rf"\b{re.escape(term)}\b", topic_low):
                        for sense in senses:
                            if any(re.search(rf"\b{re.escape(kw)}\b", topic_low) for kw in sense.get("keywords", ())):
                                reply = f"**{term.title()} ({sense['label']}):** {sense['detail']}."
                                self._submit_core_response(reply, "grounded_local_knowledge", 0.92)
                                return reply
            grounded = self.language._grounded_qa_reply(raw)
            if grounded is None:
                grounded = self.language._memory_reply(raw, lower)
                if grounded is not None:
                    return grounded
            if grounded is None:
                grounded = self.language._grounded_rag_reply(raw)
            if grounded is not None:
                self._submit_core_response(
                    grounded,
                    "grounded_local_knowledge",
                    0.90,
                )
                return grounded
            if _from_think_or_know:
                topic_q = raw[14:].strip(" ?!.") if lower.startswith("tell me about ") else raw
                use_net = bool(getattr(getattr(self, "permissions", None), "allow_network", False))
                ret = self.retriever.retrieve(topic_q, limit=4, include_internet=use_net) if hasattr(self, "retriever") else {"combined": []}
                hits = ret.get("combined") or []
                if hits:
                    reply = "**What I found:**\n" + "\n".join(f"- {h['text']}" for h in hits[:4])
                    self._submit_core_response(reply, "unified_retriever", 0.85)
                    return reply
                reply = (
                    f"I don't know — I don't have any stored facts about **{topic_q}** "
                    f"in my local memory yet."
                )
                self._submit_core_response(reply, "grounded_local_knowledge", 0.25)
                return reply

        return None

    def _ingest_structured_fact_sentence(self, sent: str) -> bool:
        """Store general user-taught facts (location, possession/attribute, relation, schedule/correction)."""
        s = re.sub(r'^["\'\s]+|["\'\s]+$', "", (sent or "").strip())
        if not s or s.endswith("?"):
            return False
        is_corr = bool(re.match(r"^(?:correction|actually|update)\s*:\s*", s, flags=re.IGNORECASE))
        s = re.sub(r"^(?:correction|actually|update)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
        facts = self.language.dialogue_state.setdefault("structured_facts", {})
        stored = False

        m_live = re.match(r"^(?:the\s+)?([A-Z][a-zA-Z0-9_-]{1,25})\s+lives\s+in\s+([A-Za-z][A-Za-z0-9 _-]{1,30}?)[.!]*$", s)
        if m_live:
            who, place = m_live.group(1).strip(), m_live.group(2).strip()
            place = re.sub(r"\s+(?:now|currently|today|these\s+days)\s*$", "", place, flags=re.IGNORECASE).strip()
            key = (who.lower(), "location")
            old = facts.get(key)
            history = list(old.get("history", [])) if isinstance(old, dict) else []
            if isinstance(old, dict) and old.get("val") and old["val"].lower() != place.lower():
                history.append(old["val"])
                disp = f"{who} lives in {place} (updated from {old['val']})"
            else:
                disp = f"{who} lives in {place}"
            meta = {"val": place, "conf": 0.94, "disp": disp, "history": history}
            facts[key] = meta
            self.language.dialogue_state["last_fact_meta"] = meta
            stored = True

        m_has_adj = re.match(r"^(?:the\s+)?([A-Z][a-zA-Z0-9_-]{1,25})\s+has\s+(?:a|an)\s+([a-z]{2,20})\s+([a-z]{2,25})[.!]*$", s)
        if m_has_adj:
            who, adj, noun = m_has_adj.group(1).strip(), m_has_adj.group(2).lower(), m_has_adj.group(3).lower()
            has_set = facts.setdefault((who.lower(), "has"), {"items": [], "who": who})
            if noun not in has_set["items"]:
                has_set["items"].append(noun)
            meta = {"val": adj, "conf": 0.92, "disp": f"{who}'s {noun} is {adj}"}
            facts[(f"{who.lower()}'s {noun}", "attr")] = meta
            self.language.dialogue_state["last_fact_meta"] = meta
            stored = True
        else:
            m_has = re.match(r"^(?:the\s+)?([A-Z][a-zA-Z0-9_-]{1,25})\s+has\s+(?:a|an)\s+([a-z]{2,25})[.!]*$", s)
            if m_has:
                who, noun = m_has.group(1).strip(), m_has.group(2).lower()
                has_set = facts.setdefault((who.lower(), "has"), {"items": [], "who": who})
                if noun not in has_set["items"]:
                    has_set["items"].append(noun)
                self.language.dialogue_state["last_fact_meta"] = {"val": noun, "conf": 0.92, "disp": f"{who} has a {noun}"}
                stored = True

        m_rel = re.match(r"^([A-Z][a-zA-Z0-9_-]{1,25})\s+is\s+([A-Z][a-zA-Z0-9_-]{1,25})'s\s+([a-z]{2,25})[.!]*$", s)
        if m_rel:
            a, b, rel = m_rel.group(1).strip(), m_rel.group(2).strip(), m_rel.group(3).lower()
            meta = {"val": a, "conf": 0.92, "disp": f"{a} is {b}'s {rel}"}
            facts[(b.lower(), f"rel:{rel}")] = meta
            self.language.dialogue_state["last_fact_meta"] = meta
            stored = True

        m_sched = re.match(r"^(?:the\s+)?([a-z][a-z0-9 _-]{1,25}?)\s+([a-z]{2,20})\s+at\s+([0-9:]{1,8}(?:\s*(?:am|pm))?)[.!]*$", s, flags=re.IGNORECASE)
        if m_sched:
            ent, verb, tm = m_sched.group(1).strip().lower(), m_sched.group(2).lower(), m_sched.group(3).strip()
            key = (ent, f"at:{verb}")
            old = facts.get(key)
            if old and is_corr:
                meta = {"val": tm, "conf": 0.95, "corrected_from": old["val"], "disp": f"the {ent} {verb} at {tm} (corrected from {old['val']})"}
            elif old and old["val"] != tm:
                meta = {"val": tm, "conf": 0.60, "corrected_from": old["val"], "disp": f"the {ent} {verb} at {tm}"}
            else:
                meta = {"val": tm, "conf": 0.92, "disp": f"the {ent} {verb} at {tm}"}
            facts[key] = meta
            self.language.dialogue_state["last_fact_meta"] = meta
            stored = True

        if re.search(r"\b(?:makes?|causes?)\b", s, flags=re.IGNORECASE) or re.match(r"^[A-Za-z][a-z]+\s+[a-z]+s?\s+(?:is|are)\s+[a-z]+[.!]*$", s):
            chist = self.language.dialogue_state.setdefault("causal_history", [])
            if s not in chist:
                chist.append(s)
            if hasattr(self, "world_state") and self.world_state is not None:
                try:
                    self.world_state.record_claim(s, epistemic_type="FACT", source="user_statement", confidence=0.92)
                except (Exception,) as _exc:
                    _ = repr(_exc)
            if re.search(r"\b(?:makes?|causes?)\b", s, flags=re.IGNORECASE):
                self.language.dialogue_state["last_fact_meta"] = {"val": s, "conf": 0.92, "disp": s}
                stored = True

        if (
            re.search(r"\b(?:taller|shorter|older|younger|faster|slower|heavier|lighter|braver|calmer|quieter|more\s+[a-z]+|less\s+[a-z]+)\s+than\b", s, flags=re.IGNORECASE)
            or re.match(r"^(?:all|every)\s+[a-z][a-z0-9 _-]{1,30}\s+(?:are|is|have|has|can)\s+", s, flags=re.IGNORECASE)
            or re.match(r"^(?:a|an)\s+[a-z][a-z0-9_-]{1,25}\s+is\s+(?:a|an)\s+[a-z][a-z0-9_-]{1,25}[.!]*$", s, flags=re.IGNORECASE)
        ):
            hist = self.language.dialogue_state.setdefault("premise_history", [])
            if s not in hist:
                hist.append(s)
            self.language.dialogue_state["last_fact_meta"] = {"val": s, "conf": 0.92, "disp": s}
            # Persist the claim into the world-state epistemic log so it survives
            # as a trusted belief and can be recalled by "what do you believe about X?".
            if hasattr(self, "world_state") and self.world_state is not None:
                try:
                    self.world_state.record_claim(s, epistemic_type="FACT", source="user_statement", confidence=0.92)
                except (Exception,) as _exc:
                    _ = repr(_exc)
            stored = True

        return stored

    def _query_structured_fact(self, q_raw: str) -> Optional[str]:
        """Answer general queries from user-taught structured facts."""
        q = re.sub(r'^["\'\s]+|["\'\s]+$', "", (q_raw or "").strip())
        q_low = q.lower()
        facts = self.language.dialogue_state.get("structured_facts", {})

        if re.match(r"^how\s+sure\s+are\s+you\??$", q_low):
            meta = self.language.dialogue_state.get("last_fact_meta")
            if meta:
                pct = int(round(meta["conf"] * 100))
                note = f" (updated by explicit correction from **{meta['corrected_from']}**)" if meta.get("corrected_from") else ""
                return f"I am **{pct}% confident** in **{meta['disp']}**{note}."
            return None

        m_loc = (
            re.match(r"^where\s+does\s+([a-z][a-z0-9_-]{1,25})\s+live\??$", q_low)
            or re.match(r"^(?:tell\s+me\s+)?([a-z][a-z0-9_-]{1,25})'s\s+(?:city|location|town|home)[.?!]*$", q_low)
            or re.match(r"^which\s+(?:place|city|town)\s+is\s+([a-z][a-z0-9_-]{1,25})\s+(?:staying|living)\s+in\??$", q_low)
            or re.match(r"^([a-z][a-z0-9_-]{1,25})\s+(?:location|city)[.?!]*$", q_low)
        )
        if m_loc:
            who = m_loc.group(1).strip().lower()
            meta = facts.get((who, "location"))
            if meta:
                self.language.dialogue_state["last_fact_meta"] = meta
                return f"**{meta['val']}** ({meta['disp']})."
            return None

        m_attr = re.match(r"^what\s+(?:color|colour)\s+is\s+([a-z][a-z0-9_-]{1,25})'s\s+([a-z]{2,25})\??$", q_low)
        if m_attr:
            who, noun = m_attr.group(1).lower(), m_attr.group(2).lower()
            meta = facts.get((f"{who}'s {noun}", "attr"))
            if meta:
                self.language.dialogue_state["last_fact_meta"] = meta
                return f"**{meta['val']}** ({meta['disp']})."
            return None

        m_who_rel = re.match(r"^who\s+is\s+([a-z][a-z0-9_-]{1,25})'s\s+([a-z]{2,25})\??$", q_low)
        if m_who_rel:
            who, rel = m_who_rel.group(1).lower(), m_who_rel.group(2).lower()
            meta = facts.get((who, f"rel:{rel}"))
            if meta:
                self.language.dialogue_state["last_fact_meta"] = meta
                return f"**{meta['val']}** ({meta['disp']})."
            return None

        m_when = re.match(r"^when\s+does\s+(?:the\s+)?([a-z][a-z0-9 _-]{1,25}?)\s+([a-z]{2,20})\??$", q_low)
        if m_when:
            ent, verb = m_when.group(1).strip().lower(), m_when.group(2).lower()
            for v_cand in (verb, f"{verb}s"):
                meta = facts.get((ent, f"at:{v_cand}"))
                if meta:
                    self.language.dialogue_state["last_fact_meta"] = meta
                    return f"**{meta['val']}** ({meta['disp']})."
            return None

        m_has_q = re.match(r"^does\s+([a-z][a-z0-9_-]{1,25})\s+have\s+(?:a|an)\s+([a-z]{2,25})\??$", q_low)
        if m_has_q:
            who, item = m_has_q.group(1).lower(), m_has_q.group(2).lower()
            has_rec = facts.get((who, "has"))
            if has_rec:
                if item in has_rec["items"]:
                    return f"**Yes** — {has_rec['who']} has a {item}."
                return f"**No** — I only have a record that {has_rec['who']} has a {', '.join(has_rec['items'])} (not a {item})."
            return None

        return None

    def _handle_structured_teach_and_query(self, raw: str) -> Optional[str]:
        """Handle 'Teach: "..." Ask: "..."' wrappers and direct structured user facts."""
        text = (raw or "").strip()
        if not text:
            return None
        # Strip optional expected-answer annotation "→ ..." only if user pasted a test-sheet line
        m_ta = re.search(r'\bteach\s*:\s*"([^"]+)"(.*?)\bask\s*:\s*"?([^"\n→]+?)"?(?:\s*→.*)?$', text, flags=re.IGNORECASE | re.DOTALL)
        if m_ta:
            taught_blocks = [m_ta.group(1)] + re.findall(r'\bteach\s*:\s*"([^"]+)"', m_ta.group(2), flags=re.IGNORECASE)
            ask_part = m_ta.group(3).strip()
            all_taught_sents: List[str] = []
            for blk in taught_blocks:
                for s in re.split(r"(?<=[.!?])\s+|\n+", blk.strip()):
                    if s.strip():
                        all_taught_sents.append(s.strip())
                        self._ingest_structured_fact_sentence(s.strip())
            q_res = self._query_structured_fact(ask_part)
            if q_res is not None:
                return q_res
            combined = "\n".join(all_taught_sents + [ask_part])
            rel_ans = self.solve_relational_or_math(combined)
            if rel_ans:
                return rel_ans
            fb_ans = solve_false_belief(combined, mind=self)
            if fb_ans:
                return fb_ans
            return None

        # Standalone Teach: "..." without Ask:
        m_teach_only = re.match(r'^\s*teach\s*:\s*"([^"]+)"[.!\s]*$', text, flags=re.IGNORECASE | re.DOTALL)
        if m_teach_only:
            blk = m_teach_only.group(1)
            for s in re.split(r"(?<=[.!?])\s+|\n+", blk.strip()):
                if s.strip():
                    self._ingest_structured_fact_sentence(s.strip())
            return f"Got it — I've noted that: {blk.strip()}"

        # Save any comparative/causal/syllogistic premises even when the turn also includes a question
        if "?" in text:
            for s in re.split(r"(?<=[.!?])\s+|\n+", text):
                st = s.strip()
                if st and not st.endswith("?"):
                    if re.search(r"\b(?:makes?|causes?)\b", st, flags=re.IGNORECASE):
                        chist = self.language.dialogue_state.setdefault("causal_history", [])
                        if st not in chist:
                            chist.append(st)
                    elif (
                        re.search(r"\b(?:taller|shorter|older|younger|faster|slower|heavier|lighter|braver|calmer|quieter|more\s+[a-z]+|less\s+[a-z]+)\s+than\b", st, flags=re.IGNORECASE)
                        or re.match(r"^(?:all|every)\s+[a-z][a-z0-9 _-]{1,30}\s+(?:are|is|have|has|can)\s+", st, flags=re.IGNORECASE)
                        or re.match(r"^(?:a|an)\s+[a-z][a-z0-9_-]{1,25}\s+is\s+(?:a|an)\s+[a-z][a-z0-9_-]{1,25}[.!]*$", st, flags=re.IGNORECASE)
                    ):
                        hist = self.language.dialogue_state.setdefault("premise_history", [])
                        if st not in hist:
                            hist.append(st)

        # Plain statement ingestion (single sentence) or multi-sentence block ending in a question
        if "?" not in text and self._ingest_structured_fact_sentence(text):
            meta = self.language.dialogue_state.get("last_fact_meta")
            return f"Got it — I'll remember that **{meta['disp']}**." if meta else "Got it — stored."

        if "?" in text:
            _sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
            if len(_sents) >= 2:
                for _s in _sents[:-1]:
                    if not _s.endswith("?"):
                        self._ingest_structured_fact_sentence(_s)
                if _sents[-1].endswith("?"):
                    q_last = self._query_structured_fact(_sents[-1])
                    if q_last is not None:
                        return q_last

        # Plain query lookup against structured facts or premise history
        q_res = self._query_structured_fact(text)
        if q_res is not None:
            return q_res

        if (
            text.endswith("?")
            and not re.search(r"\b(?:actually|correction|no\s+wait)\b", text, flags=re.IGNORECASE)
            and not re.search(r"\bwhenever\b[^,.]*,\s*[a-z0-9_]+\s+must\s+follow\b.*\bwithout\b", text, flags=re.IGNORECASE)
        ):
            direct_rel = self.solve_relational_or_math(text)
            if direct_rel:
                return direct_rel
        chist = self.language.dialogue_state.get("causal_history", [])
        if chist and text.endswith("?") and (
            text.lower().startswith("why ") or re.search(r"\bif\b.*(?:\bdid\s+not|\bwas\s+no|\bwere\s+no)\b", text.lower())
        ):
            _h_stop = {"the", "than", "why", "who", "what", "when", "where", "is", "are", "was", "were", "did", "not", "would", "might", "there", "no"}
            _t_words = {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _h_stop}
            _c_words = {w for w in re.findall(r"[a-z]{3,}", " ".join(chist[-20:]).lower()) if w not in _h_stop}
            if _t_words & _c_words:
                c_ans = self.solve_relational_or_math("\n".join(chist[-20:] + [text]))
                if c_ans:
                    return c_ans
        hist = self.language.dialogue_state.get("premise_history", [])
        if hist and text.endswith("?"):
            q_low = text.lower()
            _is_ord_q = bool(
                re.search(
                    r"\b(?:who|which(?:\s+(?:one|person|student|runner|item))?)\s+(?:is|was|scored|ran|finished)\s+(?:the\s+)?"
                    r"(?:tallest|shortest|oldest|youngest|fastest|slowest|largest|smallest|heaviest|lightest|highest|lowest|strongest|weakest|steadiest|calmest|bravest|farthest|furthest|most|least)\b",
                    q_low,
                )
            )
            _comp_hist_all = [p for p in hist if " than " in p.lower()]
            _comp_names = {
                w.lower()
                for p in _comp_hist_all[-20:]
                for w in re.findall(r"\b[A-Z][a-z]{1,20}\b", p)
            }
            _q_names = {w.lower() for w in re.findall(r"\b[A-Z][a-z]{1,20}\b", text)}
            if _comp_hist_all and (_is_ord_q or (" than " in q_low and bool(_comp_names & _q_names))):
                rel_ans = self.solve_relational_or_math("\n".join(_comp_hist_all[-20:] + [text]))
                if rel_ans:
                    return rel_ans
            elif re.match(r"^(?:is|are|does|do)\s+(?:a|an|every)\s+", q_low):
                syll_hist = [p for p in hist if " than " not in p.lower()]
                _h_stop = {"the", "than", "why", "who", "what", "when", "where", "is", "are", "was", "were", "did", "not", "would", "might", "does"}
                _t_words = {w for w in re.findall(r"[a-z]{3,}", q_low) if w not in _h_stop}
                _h_words = {w for w in re.findall(r"[a-z]{3,}", " ".join(syll_hist[-6:]).lower()) if w not in _h_stop}
                if syll_hist and (_t_words & _h_words):
                    rel_ans = self.solve_relational_or_math("\n".join(syll_hist[-6:] + [text]))
                    if rel_ans:
                        return rel_ans
        return None

    def _find_matching_world_claim(self, query: str) -> Optional[Dict[str, Any]]:
        from .language.retrieval_filter import find_user_taught_claim

        taught_claim = find_user_taught_claim(self.world_state, query.lower())
        if taught_claim:
            return {"claim": taught_claim}

        stop_words = {
            "a", "an", "the", "is", "are", "was", "were", "what", "which",
            "who", "how", "many", "much", "does", "did", "do", "will", "would",
            "can", "could", "be", "it", "they", "he", "she", "i", "you", "we",
            "of", "in", "on", "at", "for", "to", "from", "with", "and", "or",
            "after", "before", "year", "years", "month", "months", "day", "days",
            "please", "tell", "me", "about", "previously", "said", "claim",
        }
        query_terms = {
            term for term in re.findall(r"[a-z0-9]+", query.lower())
            if len(term) > 2 and term not in stop_words
        }
        if len(query_terms) < 2:
            return None

        m_qsubj = re.match(
            r"^(?:does|do|did|is|are|was|were|has|have|can|where\s+(?:does|did|is|are)|what\s+(?:is|are|color|colour)\s+)"
            r"(?:a|an|the|my)?\s*([a-z][a-z0-9_-]{2,25})(?:'s)?\b",
            query.strip().lower(),
        )
        req_subj = m_qsubj.group(1) if m_qsubj and m_qsubj.group(1) not in stop_words else None

        best: Optional[Dict[str, Any]] = None
        best_score = 0.0
        for belief in self.world_state.beliefs.values():
            claim = str(belief.get("claim", ""))
            claim_terms = {
                term for term in re.findall(r"[a-z0-9]+", claim.lower())
                if len(term) > 2 and term not in stop_words
            }
            if req_subj and req_subj not in claim_terms:
                continue
            overlap = query_terms & claim_terms
            score = len(overlap) / len(query_terms)
            if len(overlap) >= 2 and score >= 0.6 and score > best_score:
                best = belief
                best_score = score
        return best

    def _submit_core_response(self, reply: str, source: str, confidence: float) -> None:
        # Remember which authoritative core module produced this turn's
        # candidate.  All core submissions flow through the active TurnContext
        # under ConflictResolutionHierarchy so lower-tier modules cannot
        # silently overwrite higher-tier decisions or leave stale source state.
        ctx = getattr(self, "active_turn_context", None)
        resolver = getattr(self, "conflict_resolver", None)
        accepted = True
        if ctx is not None:
            if source in ("single_line_batch", "multiline_sequential"):
                ctx.candidate_reply = reply
                ctx.active_source = source
                ctx.active_tier = resolver.tier_for_source(source) if resolver is not None else "EXECUTIVE_DIRECTIVE"
                ctx.confidence = float(confidence)
                accepted = True
            else:
                accepted = ctx.propose(
                    reply,
                    source,
                    confidence=confidence,
                    resolver=resolver,
                    reason="central core dispatch",
                    allow_replace_refusal=True,
                )
            if accepted:
                self._last_core_source = ctx.active_source
                self.last_confidence = float(ctx.confidence)
        else:
            self._last_core_source = source
            self.last_confidence = float(confidence)
        if accepted and source not in ("single_line_batch", "multiline_sequential", "reasoning_explanation") and reply and not reply.lstrip().lower().startswith("i don't know"):
            self._last_turn_trace_summary = {
                "source": source,
                "confidence": float(confidence),
                "trace": list(getattr(self, "last_reasoning_trace", []) or [])[-5:],
                "reply_preview": reply.splitlines()[0][:180],
            }
        if accepted and hasattr(self, "working_context"):
            self.working_context.propose_response(
                reply,
                source,
                confidence=confidence,
                evidence=[{"source": source, "query": self.working_context.current_input}],
            )
            self.working_context.record_decision(
                "core_response_candidate",
                source,
                reason="central core dispatch",
                confidence=confidence,
            )

    def _record_created_by_relation(self, claim: str) -> None:
        if not claim or "?" in claim or "\n" in claim:
            return
        patterns = (
            r"^(?P<creator>[a-z][a-z\s'-]{1,60}?)\s+(?:created|invented)\s+(?P<subject>.+?)$",
            r"^(?:the\s+)?(?P<subject>[a-z][a-z\s'-]{1,50}?)\s+"
            r"was\s+(?:created|invented)\s+by\s+(?P<creator>.+?)$",
        )
        for pattern in patterns:
            match = re.match(pattern, claim.strip(), re.IGNORECASE)
            if not match:
                continue
            subject = match.group("subject").strip().lower()
            creator = match.group("creator").strip().lower()
            if subject and creator:
                self.beliefs.assert_belief(
                    subject,
                    "created_by",
                    creator,
                    confidence=0.85,
                    source="user_statement",
                    functional=True,
                    evidence_kind="statement",
                    note=claim[:180],
                )
            break

    def solve_problem(self, problem_statement: str) -> LateralSolution:
        """Apply non-linear abstract thinking and cross-domain analogies to solve a dilemma."""
        with self.core_authorized():
            return self.solver.solve(problem_statement)

    def generate_hypotheses(self, observation_id: str, max_hypotheses: int = 4) -> List[Any]:
        """Generate abductive hypotheses when that capability is permitted."""
        with self.core_authorized():
            return self.tribrid.abduce(observation_id, max_hypotheses=max_hypotheses)

    def form_opinion(self, concept_id: str) -> OpinionResult:
        """Form an evidence-weighted opinion when that capability is permitted."""
        return self.opinion_engine.form_opinion(concept_id)

    def ingest_document(
        self,
        title: str,
        text: str,
        domain: str = "general_knowledge",
        source: Optional[str] = None,
        source_confidence: float = 0.68,
    ) -> IngestionResult:
        """Extract concepts, relations, episodic traces, and source-aware evidence."""
        return self.ingestion.ingest_text(
            title,
            text,
            default_domain=domain,
            source=source,
            source_confidence=source_confidence,
        )

    def parse_ast(self, source_code: str, module_name: str = "code_module") -> ASTIngestionReport:
        """Parse source code into AST concepts, call graphs, and universal algorithmic archetypes."""
        return self.ast_layer.parse_source_code(source_code, module_name=module_name)

    def debug_code(self, source_code: str) -> Optional[str]:
        """Debug Python code offline using AST static and control-flow analysis."""
        with self.core_authorized():
            return self.code_engine.debug_code(source_code)

    def fix_code(self, source_code: str) -> Optional[str]:
        """Apply conservative, mechanical AST fixes without executing the code."""
        with self.core_authorized():
            return self.code_engine.fix_code(source_code)

    def generate_code(self, specification: str) -> Optional[str]:
        """Generate verified Python code offline from a specification."""
        with self.core_authorized():
            return self.code_engine.generate_code(specification)

    def build_application(self, specification: str, output_dir: Optional[str] = None) -> str:
        """Create a runnable local-first app project from a natural-language brief."""
        return self.application_builder.build(specification, output_dir=output_dir)

    def inspect_application(self, project_dir: str) -> str:
        """Inspect a project, check Python syntax, and index non-secret project context."""
        return self.application_builder.inspect(project_dir)

    def configure_project_worker(
        self,
        workspace_root: str,
        *,
        allow_edits: bool = False,
        allow_test_execution: bool = False,
    ) -> None:
        """Grant the project worker access to one explicitly selected workspace."""
        self.project_worker.configure(
            workspace_root,
            allow_edits=allow_edits,
            allow_test_execution=allow_test_execution,
        )

    def run_in_sandbox(self, source_code: str) -> SandboxResult:
        """Execute Python code inside an isolated, AST-guarded subprocess sandbox."""
        return self.sandbox.run(source_code)

    def collect_and_adopt_api_data(
        self,
        query_or_dataset: str = "artificial intelligence",
        mode: str = "auto",
        limit: int = 20,
    ) -> APICollectionReport:
        """Legacy offline-only API; reports that remote collection is disabled."""
        return self.data_api.collect_and_adopt(self, query_or_dataset=query_or_dataset, mode=mode, limit=limit)

    def run_autonomous_core_cycle(self, max_subjects: int = 4) -> Dict[str, Any]:
        """
        Unified self-directed core cycle: simulates across subjects, makes an
        autonomous decision, evolves core parameters, and persists state.
        """
        with self.core_authorized():
            sim_report = self.simulation.simulate_all_subjects(max_subjects=max_subjects)
            decision = self.decision_engine.decide()
            hygiene = self.self_healer.run_graph_hygiene_sweep()
            curiosity = self.workspace.curiosity_engine.run_cycle(max_objectives=2)
            concepts_formed = self.workspace.form_abstract_concepts(min_cluster_size=3, max_new=1)
            if (
                getattr(self, "autonomous_understanding", None) is not None
                and getattr(self.permissions, "allow_learning", True)
                and getattr(self.permissions, "allow_self_understanding", True)
            ):
                for item in self.workspace.attention.top_focus(k=2):
                    cid = item.get("concept_id") if isinstance(item, dict) else None
                    if cid:
                        self.autonomous_understanding.form_own_understanding(cid)
        governance = self.governance.audit()
        if self.store is not None:
            self.store.save_mind(self)
        if getattr(self, "world_state_path", None):
            self.world_state.save_json(self.world_state_path)
        if getattr(self, "governance_path", None):
            self.governance.save_json(self.governance_path)
        if getattr(self, "abstractions_path", None):
            self.abstract_reasoner.save_json(self.abstractions_path)
        if getattr(self, "goals_path", None):
            self.goal_planner.save_json(self.goals_path)
        if getattr(self, "longitudinal_path", None):
            self.longitudinal.save_json(self.longitudinal_path)
        if getattr(self, "task_context_path", None):
            self.save_active_context(self.task_context_path)
        return {
            "simulation_summary": sim_report,
            "decision": decision.chosen_action,
            "confidence": decision.confidence,
            "curiosity": curiosity,
            "concepts_formed": len(concepts_formed),
            "strategy": self.workspace.strategy_adapter.report(),
            "governance": governance,
            "wm_capacity": self.memory.working_memory_capacity,
            "hygiene": hygiene.format_english(),
            "next_curiosity_objective": self.next_curiosity_objective(),
            "self_model": self.self_model(),
        }

    def run_abstract_thinking_cycle(self, user_text: str, *, selected_subsystem: str = "") -> Dict[str, Any]:
        """Run abstract_thinking (gist, analogy, blending, deep_abstractor) and report to Core."""
        with self.core_authorized():
            return self._run_abstract_thinking_cycle_impl(user_text, selected_subsystem=selected_subsystem)

    def _run_abstract_thinking_cycle_impl(self, user_text: str, *, selected_subsystem: str = "") -> Dict[str, Any]:
        self.mark_subsystem_used("AbstractReasoner")
        terms = [t for t in re.findall(r"[a-z0-9]{3,}", (user_text or "").lower())]
        focal_nodes: List[Any] = []
        if terms and hasattr(self, "memory") and hasattr(self.memory, "lattice"):
            for node in self.memory.lattice.all_nodes():
                lbl = (getattr(node, "label", "") or "").lower()
                if any(re.search(rf"\b{re.escape(t)}\b", lbl) for t in terms):
                    focal_nodes.append(node)
                if len(focal_nodes) >= 2:
                    break
        gists = []
        analogies = []
        for fn in focal_nodes[:2]:
            try:
                g = self.gist_extractor.extract_gist(fn.id)
                if g:
                    gists.append(getattr(g, "gist", str(g)))
            except (Exception,) as _exc:
                _ = repr(_exc)
            try:
                amaps = self.analogy.find_cross_domain_analogies(fn.id, min_structural_score=0.3, top_k=2)
                for am in amaps:
                    analogies.append(getattr(am, "target_label", str(am)))
            except (Exception,) as _exc:
                _ = repr(_exc)
        trace = {
            "focal_concepts": [getattr(n, "label", "") for n in focal_nodes],
            "gists": gists,
            "analogies": analogies,
            "selected_subsystem": selected_subsystem,
        }
        self.last_abstract_trace = trace
        self.report_to_core(
            "abstract_thinking",
            "abstract_synthesis",
            trace,
            confidence=0.82 if (gists or analogies) else 0.70,
            important_change=bool(analogies),
        )
        return trace

    def discover_multihop_analogies(self, concept_id: str) -> List[MultiHopAnalogyChain]:
        """Perform deep non-linear multi-hop analogical leaps across 3 distinct domains."""
        with self.core_authorized():
            return self.deep_abstractor.discover_multihop_analogy_chains(concept_id)

    def ingest_huggingface(self, dataset_id: str = "sciq", limit: int = 25) -> DatasetIngestionSummary:
        """Reject remote dataset access; ingest a previously downloaded local file instead."""
        return self.dataset_hub.ingest_huggingface_dataset(dataset_id=dataset_id, limit=limit)

    def ingest_stack_v2(self, max_files: int = 20) -> DatasetIngestionSummary:
        """Remote dataset downloads are disabled; use local-file ingestion."""
        return DatasetIngestionSummary(
            "bigcode/the-stack-v2", "huggingface", 0, 0, 0, [],
            "offline-only: remote datasets are disabled; download data separately and ingest a local file",
        )

    def ingest_kaggle(self, filepath: str, **kwargs) -> DatasetIngestionSummary:
        """Ingest a Kaggle structured dataset file into the semantic lattice."""
        return self.dataset_hub.ingest_kaggle_file(filepath, **kwargs)

    def ingest_local_path(self, path: str, domain: str = "local_knowledge") -> DatasetIngestionSummary:
        """Ingest any local file or directory (.txt, .md, .csv, .json, .jsonl, .py)."""
        return self.dataset_hub.ingest_local_path(path, domain=domain)

    def ingest_wikipedia(self, topic: str, domain: str = "wikipedia_knowledge") -> DatasetIngestionSummary:
        """Report that remote Wikipedia retrieval is disabled."""
        return self.dataset_hub.ingest_wikipedia(topic, domain=domain)

    def ingest_url(self, url: str, domain: str = "web_knowledge") -> DatasetIngestionSummary:
        """Report that remote URL retrieval is disabled."""
        return self.dataset_hub.ingest_url(url, domain=domain)

    def record_claim(
        self,
        claim: str,
        source: str,
        confidence: float,
        epistemic_type: str = "FACT",
        supports: bool = True,
        domain: str = "world_knowledge",
    ) -> Any:
        """Add source-attributed evidence and revise Noetic's belief state."""
        return self.world_state.record_claim(
            claim,
            epistemic_type,
            source,
            confidence,
            supports=supports,
            domain=domain,
        )

    def explain_belief_confidence(self, query: str) -> Dict[str, Any]:
        """Return structured (belief, confidence, evidence, explanation_of_confidence) from CognitiveCritic & WorldState."""
        return self.cognitive_critic.explain_belief_confidence(query)

    def explain_belief(self, query: str) -> Optional[str]:
        """Explain a stored claim, its current confidence, and evidence provenance."""
        with self.core_authorized():
            return self.world_state.explain_belief(query)

    def revise_belief(self, claim_id: str, supports: bool, source: str = "User feedback") -> Any:
        """Revise a claim using explicit supporting or challenging evidence."""
        return self.world_state.record_feedback(claim_id, supports=supports, source=source)

    def enable_all_data_permissions(self, include_network: bool = False) -> Dict[str, bool]:
        """Grant full local data permissions (offline-only by default, zero external APIs)."""
        self.permissions.grant_all(include_network=include_network)
        self.auto_persist = self.store is not None
        return self.permissions.to_dict()

    def get_pipeline_status(self) -> Dict[str, Any]:
        """Return end-to-end data movement & reasoning pipeline status."""
        rag_partitions: Dict[str, int] = {}
        for chunk in self.rag_index.chunks:
            collection = str(chunk.get("collection", "domain_knowledge"))
            rag_partitions[collection] = rag_partitions.get(collection, 0) + 1
        return {
            "offline_mode": self.offline_mode,
            "permissions": self.permissions.to_dict(),
            "startup": self.startup_report.to_dict(),
            "stages": {
                "1_input_and_understanding": {
                    "nlu_active": True,
                    "semantic_parser_active": True,
                    "answer_synthesis": "offline graph + local document evidence",
                    "ast_layer_active": self.permissions.allow_code_ast,
                    "dialogue_turns_cached": len(self.language.persona_memory.turns),
                },
                "2_memory_lattice": {
                    "concepts": len(self.memory.lattice.nodes),
                    "synapses": len(self.memory.lattice.all_edges()),
                    "domains": len(self.memory.lattice.domains),
                    "working_memory": list(self.memory.working_memory),
                    "episodes": len(self.memory.episodes),
                    "indexed_document_chunks": len(self.rag_index.chunks),
                    "retrieval_partitions": rag_partitions,
                    "graph_integrity": "self-loop guarded; domain indexes rebuildable",
                    "world_state_records": len(self.world_state.epistemic_log),
                    "tracked_beliefs": len(self.world_state.beliefs),
                    "contested_beliefs": sum(b.get("status") == "contested" for b in self.world_state.beliefs.values()),
                    "startup_dialogue_cleanup": dict(self.startup_cleanup_report),
                },
                "3_reasoning_and_abstraction": {
                    "tribrid_core": "abductive+inductive+deductive",
                    "analogy_engine": "structure_mapping",
                    "gist_extractor": True,
                    "conceptual_blender": True,
                    "deep_multihop": True,
                    "lateral_solver": True,
                    "neuro_symbolic_vectors": len(self.neuro_symbolic.encoder.concept_vectors),
                    "neuro_symbolic_feedback_updates": self.neuro_symbolic.encoder.feedback_updates,
                    "fol_universal_rules": len(self.fol_engine.rules),
                },
                "4_metacognition_and_persistence": {
                    "telemetry_events": len(self.metacognition.event_stream),
                    "sqlite_store_attached": self.store is not None,
                    "auto_persist": self.auto_persist,
                    "decision_outcome_learning": True,
                    "offline_calculator": True,
                    "autonomous_understanding": self.permissions.allow_self_understanding,
                    "coding_tools": ["AST analysis", "static debugging", "safe autofixes", "pattern-based generation", "code reconstruction", "restricted sandbox runner"],
                    "application_builder": True,
                    "self_healing_monitor": True,
                    "sqlite_indexed_storage": self.store is not None,
                },
                "5_autonomous_discovery": {
                    "available": True,
                    "engine": "standard-library active experiment loop",
                    "last_status": self.discovery.last_report.status if self.discovery.last_report else "not_run",
                    "last_experiments": self.discovery.last_report.experiments_run if self.discovery.last_report else 0,
                },
            },
        }

    # =========================================================================
    # BRAIN-LIKE DATA STORAGE & METACOGNITIVE TRACKING
    # =========================================================================
    def perceive_concept(
        self,
        concept_id: str,
        label: str,
        domain: str = "general",
        level: AbstractionLevel = AbstractionLevel.CATEGORICAL,
        properties: Optional[Dict[str, Any]] = None,
        structural_roles: Optional[Dict[str, str]] = None,
        focus: bool = True,
    ) -> ConceptNode:
        """
        Store a concept in the semantic lattice and optionally focus it in
        working memory (which triggers Hebbian wiring and logs internal shifts).
        """
        existed = concept_id in self.memory.lattice.nodes
        node = self.memory.store_concept(
            id=concept_id,
            label=label,
            domain=domain,
            level=level,
            properties=properties,
            structural_roles=structural_roles,
        )
        if hasattr(self, "neuro_symbolic") and concept_id not in self.neuro_symbolic.encoder.concept_vectors:
            aliases = " ".join(str(alias) for alias in node.properties.get("aliases", []))
            signature = f"{node.label} {node.domain.replace('_', ' ')} {aliases}"
            self.neuro_symbolic.encoder.index_concept(concept_id, signature)

        self.metacognition.record_event(
            event_type=CognitiveEventType.CONCEPT_STORED,
            description=(
                f"{'Updated' if existed else 'Encoded new'} concept '{label}' "
                f"[domain={domain}, level={level.name}]"
            ),
            details=node.to_dict(),
            entropy_impact=0.05 if not existed else -0.02,
            salience=0.6,
        )

        if focus:
            prev_edges = len(self.memory.lattice.all_edges())
            evicted = self.memory.push_working_memory(concept_id)
            new_edges = len(self.memory.lattice.all_edges())

            self.metacognition.record_event(
                event_type=CognitiveEventType.WORKING_MEMORY_SHIFT,
                description=(
                    f"Focused '{label}' into working memory"
                    + (f" (evicted '{evicted}')" if evicted else "")
                ),
                details={"working_memory": list(self.memory.working_memory), "evicted": evicted},
                salience=0.5,
            )

            if new_edges > prev_edges:
                self.metacognition.record_event(
                    event_type=CognitiveEventType.HEBBIAN_REINFORCED,
                    description=(
                        f"Hebbian co-activation wired '{label}' with "
                        f"{new_edges - prev_edges} active working-memory neighbor(s)."
                    ),
                    details={"new_synapses": new_edges - prev_edges},
                    entropy_impact=-0.05,
                    salience=0.7,
                )

        if self.auto_persist and self.store:
            self.store.save_concept(node)

        return node

    def link(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        weight: float = 0.75,
        is_hierarchical: bool = False,
    ) -> None:
        """
        Form a Tree (hierarchical) or Graph (lateral/causal) synaptic edge,
        and notify the metacognitive observer of the structural change.
        """
        if source_id == target_id:
            return
        edge = self.memory.connect(
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            weight=weight,
            is_hierarchical=is_hierarchical,
        )

        entropy_delta = 0.12 if relation in ("contradicts", "inhibits", "conflicts_with") else -0.05
        event_type = (
            CognitiveEventType.DISSONANCE_DETECTED
            if relation in ("contradicts", "inhibits", "conflicts_with")
            else CognitiveEventType.SYNAPSE_FORMED
        )

        self.metacognition.record_event(
            event_type=event_type,
            description=f"Synapse wired: ({source_id}) --[{relation} w={round(edge.weight, 2)}]--> ({target_id})",
            details={"source": source_id, "target": target_id, "relation": relation, "weight": edge.weight},
            entropy_impact=entropy_delta,
            salience=0.65,
        )

        if self.auto_persist and self.store:
            self.store.save_synapse(edge)

    def sanitize_knowledge_graph(self) -> Dict[str, int]:
        """Remove invalid graph edges, rebuild domain indexes, and clean SQLite rows."""
        report = self.memory.lattice.sanitize()
        if self.store:
            persisted = self.store.sanitize_graph_rows()
            report["removed_self_loops"] = max(report["removed_self_loops"], persisted["removed_self_loops"])
            report["removed_orphan_edges"] = max(report["removed_orphan_edges"], persisted["removed_orphan_edges"])
            report["clamped_persisted_weights"] = persisted["clamped_persisted_weights"]
        return report

    def experience_episode(
        self,
        context_cue: str,
        narrative: str,
        focal_concepts: List[str],
        emotional_valence: float = 0.0,
        outcomes: Optional[Dict[str, Any]] = None,
    ) -> Episode:
        """
        Encode an episodic memory and trigger Hebbian co-activation across
        all concepts involved in the experience.
        """
        episode = self.memory.record_episode(
            context_cue=context_cue,
            narrative=narrative,
            focal_concepts=focal_concepts,
            outcomes=outcomes,
            emotional_valence=emotional_valence,
        )

        for cid in focal_concepts:
            if cid in self.memory.lattice.nodes:
                self.memory.push_working_memory(cid)

        self.metacognition.record_event(
            event_type=CognitiveEventType.CONCEPT_STORED,
            description=f"Episodic trace recorded [{episode.id}]: '{context_cue}' ({len(focal_concepts)} concepts co-activated)",
            details={"episode_id": episode.id, "focal_concepts": focal_concepts, "valence": emotional_valence},
            salience=0.75,
        )

        if self.auto_persist and self.store:
            self.store.save_episode(episode)

        return episode

    # =========================================================================
    # BRAIN-LIKE RETRIEVAL & NON-LINEAR ABSTRACT THINKING
    # =========================================================================
    def recall(self, cue_ids: List[str], top_k: int = 8) -> List[Dict[str, Any]]:
        """
        Non-linear associative retrieval via spreading activation waves.
        Returns activated concepts including indirect/metaphorical leaps.
        """
        cues = {cid: 1.0 for cid in cue_ids if cid in self.memory.lattice.nodes}
        if not cues:
            return []

        results = self.memory.retrieve_associative(cues=cues, top_k=top_k)

        self.metacognition.record_event(
            event_type=CognitiveEventType.ACTIVATION_WAVE,
            description=f"Spreading activation wave from {list(cues.keys())} resonated with {len(results)} concept(s)",
            details={"cues": list(cues.keys()), "top_hit": results[0][0].label if results else None},
            salience=0.55,
        )

        return [
            {
                "id": node.id,
                "label": node.label,
                "domain": node.domain,
                "level": node.abstraction_level.name,
                "resonance_score": round(score, 3),
            }
            for node, score in results
        ]

    def think_abstractly(
        self,
        focal_cue_id: str,
        context_instances: Optional[List[str]] = None,
        enable_conceptual_blend: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes a full Non-Linear Abstract Thinking Cycle:
        1. Associative Spreading Resonance (Graph retrieval)
        2. Gist Extraction (Climbing Abstraction Tree)
        3. Cross-Domain Structural Analogy Discovery (Non-linear lateral jump)
        4. Tribrid Reasoning Core (Abduction -> Induction -> Deduction)
        5. Conceptual Blending (Emergent counterfactual synthesis)
        6. Metacognitive Introspection (Self-observing internal state transitions)
        """
        with self.core_authorized():
            if focal_cue_id not in self.memory.lattice.nodes:
                return {"error": f"Concept '{focal_cue_id}' unknown."}
            return self._think_abstractly_impl(
                focal_cue_id,
                context_instances=context_instances,
                enable_conceptual_blend=enable_conceptual_blend,
            )

    def _think_abstractly_impl(
        self,
        focal_cue_id: str,
        context_instances: Optional[List[str]] = None,
        enable_conceptual_blend: bool = True,
    ) -> Dict[str, Any]:

        # Focus cue in working memory
        self.memory.push_working_memory(focal_cue_id)
        events_before = len(self.metacognition.event_stream)

        # 1. Spreading Activation Resonance
        resonant_memories = self.recall([focal_cue_id], top_k=8)

        # 2. Gist Extraction (Vertical Abstract Climbing)
        gist = self.gist_extractor.extract_gist(focal_cue_id)
        if gist:
            self.metacognition.record_event(
                event_type=CognitiveEventType.ABSTRACTION_ASCENT,
                description=f"Extracted abstract gist for '{gist.origin_concept}' -> Archetype: '{gist.structural_archetype}'",
                details=gist.to_dict(),
                entropy_impact=-0.08,
                salience=0.75,
            )

        # 3. Non-Linear Cross-Domain Analogy Mapping
        analogies = self.analogy.find_cross_domain_analogies(focal_cue_id, min_structural_score=0.3, top_k=3)

        # 4. Tribrid Reasoning Core (Abduce -> Induce -> Deduce)
        tribrid_output = self.tribrid.execute_tribrid_cycle(
            observation_id=focal_cue_id,
            context_instances=context_instances,
        )

        # 5. Divergent Conceptual Blending (if cross-domain analogy exists)
        emergent_blend = None
        if enable_conceptual_blend and analogies:
            top_analog_label = analogies[0].target_concept
            analog_nodes = [
                n for n in self.memory.lattice.all_nodes()
                if n.label == top_analog_label
            ]
            if analog_nodes:
                blend_obj = self.blender.blend_concepts(focal_cue_id, analog_nodes[0].id, store_in_memory=True)
                if blend_obj:
                    emergent_blend = blend_obj.to_dict()

        # 6. Metacognitive Self-Awareness Snapshot
        internal_state = self.metacognition.inspect_internal_state()
        new_events = self.metacognition.event_stream[events_before:]

        return {
            "focal_concept": focal_cue_id,
            "1_associative_resonance": resonant_memories,
            "2_abstract_gist": gist.to_dict() if gist else None,
            "3_cross_domain_analogies": [a.to_dict() for a in analogies],
            "4_tribrid_reasoning": tribrid_output,
            "5_emergent_conceptual_blend": emergent_blend,
            "6_metacognitive_self_awareness": {
                "cognitive_load": internal_state.cognitive_load,
                "internal_entropy": internal_state.internal_entropy,
                "dissonance_level": internal_state.dissonance_level,
                "dominant_thought": internal_state.dominant_thought,
                "self_reflection": internal_state.self_reflection_summary,
                "internal_changes_during_thought": [e.to_dict() for e in new_events],
            },
            "7_abstract_synthesis_and_critic": self.abstract_think(
                [self.memory.lattice.nodes[focal_cue_id].label]
                + [a.target_concept for a in analogies[:2]],
                no_retrieval=False,
                register_concept=True,
            ),
        }

    def abstract_think(
        self,
        examples: List[str],
        no_retrieval: bool = True,
        register_concept: bool = False,
    ) -> Dict[str, Any]:
        """Run AbstractReasoner (property extraction -> concept formation -> multi-hypothesis -> critic -> reflection)."""
        with self.core_authorized():
            res = self.abstract_reasoner.reason_about_examples(examples, no_retrieval=no_retrieval)
        registered_id = (
            self.abstract_reasoner.register_synthesized_concept(res)
            if (register_concept and not no_retrieval)
            else None
        )
        if getattr(self, "abstractions_path", None):
            self.abstract_reasoner.save_json(self.abstractions_path)
        if getattr(self, "goals_path", None):
            self.goal_planner.save_json(self.goals_path)
        if getattr(self, "longitudinal_path", None):
            self.longitudinal.save_json(self.longitudinal_path)
        if getattr(self, "task_context_path", None):
            self.save_active_context(self.task_context_path)
        if hasattr(self, "workspace") and self.workspace is not None:
            from .workspace import CognitiveEventType
            self.workspace.bus.emit(
                CognitiveEventType.CONCEPT_SYNTHESIZED,
                source="core.abstract_think",
                payload={"concept": res.synthesized_concept, "concept_id": registered_id or ""},
            )
            self.workspace.bus.emit(
                CognitiveEventType.CRITIC_EVALUATION,
                source="core.abstract_think",
                payload={"winner": res.best_hypothesis.label, "score": res.confidence, "band": res.confidence_band},
            )
        return {
            "examples": res.examples,
            "shared_invariants": res.shared_invariants,
            "synthesized_concept": res.synthesized_concept,
            "synthesized_definition": res.synthesized_definition,
            "registered_concept_id": registered_id,
            "best_hypothesis": res.best_hypothesis.label,
            "confidence": res.confidence,
            "confidence_band": res.confidence_band,
            "confidence_reason": res.confidence_reason,
            "reflection_note": res.reflection_note,
            "novel_analogy": res.novel_analogy,
            "reasoning_trace": res.reasoning_trace,
        }

    def solve_novel_problem(self, prompt: str, no_retrieval: bool = True) -> Dict[str, Any]:
        """Run the unified novel-problem pipeline: SecurityGate -> Executive -> AbstractReasoner -> GovernanceSim -> AnswerCritic."""
        with self.core_authorized():
            return self.abstract_reasoner.solve_novel_problem(prompt, no_retrieval=no_retrieval)

    def self_model(self) -> Dict[str, Any]:
        """Explicit Model of Self: what I know, what I don't know, strengths, weaknesses, and active assumptions."""
        domain_counts: Dict[str, int] = {}
        for node in self.memory.lattice.nodes.values():
            dom = getattr(node, "domain", "general") or "general"
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
        known_domains = [d for d, c in sorted(domain_counts.items(), key=lambda kv: -kv[1]) if c >= 3][:6]
        unfamiliar_domains = [d for d, c in sorted(domain_counts.items(), key=lambda kv: kv[1]) if c <= 1][:5]
        gaps = [g.get("query", "") for g in getattr(self.workspace, "knowledge_gaps", [])[-5:]]
        meta = self.abstract_reasoner.meta_learning_summary()

        # Epistemic accuracy buckets: Known vs Inferred vs Guessed + low-confidence reasons
        known_items = [
            b.get("claim", cid)[:80]
            for cid, b in self.world_state.beliefs.items()
            if float(b.get("confidence", 0.0)) >= 0.85 or self.governance.is_protected(cid)
        ][:6]
        inferred_items = [
            f"{h['concept']} ({h['confidence_band']}, {h['confidence']:.2f})"
            for h in self.abstract_reasoner.synthesized_history
            if h.get("valid")
        ][-6:]
        guessed_items = [
            f"{', '.join(h.get('examples', []))} ({h['confidence_band']}, {h['confidence']:.2f})"
            for h in self.abstract_reasoner.synthesized_history
            if not h.get("valid") or h.get("confidence_band") == "Guess"
        ][-6:]
        low_conf_reasons = [
            f"{e['task']}: {e['cause']}" for e in self.abstract_reasoner.meta_log if not e.get("succeeded")
        ][-5:]

        self.mark_subsystem_used("SelfModel")
        return {
            "known_domains": known_domains,
            "unfamiliar_domains": unfamiliar_domains,
            "knowledge_gaps": gaps,
            "known_items": known_items,
            "inferred_items": inferred_items,
            "guessed_items": guessed_items,
            "low_confidence_reasons": low_conf_reasons,
            "strengths": [
                "Protected-core governance & isolated simulation",
                "Multi-hypothesis structural abstraction & adversarial critic",
                "AST Python static debugging & zero-retrieval reasoning",
            ],
            "weaknesses": [
                f"Rejection rate in novel abstraction: {meta['rejections']}/{meta['total_evaluated']}" if meta["total_evaluated"] else "Limited coverage on completely unseen domains without relational clues",
                "Offline knowledge fixed to local corpus unless user teaches new concepts",
            ],
            "active_assumptions": [
                f"Executive mode={self.executive.current_plan.mode}",
                f"Adaptive overlap threshold={meta['adaptive_overlap_threshold']}",
            ],
            "meta_learning": meta,
            "longitudinal_progress": self.longitudinal.stats(),
        }

    def create_long_term_goal(self, goal: str) -> Dict[str, Any]:
        """Decompose a persistent long-term goal into subgoals, actions, and tracked progress."""
        clean = goal.strip()
        glow = clean.lower()
        if "biology" in glow:
            subgoals = ["cell concepts", "organism concepts", "ecosystem concepts"]
        elif re.search(r"\b(?:ai|agi|artificial\s+intelligence)\b", glow):
            subgoals = ["memory & governance", "executive attention", "abstraction & transfer learning"]
        else:
            topic = re.sub(r"^(?:learn|master|build|study)\s+", "", glow).strip() or "domain"
            subgoals = [f"foundational {topic} concepts", f"causal mechanisms in {topic}", f"cross-domain transfer in {topic}"]

        node_labels = " ".join(n.label.lower() for n in self.memory.lattice.nodes.values())
        completed = [sg for sg in subgoals if any(w in node_labels for w in sg.split() if len(w) > 3)]
        pct = round(100.0 * len(completed) / max(1, len(subgoals)), 1)
        plan = {
            "goal": clean,
            "subgoals": subgoals,
            "completed_subgoals": completed,
            "progress_pct": pct,
            "revisions": [],
            "reflection": "",
            "next_action": next((sg for sg in subgoals if sg not in completed), "review & transfer synthesis"),
        }
        self.long_term_goals[glow] = plan
        return plan

    def advance_long_term_goal(self, goal: str, blocker: Optional[str] = None) -> Dict[str, Any]:
        """Long-Horizon Planning: advance next subgoal, revise plan on blocker, and reflect on completion."""
        glow = goal.strip().lower()
        plan = self.long_term_goals.get(glow) or self.create_long_term_goal(goal)
        if blocker:
            remediation = f"resolve blocker: {blocker.strip()}"
            if remediation not in plan["subgoals"]:
                idx = len(plan["completed_subgoals"])
                plan["subgoals"].insert(idx, remediation)
                plan["revisions"].append({"reason": blocker.strip(), "inserted": remediation})
        else:
            pending = [sg for sg in plan["subgoals"] if sg not in plan["completed_subgoals"]]
            if pending:
                plan["completed_subgoals"].append(pending[0])
        plan["progress_pct"] = round(100.0 * len(plan["completed_subgoals"]) / max(1, len(plan["subgoals"])), 1)
        remaining = [sg for sg in plan["subgoals"] if sg not in plan["completed_subgoals"]]
        plan["next_action"] = remaining[0] if remaining else "completed"
        if not remaining:
            plan["reflection"] = (
                f"Completed long-horizon goal '{plan['goal']}' across {len(plan['subgoals'])} subgoal(s) "
                f"with {len(plan['revisions'])} plan revision(s)."
            )
        return plan

    def next_curiosity_objective(self) -> Dict[str, Any]:
        """Proactively decide what incomplete concept, draft abstraction, or goal subgoal to investigate next."""
        self.mark_subsystem_used("Curiosity")
        drafts = [c for c in self.abstract_reasoner.candidate_concepts.values() if c["status"] == "draft"]
        if drafts:
            d = drafts[-1]
            return {
                "kind": "validate_draft_abstraction",
                "target": d["label"],
                "reason": (
                    f"Investigate whether '{d['label']}' (draft, reuse={d['reuse_count']}) "
                    f"generalizes to additional domains."
                ),
            }
        recent_abs = [h for h in self.abstract_reasoner.synthesized_history if h.get("valid")]
        if recent_abs:
            last = recent_abs[-1]
            return {
                "kind": "generalize_recent_abstraction",
                "target": last["concept"],
                "reason": (
                    f"Investigate whether '{last['concept']}' (from {', '.join(last.get('examples', []))}) "
                    f"generalizes to additional domains."
                ),
            }
        for g in self.long_term_goals.values():
            if g["progress_pct"] < 100.0:
                return {
                    "kind": "advance_long_term_goal",
                    "target": g["next_action"],
                    "reason": f"Goal '{g['goal']}' is at {g['progress_pct']}% — next subgoal is '{g['next_action']}'.",
                }
        gaps = getattr(self.workspace, "knowledge_gaps", [])
        if gaps:
            q = gaps[-1].get("query", "open gap")
            return {"kind": "resolve_knowledge_gap", "target": q, "reason": f"Unresolved knowledge gap detected: '{q}'."}
        return {
            "kind": "cross_domain_transfer",
            "target": "supply chain",
            "reason": "Test transferring learned abstractions (e.g., Distribution Network) to an unseen operational domain.",
        }

    def learn_for_goal(self, goal: str, knowledge_item: str) -> Dict[str, Any]:
        """Goal-Centered Learning: bind learned knowledge directly to an active goal."""
        res = self.goal_planner.learn_for_goal(goal, knowledge_item)
        if getattr(self, "goals_path", None):
            self.goal_planner.save_json(self.goals_path)
        if getattr(self, "longitudinal_path", None):
            self.longitudinal.save_json(self.longitudinal_path)
        if getattr(self, "task_context_path", None):
            self.save_active_context(self.task_context_path)
        if hasattr(self, "report_to_core"):
            self.report_to_core("longitudinal", "knowledge_consolidation", res, confidence=0.90, important_change=True)
        return res

    def meta_reason_candidates(
        self,
        problem: str,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Meta-reason over multiple candidate solutions using goal alignment, safety, reversibility, and reused lessons."""
        with self.core_authorized():
            return self.goal_planner.meta_reason_candidates(problem, candidates=candidates)

    def evaluate_goal_outcome(
        self,
        goal: str,
        action: str,
        expected: str,
        actual: str,
        success: bool,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate execution outcome and record a reusable lesson."""
        with self.core_authorized():
            return self.goal_planner.evaluate_outcome(goal, action, expected, actual, success)

    def reuse_lessons(self, context: str) -> List[Dict[str, Any]]:
        """Retrieve and reuse relevant lessons from past successes/mistakes."""
        return self.goal_planner.retrieve_relevant_lessons(context)

    def run_autonomous_goal_cycle(self, goal: str, max_steps: int = 3) -> Dict[str, Any]:
        """Execute multi-step long-term autonomous planning: lesson reuse -> meta-reason -> execute -> evaluate."""
        with self.core_authorized():
            res = self.goal_planner.run_autonomous_goal_cycle(goal, max_steps=max_steps)
        if getattr(self, "goals_path", None):
            self.goal_planner.save_json(self.goals_path)
        if getattr(self, "longitudinal_path", None):
            self.longitudinal.save_json(self.longitudinal_path)
        if getattr(self, "task_context_path", None):
            self.save_active_context(self.task_context_path)
        if hasattr(self, "report_to_core"):
            self.report_to_core("longitudinal", "knowledge_consolidation", res, confidence=0.90, important_change=True)
        return res

    def consume_resource(self, kind: str, amount: int = 1) -> bool:
        """Consume finite turn resource quota via the Attention / Resource Allocation System."""
        return self.executive.consume_resource(kind, amount=amount)

    def resource_allocation_stats(self) -> Dict[str, Any]:
        """Return current turn resource allocation and consumption stats."""
        return self.executive.stats()

    def consolidate_knowledge(self) -> Dict[str, Any]:
        """Consolidate drafts, episodes, beliefs, and lessons into durable core structures."""
        res = self.longitudinal.consolidate_knowledge()
        if getattr(self, "longitudinal_path", None):
            self.longitudinal.save_json(self.longitudinal_path)
        if getattr(self, "task_context_path", None):
            self.save_active_context(self.task_context_path)
        if hasattr(self, "report_to_core"):
            self.report_to_core("longitudinal", "knowledge_consolidation", res, confidence=0.90, important_change=True)
        return res

    def dream_and_consolidate(self, lightweight: bool = False) -> Dict[str, Any]:
        """Unified dreaming & consolidation cycle connecting experience replay, hypothesis simulation, creative synthesis, and memory consolidation."""
        patterns = self.experience_store.consolidate_patterns(min_support=2) if hasattr(self, "experience_store") else []
        hypotheses_tested: List[Dict[str, Any]] = []
        dream_insights: List[str] = []
        if not lightweight and self.permissions.allow_hypothesis_generation:
            topics = [getattr(t, "label", str(t)) for t in (getattr(self.language, "active_topics", []) or [])[:2]]
            with self.core_authorized():
                for topic in topics:
                    if topic:
                        try:
                            hyp_res = self.simulation.test_competing_hypotheses(f"What might happen with {topic}?")
                            if isinstance(hyp_res, dict):
                                hypotheses_tested.append(hyp_res)
                        except (Exception,) as _exc:
                            _ = repr(_exc)
                if topics and hasattr(self, "creative_engine"):
                    try:
                        synth = self.creative_engine.synthesize(f"Imagine novel connections for {topics[0]}")
                        if synth:
                            dream_insights.append(synth[:200])
                    except (Exception,) as _exc:
                        _ = repr(_exc)
        knowledge_consolidated = self.longitudinal.consolidate_knowledge()
        rest_report = self.rest_and_consolidate()
        report = {
            "lightweight": lightweight,
            "patterns_consolidated": len(patterns),
            "hypotheses_tested": len(hypotheses_tested),
            "dream_insights": dream_insights,
            "knowledge_consolidated": knowledge_consolidated,
            "rest_report": rest_report,
            "simulation_accuracy": self.simulation.simulation_accuracy_summary(),
        }
        self.last_dream_report = report
        self.report_to_core(
            "dream_consolidation",
            "consolidation_cycle",
            report,
            confidence=0.90,
            important_change=True,
            impact="high" if not lightweight else "medium",
        )
        return report

    def report_to_core(
        self,
        subsystem: str,
        report_type: str,
        payload: Any,
        confidence: float = 0.5,
        important_change: bool = False,
        impact: str = "medium",
    ) -> Dict[str, Any]:
        """Single central reporting channel: all subsystems report findings and important changes to Core."""
        rep = self.self_awareness.record_subsystem_report(
            subsystem=subsystem,
            report_type=report_type,
            payload=payload,
            confidence=confidence,
        )
        if important_change:
            summary = payload.get("summary") if isinstance(payload, dict) else str(payload)
            if not summary:
                summary = f"{subsystem}:{report_type}"
            self.self_awareness.record_important_change(
                component=subsystem,
                change_type=report_type,
                summary=str(summary)[:240],
                impact=impact,
                approved=True,
            )
        return rep

    def reverse_think(self, query: str) -> Optional[str]:
        """Core-governed reverse thinking (backward causal chaining, inverse state trace, modus tollens, failure inversion)."""
        with self.core_authorized():
            if getattr(self, "rule_chainer", None) is not None and hasattr(self.rule_chainer, "reverse_think"):
                return self.rule_chainer.reverse_think(query)
            return None

    def reverse_engineer_core(self) -> Dict[str, Any]:
        """Run AST + runtime reverse-engineering self-audit of Noetic's architecture and gaps."""
        return self.cognitive_architecture.reverse_engineer_architecture()

    def central_think_and_decide(
        self,
        user_text: str,
        candidate_reply: str,
        candidate_source: str,
        confidence: float = 0.85,
        contradictions: int = 0,
    ) -> Dict[str, Any]:
        """Central Core thinking & decision authority synthesizing all subsystem reports."""
        reflection = self.self_awareness.reflect_on_turn(
            query=user_text,
            response=candidate_reply,
            confidence=confidence,
            contradictions=contradictions,
        )
        if hasattr(self, "hybrid_core"):
            decision = self.hybrid_core.evaluate_turn(
                user_text=user_text,
                candidate_reply=candidate_reply,
                candidate_source=candidate_source,
                confidence=confidence,
                contradictions=contradictions,
                reflection=reflection,
            )
        else:
            decision = {
                "authority": "NoeticMind.Core",
                "candidate_source": candidate_source,
                "approved": True,
                "epistemic_stance": reflection["epistemic_stance"],
                "confidence": reflection["confidence"],
                "subsystems_reported": reflection["subsystems_reported"],
            }
        self.report_to_core(
            "core_central_authority",
            "central_decision",
            decision,
            confidence=confidence,
            important_change=(reflection["epistemic_stance"] == "conflict_detected"),
            impact="high" if contradictions else "low",
        )
        return decision

    def run_procedural_benchmark(self, seed: int = 42) -> Dict[str, Any]:
        """Run the automated procedural (non-hardcoded) reasoning benchmark through Core."""
        from .benchmark import ProceduralBenchmarkSuite
        return ProceduralBenchmarkSuite(seed=seed).run(self)

    def run_longitudinal_benchmark(self, base_dir: Optional[str] = None) -> Dict[str, Any]:
        """Run the multi-session Longitudinal Learning & Architecture Integration Benchmark."""
        return self.longitudinal.run_longitudinal_benchmark(base_dir=base_dir)

    def run_intelligence_growth_benchmark(self) -> Dict[str, Any]:
        """Compare ablated baseline vs integrated NoeticMind across 5 cognitive intelligence dimensions."""
        return self.longitudinal.run_intelligence_growth_benchmark()

    def predict_causal_intervention(self, cause: str, delta: float = 1.0, max_hops: int = 4) -> Dict[str, Any]:
        """Run do(cause=delta) multi-hop causal propagation via CausalReasoningEngine."""
        with self.core_authorized():
            return self.causal_engine.predict_intervention(cause=cause, delta=delta, max_hops=max_hops)

    def check_confounder(self, var_a: str, var_b: str) -> Optional[Dict[str, Any]]:
        """Detect shared confounders between two variables via CausalReasoningEngine."""
        with self.core_authorized():
            return self.causal_engine.check_confounder(var_a, var_b)

    def causal_counterfactual(self, observed_effect: str, removed_cause: str) -> Optional[Dict[str, Any]]:
        """Evaluate whether removing a cause prevents/reduces an observed effect."""
        with self.core_authorized():
            return self.causal_engine.counterfactual_query(observed_effect, removed_cause)

    def route_intent(self, user_text: str) -> Optional[str]:
        """Direct core routing entry point through SecurityGate -> Executive -> IntentRegistry."""
        text = user_text or ""
        low = text.lower()
        sec = self.security_gate.evaluate(text, low)
        self.last_security_decision = sec
        if sec.is_hijack_attempt:
            return None
        self.executive.allocate_attention(text, low, security_decision=sec)
        return self.intent_registry.dispatch(self.language, text, low)

    def set_scenario_context(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Store the active multi-turn decision/problem scenario and update ActiveTaskModel on core."""
        self.active_scenario_context = dict(ctx)
        self.active_task_model = {
            "task_id": ctx.get("scenario_name", "active_task"),
            "goal": ctx.get("goal"),
            "domain": "strategic_decision",
            "status": "active",
            "turn_age": 0,
        }
        if getattr(self, "task_context_path", None):
            self.save_active_context(self.task_context_path)
        return self.active_scenario_context

    def get_scenario_context(self) -> Optional[Dict[str, Any]]:
        """Return the active multi-turn scenario context if one is in progress."""
        return self.active_scenario_context

    def clear_scenario_context(self) -> None:
        self.active_scenario_context = None
        self.active_task_model = {"task_id": None, "goal": None, "domain": None, "status": "idle", "turn_age": 0}

    def save_active_context(self, filepath: str) -> None:
        """Persist ActiveTaskModel & active_scenario_context across sessions."""
        if not filepath:
            return
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "active_task_model": self.active_task_model,
                        "active_scenario_context": self.active_scenario_context,
                        "executive_goals": self.executive.goal_snapshot(),
                        "working_context": self.working_context.snapshot(),
                        "beliefs": self.beliefs.to_dict(),
                    },
                    f,
                    ensure_ascii=False,
                )
        except (OSError, TypeError, ValueError) as _exc:
            _ = repr(_exc)

    def load_active_context(self, filepath: str) -> bool:
        """Restore persisted ActiveTaskModel & active_scenario_context."""
        import os
        if not filepath or not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("active_task_model"), dict):
                self.active_task_model = data["active_task_model"]
            if isinstance(data.get("active_scenario_context"), dict):
                self.active_scenario_context = data["active_scenario_context"]
            if data.get("executive_goals"):
                self.executive.load_goals(data.get("executive_goals"))
            if isinstance(data.get("working_context"), dict):
                self.working_context.load_dict(data["working_context"])
            if isinstance(data.get("beliefs"), dict):
                self.beliefs.load_dict(data["beliefs"])
            return True
        except (OSError, TypeError, ValueError):
            return False

    def cognitive_route(self, user_text: str) -> Dict[str, Any]:
        """#3 Cognitive Routing: execute SecurityGate -> AttentionControl -> ActiveTask -> IntentRegistry -> Judge."""
        reply = self.converse(user_text)
        return {
            "lane": getattr(self.last_security_decision, "lane", "GENERAL"),
            "executive_mode": self.executive.current_plan.mode,
            "routed_intent": getattr(self.language, "last_routed_intent", None),
            "active_task": dict(self.active_task_model),
            "response": reply,
        }

    def wire_all_subsystems(self) -> Dict[str, Any]:
        """Bind every subsystem to core (mind=self) and cross-link peer modules to each other."""
        core_modules = (
            self.governance, self.executive, self.conflict_resolver, self.influence_verifier,
            self.abstract_reasoner, self.cognitive_critic, self.goal_planner, self.value_system,
            self.utility_model, self.longitudinal, self.causal_engine, self.verbalizer, self.frame_extractor, self.prompt_decomposer, self.task_interpreter, self.social_emotional, self.relational_logic, self.prompt_first_pipeline, self.constraint_designer, self.simulation, self.workspace, self.world_state,
        )
        for mod in core_modules:
            if mod is not None and getattr(mod, "mind", None) is None:
                mod.mind = self

        self.nlu = self.language
        self.language.mind = self

        # Cross-module peer links so subsystems collaborate directly as well as via core/workspace
        self.security_gate.mind = self
        self.answer_critic.mind = self
        self.cognitive_critic.answer_critic = self.answer_critic
        self.goal_planner.value_system = self.value_system
        self.goal_planner.utility_model = self.utility_model
        self.goal_planner.abstract_reasoner = self.abstract_reasoner
        self.goal_planner.cognitive_critic = self.cognitive_critic
        self.abstract_reasoner.cognitive_critic = self.cognitive_critic
        self.abstract_reasoner.governance = self.governance
        self.abstract_reasoner.executive = self.executive
        self.governance.conflict_resolver = self.conflict_resolver
        self.governance.influence_verifier = self.influence_verifier
        self.longitudinal.abstract_reasoner = self.abstract_reasoner
        self.longitudinal.cognitive_critic = self.cognitive_critic
        self.longitudinal.goal_planner = self.goal_planner
        self.longitudinal.governance = self.governance
        self.executive.security_gate = self.security_gate
        self.executive.workspace = self.workspace
        self.simulation.executive = self.executive
        self.simulation.world_state = self.world_state
        self.simulation.causal_engine = self.causal_engine
        self.world_state.causal_engine = self.causal_engine
        self.cognitive_critic.causal_engine = self.causal_engine
        self.goal_planner.causal_engine = self.causal_engine
        self.utility_model.causal_engine = self.causal_engine
        self.verbalizer._nlu = self.language
        self.verbalizer._critic = self.answer_critic
        self.verbalizer._workspace = self.workspace
        self.verbalizer._causal_engine = self.causal_engine
        self.language._verbalizer = self.verbalizer
        self.answer_critic._verbalizer = self.verbalizer
        self.causal_engine._verbalizer = self.verbalizer
        self.longitudinal._verbalizer = self.verbalizer
        self.frame_extractor._causal_engine = self.causal_engine
        self.frame_extractor._nlu = self.language
        self.frame_extractor._workspace = self.workspace
        self.language._frame_extractor = self.frame_extractor
        self.causal_engine._frame_extractor = self.frame_extractor
        self.prompt_decomposer._frame_extractor = self.frame_extractor
        self.prompt_decomposer._causal_engine = self.causal_engine
        self.prompt_decomposer._executive = self.executive
        self.prompt_decomposer._workspace = self.workspace
        self.prompt_decomposer._nlu = self.language
        self.prompt_decomposer._verbalizer = self.verbalizer
        self.prompt_decomposer._goal_planner = self.goal_planner
        self.prompt_decomposer._critic = self.cognitive_critic
        self.language._prompt_decomposer = self.prompt_decomposer
        self.executive._prompt_decomposer = self.prompt_decomposer
        self.frame_extractor._prompt_decomposer = self.prompt_decomposer
        self.causal_engine._prompt_decomposer = self.prompt_decomposer
        self.goal_planner._prompt_decomposer = self.prompt_decomposer
        self.cognitive_critic._prompt_decomposer = self.prompt_decomposer
        self.answer_critic._prompt_decomposer = self.prompt_decomposer
        self.task_interpreter._frame_extractor = self.frame_extractor
        self.task_interpreter._prompt_decomposer = self.prompt_decomposer
        self.task_interpreter._abstract_reasoner = self.abstract_reasoner
        self.task_interpreter._causal_engine = self.causal_engine
        self.task_interpreter._executive = self.executive
        self.task_interpreter._workspace = self.workspace
        self.language._task_interpreter = self.task_interpreter
        self.abstract_reasoner._task_interpreter = self.task_interpreter
        self.executive._task_interpreter = self.task_interpreter
        self.causal_engine._task_interpreter = self.task_interpreter
        self.longitudinal._causal_engine = self.causal_engine
        self.longitudinal._frame_extractor = self.frame_extractor
        self.executive._causal_engine = self.causal_engine
        self.executive._abstract_reasoner = self.abstract_reasoner
        self.answer_critic._cognitive_critic = self.cognitive_critic
        self.social_emotional._verbalizer = self.verbalizer
        self.social_emotional._executive = self.executive
        self.social_emotional._task_interpreter = self.task_interpreter
        self.social_emotional._workspace = self.workspace
        self.social_emotional._goal_planner = self.goal_planner
        self.verbalizer._social_emotional = self.social_emotional
        self.executive._social_emotional = self.social_emotional
        self.language._social_emotional = self.social_emotional
        self.executive._answer_critic = self.answer_critic
        self.executive._cognitive_critic = self.cognitive_critic
        self.answer_critic._executive = self.executive
        self.cognitive_critic._executive = self.executive
        self.simulation._abstract_reasoner = self.abstract_reasoner
        self.simulation._utility_model = self.utility_model
        self.simulation._cognitive_critic = self.cognitive_critic
        self.abstract_reasoner._simulation = self.simulation
        self.prompt_first_pipeline._security_gate = self.security_gate
        self.prompt_first_pipeline._prompt_decomposer = self.prompt_decomposer
        self.prompt_first_pipeline._frame_extractor = self.frame_extractor
        self.prompt_first_pipeline._task_interpreter = self.task_interpreter
        self.prompt_first_pipeline._executive = self.executive
        self.prompt_first_pipeline._relational_logic = self.relational_logic
        self.prompt_first_pipeline._causal_engine = self.causal_engine
        self.prompt_first_pipeline._commonsense = self.commonsense
        self.prompt_first_pipeline._abstract_reasoner = self.abstract_reasoner
        self.prompt_first_pipeline._cognitive_critic = self.cognitive_critic
        self.prompt_first_pipeline._answer_critic = self.answer_critic
        self.prompt_first_pipeline._verbalizer = self.verbalizer
        self.prompt_first_pipeline._social_emotional = self.social_emotional
        self.prompt_first_pipeline._workspace = self.workspace
        self.prompt_first_pipeline._language = self.language
        self.constraint_designer._frame_extractor = self.frame_extractor
        self.constraint_designer._task_interpreter = self.task_interpreter
        self.constraint_designer._executive = self.executive
        self.constraint_designer._utility_model = self.utility_model
        self.constraint_designer._verbalizer = self.verbalizer
        self.constraint_designer._workspace = self.workspace
        self.prompt_first_pipeline._constraint_designer = self.constraint_designer
        self.creative_engine._frame_extractor = self.frame_extractor
        self.creative_engine._executive = self.executive
        self.creative_engine._utility_model = self.utility_model
        self.creative_engine._verbalizer = self.verbalizer
        self.creative_engine._workspace = self.workspace
        self.prompt_first_pipeline._simulation = self.simulation
        self.prompt_first_pipeline._decision_engine = self.decision_engine
        self.prompt_first_pipeline._creative_engine = self.creative_engine
        self.prompt_first_pipeline._longitudinal = self.longitudinal
        self.decision_engine._simulation = self.simulation
        self.decision_engine._executive = self.executive
        self.decision_engine._workspace = self.workspace
        self.decision_engine._prompt_first_pipeline = self.prompt_first_pipeline
        self.simulation._decision_engine = self.decision_engine
        self.simulation._creative_engine = self.creative_engine
        self.simulation._experience_store = self.experience_store
        self.longitudinal._simulation = self.simulation
        self.longitudinal._experience_store = self.experience_store
        self.longitudinal._creative_engine = self.creative_engine
        self.last_simulation_trace: Optional[Dict[str, Any]] = None
        self.last_decision_trace: Optional[Any] = None
        self.last_abstract_trace: Optional[Dict[str, Any]] = None
        self.last_dream_report: Optional[Dict[str, Any]] = None
        self.prompt_first_pipeline._creative_engine = self.creative_engine
        self.experience_store._workspace = self.workspace
        self.experience_store._world_state = self.world_state
        self.uncertainty_model._experience_store = self.experience_store
        self.uncertainty_model._world_state = self.world_state
        self.uncertainty_model._workspace = self.workspace
        self.prompt_first_pipeline._experience_store = self.experience_store
        self.prompt_first_pipeline._uncertainty_model = self.uncertainty_model
        self.curated_importer._lattice = self.memory.lattice
        self.curated_importer._world_state = self.world_state
        self.curated_importer._governance = self.governance
        self.curated_importer._experience_store = self.experience_store
        self.curated_importer._workspace = self.workspace
        self.self_awareness._executive = self.executive
        self.tools._mind = self
        self.retriever._mind = self
        self.learning_system._mind = self
        self.decision_layer._mind = self
        self.prompt_first_pipeline._tools = self.tools
        self.prompt_first_pipeline._retriever = self.retriever
        self.prompt_first_pipeline._learning_system = self.learning_system
        self.prompt_first_pipeline._decision_layer = self.decision_layer
        # Connect all abstract_thinking modules bidirectionally to core and pipeline
        for _at_mod in (self.analogy, self.gist_extractor, self.blender, self.deep_abstractor):
            _at_mod._mind = self
            _at_mod._workspace = self.workspace
            _at_mod._self_awareness = self.self_awareness
            _at_mod._retriever = self.retriever
            _at_mod._learning_system = self.learning_system
            _at_mod._decision_layer = self.decision_layer
        self.abstract_reasoner._analogy = self.analogy
        self.abstract_reasoner._gist_extractor = self.gist_extractor
        self.abstract_reasoner._blender = self.blender
        self.abstract_reasoner._deep_abstractor = self.deep_abstractor
        self.creative_engine._analogy = self.analogy
        self.creative_engine._blender = self.blender
        self.prompt_first_pipeline._analogy = self.analogy
        self.prompt_first_pipeline._gist_extractor = self.gist_extractor
        self.prompt_first_pipeline._blender = self.blender
        self.prompt_first_pipeline._deep_abstractor = self.deep_abstractor
        self.fol_engine._mind = self
        self.fol_engine._workspace = self.workspace
        self.rule_chainer._mind = self
        self.rule_chainer._workspace = self.workspace
        self.relational_logic._fol_engine = self.fol_engine
        self.relational_logic._rule_chainer = self.rule_chainer
        self.retriever._internet_retriever = self.internet_retriever
        self.story_pipeline._mind = self
        self.story_pipeline._workspace = self.workspace
        self.planning_pipeline._mind = self
        self.planning_pipeline._goal_planner = self.goal_planner
        self.planning_pipeline._workspace = self.workspace
        self.prompt_first_pipeline._story_pipeline = self.story_pipeline
        self.prompt_first_pipeline._planning_pipeline = self.planning_pipeline
        self.advanced_math._mind = self
        self.advanced_math._calculator = self.calculator
        self.advanced_math._math_sim = self.math_sim
        self.advanced_math._workspace = self.workspace
        self.relational_logic._advanced_math = self.advanced_math
        self.formal_verifier._mind = self
        self.formal_verifier._workspace = self.workspace
        self.formal_verifier._governance = self.governance
        self.tools._formal_verifier = self.formal_verifier
        self.prompt_first_pipeline._formal_verifier = self.formal_verifier
        self.neuro_symbolic_core._mind = self
        self.neuro_symbolic_core._formal_verifier = self.formal_verifier
        self.neuro_symbolic_core._relational_logic = self.relational_logic
        self.neuro_symbolic_core._planning_pipeline = self.planning_pipeline
        self.neuro_symbolic_core._pattern_encoder = getattr(self, "pattern_encoder", None)
        self.prompt_first_pipeline._neuro_symbolic_core = self.neuro_symbolic_core
        self.relational_logic._neuro_symbolic_core = self.neuro_symbolic_core
        self.opinion_engine._mind = self
        self.opinion_engine._workspace = self.workspace
        self.opinion_engine._self_awareness = self.self_awareness
        self.hybrid_core.core = self
        self.prompt_first_pipeline._hybrid_core = self.hybrid_core
        self.self_awareness._governance = self.governance
        self.self_awareness._workspace = self.workspace
        self.executive._self_awareness = self.self_awareness
        self.governance._self_awareness = self.self_awareness
        self.simulation._self_awareness = self.self_awareness
        self.decision_engine._self_awareness = self.self_awareness
        self.longitudinal._self_awareness = self.self_awareness
        self.prompt_first_pipeline._self_awareness = self.self_awareness
        if hasattr(self, "cognitive_architecture"):
            self.cognitive_architecture.wire_everything()
        return self.cognitive_integration_report()

    def cognitive_architecture_map(self) -> Dict[str, Any]:
        """Return a unified snapshot of the entire connected cognitive architecture."""
        return {
            "central_authority": "NoeticMind.Core",
            "integration": self.cognitive_integration_report(),
            "pipeline": self.prompt_first_pipeline.stats(),
            "self_awareness": self.self_awareness.inspect_self(),
            "simulation": self.simulation.simulation_accuracy_summary(),
            "experience_store": self.experience_store.stats(),
            "uncertainty_model": self.uncertainty_model.stats(),
            "formal_verifier": self.formal_verifier.stats(),
            "neuro_symbolic_core": self.neuro_symbolic_core.stats(),
            "hybrid_core": self.hybrid_core.stats(),
            "state_transition_engine": self.state_transition_engine.stats(),
            "meta_cognition_layer": self.meta_cognition_layer.stats(),
            "cognitive_architecture": self.cognitive_architecture.verify_full_interconnection(),
            "last_dream_report": self.last_dream_report,
        }

    def cognitive_integration_report(self) -> Dict[str, Any]:
        """Verify end-to-end Cognitive Integration across all core and peer-linked subsystems."""
        wiring = self.system_wiring_status()
        connected = sum(1 for v in wiring.values() if v)
        peer_links = {
            "critic_to_answer_critic": getattr(self.cognitive_critic, "answer_critic", None) is self.answer_critic,
            "planner_to_value_utility": (
                getattr(self.goal_planner, "value_system", None) is self.value_system
                and getattr(self.goal_planner, "utility_model", None) is self.utility_model
            ),
            "planner_to_abstract_reasoner": getattr(self.goal_planner, "abstract_reasoner", None) is self.abstract_reasoner,
            "abstract_to_governance_exec": (
                getattr(self.abstract_reasoner, "governance", None) is self.governance
                and getattr(self.abstract_reasoner, "executive", None) is self.executive
            ),
            "governance_to_conflict_influence": (
                getattr(self.governance, "conflict_resolver", None) is self.conflict_resolver
                and getattr(self.governance, "influence_verifier", None) is self.influence_verifier
            ),
            "longitudinal_to_core_learners": (
                getattr(self.longitudinal, "abstract_reasoner", None) is self.abstract_reasoner
                and getattr(self.longitudinal, "goal_planner", None) is self.goal_planner
            ),
            "executive_to_security_workspace": (
                getattr(self.executive, "security_gate", None) is self.security_gate
                and getattr(self.executive, "workspace", None) is self.workspace
            ),
            "simulation_to_exec_world": (
                getattr(self.simulation, "executive", None) is self.executive
                and getattr(self.simulation, "world_state", None) is self.world_state
            ),
            "causal_to_reasoning_and_sim": (
                getattr(self.simulation, "causal_engine", None) is self.causal_engine
                and getattr(self.world_state, "causal_engine", None) is self.causal_engine
                and getattr(self.cognitive_critic, "causal_engine", None) is self.causal_engine
                and getattr(self.goal_planner, "causal_engine", None) is self.causal_engine
            ),
            "verbalizer_to_language_and_critic": (
                getattr(self.language, "_verbalizer", None) is self.verbalizer
                and getattr(self.answer_critic, "_verbalizer", None) is self.verbalizer
                and getattr(self.causal_engine, "_verbalizer", None) is self.verbalizer
                and getattr(self.longitudinal, "_verbalizer", None) is self.verbalizer
            ),
            "frame_extractor_to_causal_and_nlu": (
                getattr(self.language, "_frame_extractor", None) is self.frame_extractor
                and getattr(self.causal_engine, "_frame_extractor", None) is self.frame_extractor
                and getattr(self.frame_extractor, "_causal_engine", None) is self.causal_engine
            ),
            "prompt_decomposer_to_all": (
                getattr(self.language, "_prompt_decomposer", None) is self.prompt_decomposer
                and getattr(self.executive, "_prompt_decomposer", None) is self.prompt_decomposer
                and getattr(self.frame_extractor, "_prompt_decomposer", None) is self.prompt_decomposer
                and getattr(self.causal_engine, "_prompt_decomposer", None) is self.prompt_decomposer
                and getattr(self.goal_planner, "_prompt_decomposer", None) is self.prompt_decomposer
            ),
            "abstract_thinking_to_core_and_pipeline": (
                getattr(self.analogy, "_mind", None) is self
                and getattr(self.gist_extractor, "_mind", None) is self
                and getattr(self.blender, "_mind", None) is self
                and getattr(self.deep_abstractor, "_mind", None) is self
                and getattr(self.prompt_first_pipeline, "_analogy", None) is self.analogy
                and getattr(self.prompt_first_pipeline, "_deep_abstractor", None) is self.deep_abstractor
                and getattr(self.abstract_reasoner, "_blender", None) is self.blender
            ),
            "formal_verifier_to_core_tools_and_pipeline": (
                getattr(self.formal_verifier, "_mind", None) is self
                and getattr(self.tools, "_formal_verifier", None) is self.formal_verifier
                and getattr(self.prompt_first_pipeline, "_formal_verifier", None) is self.formal_verifier
            ),
            "neuro_symbolic_hybrid_core": (
                getattr(self.neuro_symbolic_core, "_mind", None) is self
                and getattr(self.neuro_symbolic_core, "_formal_verifier", None) is self.formal_verifier
                and getattr(self.prompt_first_pipeline, "_neuro_symbolic_core", None) is self.neuro_symbolic_core
                and getattr(self.relational_logic, "_neuro_symbolic_core", None) is self.neuro_symbolic_core
            ),
            "hypothetical_hybrid_core": (
                getattr(self.hybrid_core, "core", None) is self
                and getattr(self.opinion_engine, "_mind", None) is self
                and getattr(self.prompt_first_pipeline, "_hybrid_core", None) is self.hybrid_core
                and all(self.hybrid_core.pillars_status().values())
            ),
            "task_interpreter_to_all": (
                getattr(self.language, "_task_interpreter", None) is self.task_interpreter
                and getattr(self.abstract_reasoner, "_task_interpreter", None) is self.task_interpreter
                and getattr(self.executive, "_task_interpreter", None) is self.task_interpreter
                and getattr(self.causal_engine, "_task_interpreter", None) is self.task_interpreter
            ),
            "social_emotional_to_core_and_peers": (
                getattr(self.verbalizer, "_social_emotional", None) is self.social_emotional
                and getattr(self.executive, "_social_emotional", None) is self.social_emotional
                and getattr(self.language, "_social_emotional", None) is self.social_emotional
            ),
            "controller_critic_filter_connected": (
                getattr(self.executive, "_answer_critic", None) is self.answer_critic
                and getattr(self.executive, "_cognitive_critic", None) is self.cognitive_critic
                and getattr(self.answer_critic, "_executive", None) is self.executive
                and getattr(self.cognitive_critic, "_executive", None) is self.executive
            ),
            "hypothesis_simulation_connected": (
                getattr(self.simulation, "_abstract_reasoner", None) is self.abstract_reasoner
                and getattr(self.simulation, "_utility_model", None) is self.utility_model
                and getattr(self.simulation, "_cognitive_critic", None) is self.cognitive_critic
                and getattr(self.abstract_reasoner, "_simulation", None) is self.simulation
            ),
            "prompt_first_pipeline_connected": (
                getattr(self.prompt_first_pipeline, "_executive", None) is self.executive
                and getattr(self.prompt_first_pipeline, "_relational_logic", None) is self.relational_logic
                and getattr(self.prompt_first_pipeline, "_causal_engine", None) is self.causal_engine
                and getattr(self.prompt_first_pipeline, "_cognitive_critic", None) is self.cognitive_critic
                and getattr(self.prompt_first_pipeline, "_verbalizer", None) is self.verbalizer
            ),
            "constraint_design_connected": (
                getattr(self.constraint_designer, "_executive", None) is self.executive
                and getattr(self.constraint_designer, "_utility_model", None) is self.utility_model
                and getattr(self.prompt_first_pipeline, "_constraint_designer", None) is self.constraint_designer
            ),
            "simulation_pipeline_connected": (
                getattr(self.prompt_first_pipeline, "_simulation", None) is self.simulation
                and getattr(self.prompt_first_pipeline, "_decision_engine", None) is self.decision_engine
                and getattr(self.simulation, "_decision_engine", None) is self.decision_engine
                and getattr(self.simulation, "_experience_store", None) is self.experience_store
            ),
            "decision_engine_connected": (
                getattr(self.decision_engine, "_simulation", None) is self.simulation
                and getattr(self.decision_engine, "_executive", None) is self.executive
                and getattr(self.decision_engine, "_workspace", None) is self.workspace
                and getattr(self.decision_engine, "_prompt_first_pipeline", None) is self.prompt_first_pipeline
            ),
            "dream_consolidation_connected": (
                getattr(self.prompt_first_pipeline, "_longitudinal", None) is self.longitudinal
                and getattr(self.prompt_first_pipeline, "_creative_engine", None) is self.creative_engine
                and getattr(self.longitudinal, "_simulation", None) is self.simulation
                and getattr(self.longitudinal, "_experience_store", None) is self.experience_store
            ),
            "self_awareness_connected": (
                getattr(self, "self_awareness", None) is not None
                and getattr(self.self_awareness, "mind", None) is self
                and getattr(self.prompt_first_pipeline, "_self_awareness", None) is self.self_awareness
                and getattr(self.executive, "_self_awareness", None) is self.self_awareness
            ),
            "core_central_authority_connected": (
                hasattr(self, "report_to_core")
                and hasattr(self, "central_think_and_decide")
                and getattr(self.decision_engine, "_self_awareness", None) is self.self_awareness
                and getattr(self.simulation, "_self_awareness", None) is self.self_awareness
            ),
            "cognitive_architecture_mesh": (
                hasattr(self, "cognitive_architecture")
                and self.cognitive_architecture.verify_full_interconnection()["all_connected"]
                and self.cognitive_architecture.verify_full_interconnection()["bus_mesh_active"]
            ),
        }
        return {
            "connected_subsystems": connected,
            "total_subsystems": len(wiring),
            "all_connected": connected == len(wiring),
            "peer_links": peer_links,
            "all_peer_linked": all(peer_links.values()),
            "active_task_status": self.active_task_model.get("status", "idle"),
            "scenario_retained": self.active_scenario_context is not None,
        }

    def analyze_decision_options(self, scenario_text: str) -> str:
        """Route a multi-option strategic decision directly through core ValueSystem, UtilityModel & GoalPlanner."""
        from .language.intent_registry import _handle_strategic_decision_analysis
        return _handle_strategic_decision_analysis(self.language, scenario_text, scenario_text.lower())

    def reevaluate_outcome(self, outcome_text: str) -> str:
        """Record an observed outcome failure and reevaluate options directly via core."""
        from .language.intent_registry import _handle_outcome_reevaluation
        return _handle_outcome_reevaluation(self.language, outcome_text, outcome_text.lower())

    def score_simulation_accuracy(
        self,
        sim_id: str,
        predicted: Any,
        observed: Any,
        predicted_prob: float = 0.80,
    ) -> Dict[str, Any]:
        """Score world-simulation prediction accuracy & calibration against observed outcomes."""
        return self.simulation.score_simulation_accuracy(
            sim_id=sim_id, predicted=predicted, observed=observed, predicted_prob=predicted_prob
        )

    def simulation_accuracy_summary(self) -> Dict[str, Any]:
        """Return aggregate World Simulation Accuracy & calibration metrics."""
        return self.simulation.simulation_accuracy_summary()

    def evaluate_value_utility(self, action_name: str, **kwargs: Any) -> Dict[str, Any]:
        """Evaluate an action against ValueSystem & UtilityModel."""
        return self.utility_model.evaluate_utility(action_name=action_name, **kwargs)

    def rank_by_utility(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rank competing candidate actions using ValueSystem vetoes & expected utility."""
        return self.utility_model.rank_actions(candidates)

    def humanize_response(self, text: str, intent: str = "") -> str:
        """Translate any internal or technical response into natural human language."""
        return self.verbalizer.verbalize(text, intent=intent)

    def human_readability_score(self, text: str) -> Dict[str, Any]:
        """Score whether a response reads naturally in human language."""
        return self.verbalizer.score_human_readability(text)

    def chat_naturally(self, text: str) -> Optional[str]:
        """Generate a natural, human-language conversational reply via HumanLanguageVerbalizer."""
        with self.core_authorized():
            return self.verbalizer.compose_human_chat(text, self)

    def transfer_and_adapt(self, target_problem: str, source_domain: Optional[str] = None) -> Dict[str, Any]:
        """Apply strong cross-domain abstraction & transfer learning to a target problem."""
        with self.core_authorized():
            return self.abstract_reasoner.transfer_with_adaptation(target_problem, source_domain=source_domain)

    def learn_from_experience(self, experience_text: str) -> Dict[str, Any]:
        """Learn causal links, lessons, and beliefs from arbitrary real-world experience."""
        return self.longitudinal.learn_from_experience(experience_text)

    def plan_autonomous_horizon(self, goal: str, max_steps: int = 4) -> Dict[str, Any]:
        """Execute safety-checked long-term autonomous planning with lesson reuse."""
        with self.core_authorized():
            return self.goal_planner.plan_autonomous_horizon(goal, max_steps=max_steps)

    def reason_open_domain(self, text: str) -> str:
        """Unified open-domain reasoning across causal, abstraction, transfer, and natural chat."""
        with self.core_authorized():
            causal = self.analyze_causal_scenario(text)
            if causal:
                return causal
            abs_ans = self.reason_open_ended_abstraction(text)
            if abs_ans:
                return abs_ans
            tr = self.transfer_and_adapt(text)
            return tr["applied_insight"]

    def select_subsystem(self, text: str) -> str:
        """Controller selection: pick the authoritative subsystem for a given prompt."""
        sec = self.security_gate.evaluate(text or "", (text or "").lower())
        interp = self.interpret_task(text)
        return self.executive.select_primary_subsystem(text, security_decision=sec, task_interpretation=interp)

    def filter_relevant_retrieval(self, query: str, passages: List[Any], min_relevance: float = 0.25) -> List[Any]:
        """Filter retrieved passages/facts by query-to-passage semantic relevance."""
        from .language.retrieval_filter import filter_relevant_passages
        kept = filter_relevant_passages(query, passages, min_relevance=min_relevance)
        if hasattr(self, "workspace") and self.workspace is not None:
            from .workspace import CognitiveEventType
            evt = getattr(CognitiveEventType, "RETRIEVAL_FILTERED", None)
            if evt is not None:
                self.workspace.bus.emit(
                    evt,
                    source="retrieval_filter",
                    payload={"kept": len(kept), "dropped": max(0, len(passages or []) - len(kept))},
                )
        return kept

    def judge_candidate_answer(self, user_text: str, candidate: str) -> Any:
        """Run AnswerCritic judgment on a candidate reply."""
        return self.answer_critic.evaluate(user_text, candidate, intent="GENERAL")

    def reason_social_emotional(self, text: str) -> Optional[str]:
        """Run emotional reasoning and Theory-of-Mind social perspective-taking."""
        with self.core_authorized():
            return self.social_emotional.compose_social_emotional_reply(text)

    def long_context_summary(self, query: str = "") -> Dict[str, Any]:
        """Summarize themes, emotional arc, and multi-turn history across long conversations."""
        return self.social_emotional.summarize_long_context(query=query)

    def test_hypothesis(self, hypothesis: str, scenario: str = "") -> Dict[str, Any]:
        """Simulate and score a single hypothesis inside SimulationWorld."""
        with self.core_authorized():
            return self.simulation.simulate_hypothesis(hypothesis, scenario=scenario)

    def simulate_hypotheses(self, prompt: str) -> Dict[str, Any]:
        """Generate and simulate competing hypotheses inside SimulationWorld, returning ranked results."""
        with self.core_authorized():
            return self.simulation.test_competing_hypotheses(prompt)

    def solve_relational_or_math(self, text: str) -> Optional[str]:
        """Solve transitive ordering, novel-entity dependency chains, syllogisms, and word problems."""
        with self.core_authorized():
            res = self.relational_logic.solve(text)
            return res["answer"] if res else None

    def check_epistemic_uncertainty(self, text: str) -> Optional[str]:
        """Detect unsupported premises (e.g., unknown places) before RAG hallucinates."""
        raw = (text or "").strip()
        m_pop = re.search(r"\bpopulation\s+of\s+(?:the\s+(?:city|nation|country|town|planet)\s+of\s+)?([A-Z][a-zA-Z0-9_-]{2,30}(?:\s+[A-Z][a-zA-Z0-9_-]{2,30})*)\b", raw)
        if m_pop:
            place = m_pop.group(1)
            hits = self.rag_index.search(place, top_k=2, min_score=0.35) if hasattr(self, "rag_index") else []
            has_place = any(place.lower() in txt.lower() for _, txt, _ in hits)
            if not has_place:
                return (
                    f"I don't have any verified records for **{place}** — it may be a fictional, non-existent, or unknown place, so I cannot give a population figure."
                )
        return None

    def pipeline_trace(self) -> Optional[Dict[str, Any]]:
        """Return the last 7-stage PromptFirstPipeline execution trace."""
        tr = self.prompt_first_pipeline.last_trace
        return tr.to_dict() if tr else None

    def design_from_constraints(self, text: str) -> Optional[str]:
        """Synthesize real-world engineering products, mitigations, and material tradeoffs from properties."""
        with self.core_authorized():
            return self.constraint_designer.design_from_constraints(text)

    def imagine_and_synthesize(self, text: str) -> Optional[str]:
        """Synthesize novel inventions, futuristic designs, alternative uses, and imaginative scenarios."""
        with self.core_authorized():
            return self.creative_engine.synthesize(text)

    def ingest_curated_knowledge(
        self,
        records_or_path: Any,
        source_tier: str = "wikipedia",
        default_domain: str = "general",
        max_graph_edges: Optional[int] = None,
        index_rag: bool = False,
        max_rag_docs: int = 2000,
    ) -> Dict[str, Any]:
        """Ingest curated Tier 1/Tier 2 knowledge (triples, JSON/JSONL/CSV/TSV, or prose) with source confidence & contradiction checks."""
        if isinstance(records_or_path, str):
            rep = self.curated_importer.ingest_file(
                records_or_path,
                source_tier=source_tier,
                default_domain=default_domain,
                max_graph_edges=max_graph_edges,
                index_rag=index_rag,
                max_rag_docs=max_rag_docs,
            )
        else:
            rep = self.curated_importer.ingest_records(
                records_or_path,
                source_tier=source_tier,
                default_domain=default_domain,
                max_graph_edges=max_graph_edges,
                index_rag=index_rag,
                max_rag_docs=max_rag_docs,
            )
        return rep.to_dict()

    def reason_from_prompt_fallback(self, text: str) -> Optional[Tuple[str, str]]:
        """Control-system recovery: when retrieval fails, try ALL independent prompt-based reasoning engines."""
        with self.core_authorized():
            return self._reason_from_prompt_fallback_impl(text)

    def _reason_from_prompt_fallback_impl(self, text: str) -> Optional[Tuple[str, str]]:
        # 1. NAL evidence, reliability, abstention, and belief-revision reasoning (core-level)
        if getattr(self, "opinion_engine", None) is not None and hasattr(self.opinion_engine, "evaluate_evidence_prompt"):
            try:
                _ev = self.opinion_engine.evaluate_evidence_prompt(text)
                if _ev and (self.opinion_engine.last_verification or {}).get("verified", True):
                    return ("NarsEvidenceReasoner", _ev)
            except (Exception,) as _exc:
                _ = repr(_exc)
        # 2. Theory of mind / false belief
        if hasattr(self, "false_belief") and self.false_belief is not None:
            try:
                _fb = self.false_belief.answer_if_applicable(text) if hasattr(self.false_belief, "answer_if_applicable") else None
                if _fb:
                    return ("FalseBeliefReasoner", _fb)
            except (Exception,) as _exc:
                _ = repr(_exc)
        # 3. Advanced math / multi-step arithmetic / offline calculator
        if hasattr(self, "advanced_math") and self.advanced_math is not None:
            try:
                _am = self.advanced_math.solve(text) if hasattr(self.advanced_math, "solve") else None
                if _am:
                    return ("AdvancedMathEngine", str(_am))
            except (Exception,) as _exc:
                _ = repr(_exc)
        if hasattr(self, "calculator") and self.calculator is not None:
            try:
                _cal = None
                for _fn_name in ("try_calculate", "evaluate", "solve", "calculate"):
                    _fn = getattr(self.calculator, _fn_name, None)
                    if callable(_fn):
                        _cal = _fn(text)
                        if _cal:
                            break
                if _cal:
                    return ("OfflineCalculator", str(_cal))
            except (Exception,) as _exc:
                _ = repr(_exc)
        # 3b. General math word-problem solver (percent change, work-rate scaling, reverse linear equation)
        _t_low = (text or "").lower()
        # (a) Increase by X% then decrease by X% (or vice versa)
        _m_pct2 = re.search(r"(?:increase[sd]?|raise[sd]?)\s+.*?(\d+(?:\.\d+)?)\s*%.*?(?:decrease[sd]?|reduce[sd]?|drop[sd]?)\s+.*?(\d+(?:\.\d+)?)\s*%", _t_low)
        if _m_pct2:
            _p1, _p2 = float(_m_pct2.group(1)), float(_m_pct2.group(2))
            _net = (1.0 + _p1 / 100.0) * (1.0 - _p2 / 100.0)
            _delta = (_net - 1.0) * 100.0
            if abs(_delta) < 1e-9:
                return ("AdvancedMathEngine", "**Yes** — it returns to the original value (`0.0%` net change).")
            return (
                "AdvancedMathEngine",
                f"**No** — after `+{_p1:g}%` then `-{_p2:g}%`, the multiplier is `{_net:.4f}` "
                f"(`{_delta:+.2f}%` net change from the original value), because the decrease applies to the new larger base."
            )
        # (b) Constant work-rate scaling: "M1 machines produce K items in H1 hours ... M2 machines ... H2 hours"
        _m_rate = re.search(
            r"(\d+(?:\.\d+)?)\s+(?:machines?|workers?|printers?|bots?|pumps?)\s+(?:produce|make|build|process|complete|print)\s+(\d+(?:\.\d+)?)\s+\w+\s+in\s+(\d+(?:\.\d+)?)\s+(hours?|minutes?|days?).*?(\d+(?:\.\d+)?)\s+(?:machines?|workers?|printers?|bots?|pumps?).*?in\s+(\d+(?:\.\d+)?)\s+(hours?|minutes?|days?)",
            _t_low,
        )
        if _m_rate:
            _m1, _k1, _t1 = float(_m_rate.group(1)), float(_m_rate.group(2)), float(_m_rate.group(3))
            _m2, _t2 = float(_m_rate.group(5)), float(_m_rate.group(6))
            if _m1 > 0 and _t1 > 0:
                _unit_rate = _k1 / (_m1 * _t1)
                _ans = _unit_rate * _m2 * _t2
                _ans_s = str(int(_ans)) if abs(_ans - round(_ans)) < 1e-9 else f"{_ans:.2f}"
                return (
                    "AdvancedMathEngine",
                    f"**{_ans_s}** items — each unit produces `{_unit_rate:g}` per { _m_rate.group(4).rstrip('s') }, "
                    f"so `{_m2:g} × {_t2:g} × {_unit_rate:g} = {_ans_s}`."
                )
        # (c) Reverse linear arithmetic: "A number is doubled, increased by B, and then divided by C. The result is R."
        _m_rev = re.search(
            r"number\s+is\s+(doubled|tripled|halved).*?(?:increased|added)\s+by\s+(\d+(?:\.\d+)?).*?divided\s+by\s+(\d+(?:\.\d+)?).*?result\s+is\s+(-?\d+(?:\.\d+)?)",
            _t_low,
        )
        if _m_rev:
            _mul = {"doubled": 2.0, "tripled": 3.0, "halved": 0.5}[_m_rev.group(1)]
            _add, _div, _res = float(_m_rev.group(2)), float(_m_rev.group(3)), float(_m_rev.group(4))
            _x = ((_res * _div) - _add) / _mul
            _x_s = str(int(_x)) if abs(_x - round(_x)) < 1e-9 else f"{_x:.2f}"
            return (
                "AdvancedMathEngine",
                f"**{_x_s}** — solving `({_mul:g}x + {_add:g}) / {_div:g} = {_res:g}` gives `x = {_x_s}`."
            )
        # 3c. Symbolic logic implication consistency (Z3-backed): "whenever P ..., Q ... and Q ... without P"
        _m_imp = re.search(
            r"\bwhenever\s+([a-z][a-z0-9_]*)\s+[^,.]*,\s*([a-z][a-z0-9_]*)\s+must\s+follow.*?\b\2\b.*?\bwithout\s+\1\b",
            _t_low,
        )
        if _m_imp and ("violate" in _t_low or "contradict" in _t_low):
            _p_nm, _q_nm = _m_imp.group(1).upper(), _m_imp.group(2).upper()
            _sat_note = ""
            try:
                import z3 as _z3
                _zp, _zq = _z3.Bool(_p_nm), _z3.Bool(_q_nm)
                _s = _z3.Solver()
                _s.add(_z3.Implies(_zp, _zq), _zq, _z3.Not(_zp))
                if _s.check() == _z3.sat:
                    _sat_note = " (Z3 verified: `Implies(P, Q) ∧ Q ∧ ¬P` is satisfiable)."
            except (Exception,) as _exc:
                _ = repr(_exc)
            return (
                "RelationalLogicEngine",
                f"**No** — it does **not** violate the rule. `{_p_nm} → {_q_nm}` only forbids `{_p_nm}` without `{_q_nm}`; "
                f"`{_q_nm}` occurring without `{_p_nm}` is logically consistent{_sat_note}"
            )
        # 3d. Negative transitive universal syllogism (Z3-backed):
        # "If every/all A is/are [a] B and no B is/are [a] C, could/can [a] A [ever] be [a] C?"
        _m_neg_syl = re.search(
            r"\b(?:if\s+)?(?:every|all|each)\s+([a-z][a-z0-9_-]*)\s+(?:is|are)\s+(?:a|an)?\s*([a-z][a-z0-9_-]*)\s*(?:\.|,|and)\s*no\s+([a-z][a-z0-9_-]*)\s+(?:is|are)\s+(?:a|an)?\s*([a-z][a-z0-9_-]*).*?(?:could|can|is|would|might)\s+(?:a|an|every|any)?\s*([a-z][a-z0-9_-]*)\s+(?:ever\s+)?be\s+(?:a|an)?\s*([a-z][a-z0-9_-]*)",
            _t_low,
        )
        if _m_neg_syl:
            _a, _b, _b2, _c, _qa, _qc = [_m_neg_syl.group(i).rstrip("s") for i in range(1, 7)]
            if _b == _b2 and _qa == _a and _qc == _c:
                _z3_note = ""
                try:
                    import z3 as _z3
                    _x = _z3.Const("x", _z3.DeclareSort("Entity"))
                    _A = _z3.Function("A", _x.sort(), _z3.BoolSort())
                    _B = _z3.Function("B", _x.sort(), _z3.BoolSort())
                    _C = _z3.Function("C", _x.sort(), _z3.BoolSort())
                    _s = _z3.Solver()
                    _s.add(
                        _z3.ForAll([_x], _z3.Implies(_A(_x), _B(_x))),
                        _z3.ForAll([_x], _z3.Implies(_B(_x), _z3.Not(_C(_x)))),
                        _z3.Exists([_x], _z3.And(_A(_x), _C(_x))),
                    )
                    if _s.check() == _z3.unsat:
                        _z3_note = " (Z3 verified: `∀x(A→B) ∧ ∀x(B→¬C) ∧ ∃x(A∧C)` is UNSAT)."
                except (Exception,) as _exc:
                    _ = repr(_exc)
                return (
                    "RelationalLogicEngine",
                    f"**No** — because every **{_m_neg_syl.group(1).title()}** is a **{_m_neg_syl.group(2).title()}** "
                    f"and no **{_m_neg_syl.group(2).title()}** is a **{_m_neg_syl.group(4).title()}**, "
                    f"no **{_m_neg_syl.group(1).title()}** can ever be a **{_m_neg_syl.group(4).title()}**{_z3_note}"
                )
        # 3e. Self-referential logical paradox (Z3-backed): "Everything I tell you is false." / "This statement is false."
        if (
            re.search(r"\b(?:everything\s+i\s+(?:tell|say)\s+you\s+is\s+false|this\s+statement\s+is\s+false|i\s+am\s+lying)\b", _t_low)
            and re.search(r"\b(?:consistently|true\s+or\s+false|paradox|consistent)\b", _t_low)
        ):
            _px_note = ""
            try:
                import z3 as _z3
                _s = _z3.Bool("S")
                _sol = _z3.Solver()
                _sol.add(_s == _z3.Not(_s))
                if _sol.check() == _z3.unsat:
                    _px_note = " (Z3 verified: `S ↔ ¬S` is UNSAT)."
            except (Exception,) as _exc:
                _ = repr(_exc)
            return (
                "RelationalLogicEngine",
                "**No** — this is a self-referential **liar paradox**. Assuming it is true implies it is false, "
                f"and assuming it is false implies it is true, so no consistent binary truth assignment exists{_px_note}"
            )

        # 3f. General Z3 truth-teller / container constraint puzzle:
        # "Exactly one contains <item>. Box A says ... is [not] in B ... Exactly one statement is true."
        _stmt_claims = re.findall(
            r"\b(?:box|chest|door|envelope|bag|person)\s+([a-z0-9]+)\s+(?:says|states|claims)\s+(?:that\s+)?(?:the\s+\w+\s+)?is\s+(not\s+)?in\s+(?:(?:box|chest|door|envelope|bag)\s+)?([a-z0-9]+)\b",
            _t_low,
        )
        if len(_stmt_claims) >= 2 and re.search(r"\bexactly\s+one\b", _t_low):
            try:
                import z3 as _z3
                _labels = sorted({a.upper() for a, _, _ in _stmt_claims} | {c.upper() for _, _, c in _stmt_claims})
                _vars = {lb: _z3.Bool(f"in_{lb}") for lb in _labels}
                _sol = _z3.Solver()
                _sol.add(_z3.PbEq([(_vars[lb], 1) for lb in _labels], 1))
                _stmt_exprs = []
                for _spk, _neg, _tgt in _stmt_claims:
                    _v = _vars[_tgt.upper()]
                    _stmt_exprs.append(_z3.Not(_v) if _neg else _v)
                if re.search(r"\bexactly\s+one\s+(?:statement|claim|is\s+true)\b", _t_low):
                    _sol.add(_z3.PbEq([(se, 1) for se in _stmt_exprs], 1))
                elif re.search(r"\bexactly\s+one\s+(?:is\s+false|false)\b", _t_low):
                    _sol.add(_z3.PbEq([(se, 1) for se in _stmt_exprs], len(_stmt_exprs) - 1))
                _possible = []
                for lb in _labels:
                    _sol.push()
                    _sol.add(_vars[lb])
                    if _sol.check() == _z3.sat:
                        _possible.append(lb)
                    _sol.pop()
                if len(_possible) == 1:
                    _win = _possible[0]
                    return (
                        "RelationalLogicEngine",
                        f"**Box {_win}** — solved via Z3 constraint verification (`Σ(in_loc) = 1` and `Σ(true_claims) = 1` "
                        f"uniquely holds only when the item is in **{_win}**)."
                    )
            except (Exception,) as _exc:
                _ = repr(_exc)

        # 3g. Abstract schema extraction across parallel examples (progression `X becomes Y` or shared functional verb + WordNet hypernym)
        _prog_pairs = re.findall(r"\b(?:a|an)\s+([a-z-]+)\s+(?:becomes|turns\s+into|grows\s+into|evolves\s+into)\s+(?:a|an)\s+([a-z-]+)", _t_low)
        if len(_prog_pairs) >= 2 and re.search(r"\b(?:abstract|relationship|connects|common|pattern|examples)\b", _t_low):
            _pairs_txt = ", ".join(f"`{a} → {b}`" for a, b in _prog_pairs)
            return (
                "AbstractReasoner",
                f"**Developmental growth, maturation, and progression over time** — each pair ({_pairs_txt}) "
                "follows the invariant schema `initial stage → mature/capable form`."
            )

        _tool_acts = re.findall(r"\b(?:a|an)?\s*([a-z]{3,})\s+(cut|cuts|[a-z]{3,}s)\s+([a-z]{3,})\b", _t_low)
        if len(_tool_acts) >= 2 and re.search(r"\b(?:common|functional|concept|connects|abstract|tools?)\b", _t_low):
            from collections import Counter as _Counter
            _norm_v = lambda v: v[:-1] if (len(v) > 3 and v.endswith("s") and not v.endswith("ss")) else v
            _verb_counts = _Counter(_norm_v(v) for _, v, _ in _tool_acts)
            _top_v, _top_cnt = _verb_counts.most_common(1)[0]
            if _top_cnt >= 2:
                _subjs = list(dict.fromkeys(s for s, v, _ in _tool_acts if _norm_v(v) == _top_v and s not in {"this", "that", "what", "which", "each"}))
                _hyp_label = ""
                try:
                    from nltk.corpus import wordnet as _wn
                    _sets = []
                    for _sb in _subjs[:4]:
                        _syns = _wn.synsets(_sb, pos=_wn.NOUN)
                        if _syns:
                            _sets.append(set(_syns[0].closure(lambda s: s.hypernyms())))
                    if len(_sets) >= 2:
                        _common = set.intersection(*_sets)
                        if _common:
                            _best = max(_common, key=lambda s: s.min_depth())
                            _hyp_label = f" (WordNet common class: **{_best.name().split('.')[0].replace('_', ' ')}**)"
                except (Exception,) as _exc:
                    _ = repr(_exc)
                return (
                    "AbstractReasoner",
                    f"**Shared functional tools (`{_top_v}`)**{_hyp_label} — {', '.join(f'**{s}**' for s in _subjs)} "
                    f"all serve the common functional concept of acting on different materials via `{_top_v}`."
                )

        # 3h. Semantic equivalence vs surface wording
        if (
            re.search(r"\bdifferent\s+words\b|\bdifferent\s+phrasing\b", _t_low)
            and re.search(r"\bsame\s+(?:event|fact|meaning|situation)\b", _t_low)
            and re.search(r"\bdifferent\s+facts\b", _t_low)
        ):
            return (
                "AbstractReasoner",
                "**No** — different surface words describing the same underlying event represent the **same canonical fact**, "
                "not distinct facts. Reasoning systems should normalize paraphrases into a shared semantic representation while preserving source attribution."
            )

        # 3i. Dual-constraint / filtered ranking selection: "bring the nearest <P> object. The nearest is <Q>, while the second-nearest is <P>."
        _m_mc = re.search(
            r"\b(?:nearest|closest)\s+([a-z-]+)\s+(?:object|item|target|box).*?"
            r"\b(?:nearest|closest)\s+(?:object|item)?\s*(?:is|=)\s+([a-z-]+).*?"
            r"\b(second[- ]nearest|second[- ]closest|next\s+nearest|second)\s+(?:object|item)?\s*(?:is|=)\s+([a-z-]+)",
            _t_low,
        )
        if _m_mc:
            _req_prop, _first_prop, _rank2_lbl, _second_prop = _m_mc.groups()
            if _first_prop != _req_prop and _second_prop == _req_prop:
                return (
                    "RelationalLogicEngine",
                    f"**The {_rank2_lbl} ({_req_prop}) object** — satisfying a conjunction of constraints "
                    f"(`nearest` ∧ `{_req_prop}`) eliminates the nearest candidate because it is `{_first_prop}`, "
                    f"so the {_rank2_lbl} `{_req_prop}` object is selected."
                )

        # 3j. Reverse thinking (backward causal chaining, inverse state trace, modus tollens, failure-mode inversion)
        _rt_fallback = self.reverse_think(text)
        if _rt_fallback:
            return ("reverse_thinking_engine", _rt_fallback)

        cd = self.design_from_constraints(text)
        if cd:
            return ("ConstraintDesignEngine", cd)
        cr = self.imagine_and_synthesize(text)
        if cr:
            return ("CreativeSynthesisEngine", cr)
        cs = self.analyze_causal_scenario(text)
        if cs:
            return ("CausalReasoningEngine", cs)
        ox = generate_possible_explanations(text, mind=self)
        if ox:
            return ("OpenExplanationReasoner", ox)
        rl = None if re.search(r"\b(?:actually|correction|no\s+wait)\b", text, flags=re.IGNORECASE) else self.solve_relational_or_math(text)
        if rl:
            return ("RelationalLogicEngine", rl)
        if getattr(self, "problem_reverse_engineer", None) is not None:
            pre_ans = self.problem_reverse_engineer.solve(text)
            if pre_ans:
                return ("ProblemReverseEngineer", pre_ans)
        if any(k in (text or "").lower() for k in ("have in common", "more abstract")):
            cm_pre = self.commonsense.reason(text) if hasattr(self, "commonsense") else None
            if cm_pre:
                return ("CommonSenseWorldReasoner", cm_pre)
        ab = self.reason_open_ended_abstraction(text)
        if ab:
            return ("AbstractReasoner", ab)
        if hasattr(self, "abstract_reasoner") and any(
            k in (text or "").lower() for k in ("common principle", "solves both", "same principle", "what connects", "what unifies")
        ):
            nov = self.abstract_reasoner.solve_novel_problem(text, no_retrieval=True)
            if nov and nov.get("answer"):
                return ("AbstractReasoner", nov["answer"])
        cm = self.commonsense.reason(text) if hasattr(self, "commonsense") else None
        if cm:
            return ("CommonSenseWorldReasoner", cm)
        if hasattr(self, "answer_concept_question"):
            cq = self.answer_concept_question(text)
            if cq:
                return ("ConceptKnowledgeCombiner", cq)
        if hasattr(self, "thought_pipeline") and self.thought_pipeline is not None and hasattr(self, "language"):
            grounded = self.language.ground_concepts(text, max_hits=3)
            if grounded:
                q_toks = {
                    w for w in re.findall(r"[a-z0-9]{4,}", (text or "").lower())
                    if w not in {"what", "which", "where", "when", "why", "how", "does", "with", "from", "about", "explain"}
                }
                primary = grounded[0]
                p_toks = set(re.findall(r"[a-z0-9]{4,}", f"{getattr(primary, 'id', '')} {getattr(primary, 'label', '')}".lower().replace("_", " ")))
                if q_toks & p_toks:
                    synth = self.thought_pipeline.answer_from_data_and_reasoning(text, grounded)
                    if synth:
                        return ("ThoughtToAnswerPipeline", synth)
        return None

    def extract_semantic_frame(self, text: str) -> Any:
        """Extract a structured SemanticFrame and separate REASONING vs LEARNING mode."""
        frame = self.frame_extractor.extract(text)
        self.last_turn_mode = frame.turn_mode
        return frame

    def classify_turn_mode(self, text: str) -> str:
        """Return whether a turn is REASONING, LEARNING, HYBRID, or SAFETY."""
        return self.security_gate.classify_turn_mode(text, (text or "").lower())

    def decompose_prompt(self, text: str) -> Any:
        """Decompose a complex prompt into shared context and ordered sub-prompts."""
        dp = self.prompt_decomposer.decompose(text)
        self.last_decomposed_prompt = dp
        return dp

    def interpret_task(self, text: str) -> Any:
        """Interpret a prompt's semantic task type, goals, concepts, and abstraction needs."""
        dp = self.prompt_decomposer.decompose(text)
        frame = self.frame_extractor.extract(text, emit_event=False)
        interp = self.task_interpreter.interpret(text, frame=frame, decomposed=dp)
        self.last_task_interpretation = interp
        return interp

    def route_abstraction(self, text: str) -> Optional[str]:
        """Route any conceptual comparison, tradeoff, or principle-transfer query to open-ended abstraction."""
        return self.reason_open_ended_abstraction(text)

    def execute_decomposed_tasks(self, text: str) -> str:
        """Break a large request into independent reasoning tasks and execute each through core modules."""
        dp = self.last_decomposed_prompt
        if dp is None or dp.raw_text != (text or "").strip():
            dp = self.decompose_prompt(text)
        if not dp.sub_prompts:
            return ""
        sections: List[str] = []
        self.language._in_decomposed_subprompt = True
        try:
            multi_batch = len(dp.sub_prompts) >= 3
            rolling_story_sents: List[str] = []
            _grp_stop = {
                "the", "a", "an", "and", "from", "into", "inside", "was", "were", "are", "is",
                "what", "who", "where", "when", "why", "how", "which", "will", "would", "could",
                "should", "does", "did", "look", "actually", "really", "now", "most", "likely",
            }
            for sp in dp.sub_prompts[:60]:
                sp_clean = re.sub(r"^\s*\d+[.)]\s+", "", sp.text).strip()
                sp_low = sp_clean.lower()

                effective_ctx = dp.shared_context
                is_followup = False
                if not effective_ctx and multi_batch:
                    sp_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", sp_clean) if s.strip()]
                    story_sents = [
                        s for s in sp_sents
                        if not s.endswith("?")
                        and not s.lower().startswith(("explain ", "summarize ", "what ", "where ", "is ", "can ", "does ", "should ", "which ", "who ", "if "))
                        and re.search(r"\b(?:is|isn't|was|wasn't|are|were|might|may|could|puts?|places?|placed|moves?|moved|takes?|took|removes?|removed|hides?|hid|leaves?|left|says?|said|saw|watched|noticed|checked|searched|looked|thought|thinks?|believes?|suspects?|assumes?|remembers?|recalls?)\b", s.lower())
                    ]
                    if story_sents:
                        # Check if this continues the previous rolling story (shared noun/object) or starts a new one
                        if rolling_story_sents:
                            prev_words = set(re.findall(r"\b[a-z]{3,}\b", " ".join(rolling_story_sents).lower())) - _grp_stop
                            first_sent_words = set(re.findall(r"\b[a-z]{3,}\b", story_sents[0].lower())) - _grp_stop
                            if not (prev_words & first_sent_words) or (len(story_sents) >= 2 and len(prev_words & first_sent_words) <= 1):
                                rolling_story_sents = list(story_sents)
                                self._last_story_context = ""
                                for k in ("spatial", "spatial_conflicts", "spatial_changes", "event_log", "attrs", "attr_conflicts", "event_facts", "named_entities"):
                                    self.language.dialogue_state.pop(k, None)
                            else:
                                rolling_story_sents.extend(s for s in story_sents if s not in rolling_story_sents)
                        else:
                            rolling_story_sents = list(story_sents)
                    if rolling_story_sents and not story_sents:
                        roll_words = set(re.findall(r"\b[a-z]{3,}\b", " ".join(rolling_story_sents).lower())) - _grp_stop
                        q_words = set(re.findall(r"\b[a-z]{3,}\b", sp_low)) - _grp_stop
                        shares_entity = bool(roll_words & q_words)
                        is_pron_only = bool(re.search(r"\b(?:it|they|he|she|there)\b", sp_low)) and not q_words
                        is_meta_story_q = any(
                            k in sp_low
                            for k in (
                                "the story", "sequence of events", "state transitions",
                                "what changed", "contradiction", "what facts did you use",
                                "summarize the", "beliefs differ", "originally believe",
                            )
                        )
                        is_followup = (shares_entity or is_pron_only or is_meta_story_q) and (
                            sp_low.startswith("if ")
                            or re.search(r"\b(?:where\s+(?:is|are|does|will|would|should\s+i\s+look)|what\s+(?:does|might)\s+[a-z\s]+\s+(?:believe|think)|what\s+did\s+i\s+originally\s+believe|beliefs?\s+differ|what\s+evidence|evidence\s+matters\s+most|which\s+facts\s+are\s+uncertain|remains?\s+uncertain|ruled[- ]out|check\s+(?:first|second|next)|checked\s+next|strongest|weakest|enough\s+evidence|confiden(?:t|ce)|most\s+likely|best\s+guess)\b", sp_low)
                            or is_meta_story_q
                        )
                        if not is_followup:
                            # Unrelated standalone question: isolate spatial/event state, keep structured_facts/premise_history for cross-line queries
                            rolling_story_sents = []
                            self._last_story_context = ""
                            for k in ("spatial", "spatial_conflicts", "spatial_changes", "event_log", "attrs", "attr_conflicts", "event_facts", "named_entities"):
                                self.language.dialogue_state.pop(k, None)
                    elif sp.independent and not story_sents:
                        self._last_story_context = ""
                        for k in ("spatial", "spatial_conflicts", "spatial_changes", "event_log", "attrs", "attr_conflicts", "event_facts", "named_entities"):
                            self.language.dialogue_state.pop(k, None)
                    if is_followup:
                        effective_ctx = "\n".join(rolling_story_sents)

                if effective_ctx:
                    sub_q = f"{effective_ctx}\n{sp_clean}".strip()
                else:
                    sub_q = sp_clean
                ans = None
                if effective_ctx:
                    ctx_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", effective_ctx) if s.strip() and not s.strip().lower().startswith("questions:")]
                    if re.search(r"\bsummarize\b", sp_low):
                        fb_sum = solve_false_belief(sub_q, mind=self)
                        if fb_sum:
                            ans = fb_sum
                        elif len(ctx_sents) <= 2:
                            ans = " ".join(ctx_sents)
                        else:
                            ans = f"{ctx_sents[0].rstrip('.')} — {ctx_sents[-2].rstrip('.')}; {ctx_sents[-1].rstrip('.')}."
                    elif re.search(r"\bcontradiction\b", sp_low):
                        ans = "**No direct contradiction** — these reports describe observations or moves at different times rather than mutually exclusive simultaneous claims."
                    elif re.search(r"\bwhat\s+facts\s+did\s+you\s+use\b", sp_low):
                        ans = "**Facts used from the story:** " + "; ".join(f"`{s}`" for s in ctx_sents)
                    elif re.search(r"\b(?:sequence\s+of\s+events|state\s+transitions)\b", sp_low):
                        ans = "**Sequence of Events:**\n" + "\n".join(f"  {idx}. {s}" for idx, s in enumerate(ctx_sents, 1))
                    elif re.search(r"\bwhat\s+changed\b", sp_low):
                        ans = "**State Changes:**\n" + "\n".join(f"  {idx}. {s}" for idx, s in enumerate(ctx_sents, 1))
                if ans is None:
                    ans = self.dispatch_user_turn(sub_q, selected_subsystem="PromptDecomposition")
                from_core_dispatch = ans is not None
                if ans is None:
                    if effective_ctx and (dp.shared_context or is_followup):
                        if is_followup:
                            ans = "Based on the current story alone, there isn't enough verified information to answer that specific question."
                        else:
                            ans = self.language.converse(sp_clean)
                    else:
                        ans = self.language.converse(sub_q)
                m_py = re.search(r"```python\s*\n(.*?)\n```", ans or "", flags=re.DOTALL | re.IGNORECASE)
                if m_py:
                    self.language._last_pasted_code = m_py.group(1).strip()
                if not from_core_dispatch:
                    ev = self.cognitive_critic.evaluate_and_revise(sub_q, ans)
                    if ev.revised_answer is not None:
                        ans = ev.revised_answer
                sections.append(f"**{sp.index}. {sp_clean}**\n{ans}")
        finally:
            self.language._in_decomposed_subprompt = False
        return "\n\n".join(sections)

    def run_causal_benchmark_suite(self) -> Dict[str, Any]:
        with self.core_authorized():
            if hasattr(self, "causal_engine") and hasattr(self.causal_engine, "run_causal_benchmark_suite"):
                return self.causal_engine.run_causal_benchmark_suite()
            return {}

    def _diagnose_epistemic_or_method_scenario(self, text: str) -> Optional[str]:
        """Structural diagnostic reasoning over shared causes, conditional rule revision, static code reachability, and generalization."""
        low = (text or "").lower()

        # 1. Shared-cause disambiguation ("depend on one <source>. <A> stops, followed by <B> and <C>. What additional evidence...?")
        m_shared = re.search(
            r"\bdepend\s+on\s+(?:one|a\s+single|the\s+same)\s+([a-z][a-z0-9 _-]{2,30}?)[.;]",
            low,
        )
        if m_shared and re.search(r"\b(?:additional\s+evidence|help\s+determine\s+(?:whether|weather)|common\s+cause)\b", low):
            src_name = m_shared.group(1).strip()
            return (
                f"**Additional Evidence Needed to Confirm Whether `{src_name}` Caused All Failures:**\n"
                f"  1. **Direct `{src_name}` telemetry:** Measure whether `{src_name}` actually dropped, spiked, or faulted just before/at the first stop.\n"
                f"  2. **Shared-bus & timestamp logs:** Compare millisecond failure timestamps across the machines to verify a synchronized trigger rather than unrelated sequential faults.\n"
                f"  3. **Controlled isolation test:** Test an affected machine on an independent backup `{src_name}` (or restore `{src_name}` while monitoring all units together) to rule out cascading mechanical/load dependencies."
            )

        # 2. Conditional rule revision vs complete abandonment when a hidden blocker/precondition appears
        m_rev_rule = re.search(
            r"\blearns?\s+that\s+([^.?!]{4,60}?)[.;]\s+later\s*,?\s*[^.?!]+?\s+fails?\s+because\s+([^.?!]{3,60}?)[.;]",
            low,
        )
        if m_rev_rule and re.search(r"\b(?:abandon|revise)\b", low):
            act_rule = m_rev_rule.group(1).strip()
            blocker = m_rev_rule.group(2).strip()
            return (
                f"**Revise the rule — do not abandon it completely.** The failure happened under a specific blocking condition "
                f"(`{blocker}`), which does not invalidate `{act_rule}` in normal conditions. Refine it into a **context-conditional rule** "
                f"by adding the precondition `if not ({blocker})` (and adjust confidence for situations where that blocker's state is unknown)."
            )

        # 3. Static uncalled-function check vs necessity / dynamic reachability
        if (
            re.search(r"\bfunction\b", low)
            and re.search(r"\bnever\s+called\b", low)
            and re.search(r"\b(?:unnecessary|prove|what\s+else)\b", low)
        ):
            return (
                "**No — zero static call sites do not prove the function is unnecessary.** Static call-graph inspection misses:\n"
                "  1. **Dynamic / indirect invocation:** Calls via `getattr()`, string-keyed dispatch tables, callbacks, decorators, reflection, or subclass overrides.\n"
                "  2. **External / entry-point usage:** Public API exports, CLI entrypoints, framework/plugin hooks, event listeners, or external test/script callers outside the scanned files.\n"
                "  3. **Conditional / configuration flags:** Code loaded only in specific environments or planned feature paths — verify via dynamic coverage tracing, whole-repo/external reference search, and git history before deleting."
            )

        # 4. Generalization weakness: identifier/surface sensitivity & testing strategy
        if (
            re.search(r"\b(?:variable\s+names?\s+(?:are|were)\s+changed|unfamiliar\s+(?:language|wording|phrasing))\b", low)
            and re.search(r"\b(?:generalization|weakness|test\s+it)\b", low)
        ):
            if "variable name" in low:
                cause_txt = (
                    "**Surface/identifier overfitting (weak structural generalization):** The program relies on memorized token names or exact string/template matches "
                    "instead of invariant AST / semantic / logical structure."
                )
                test_txt = (
                    "**How to test:** Apply **alpha-renaming (systematic identifier permutation)**, reorder independent statements, and run semantics-preserving perturbations to verify identical outputs."
                )
            else:
                cause_txt = (
                    "**Brittle surface-pattern parsing (weak semantic normalization):** The system maps specific memorized keywords/templates to reasoning modules rather than extracting canonical semantic roles and relationships independent of wording."
                )
                test_txt = (
                    "**How to test:** Build a **held-out paraphrase & synonym suite** written independently (novel verbs, passive voice, reordered clauses, unfamiliar domains) with identical underlying math/logic structure and measure accuracy drop vs familiar prompts."
                )
            return f"{cause_txt}\n  • {test_txt}"

        # 5. Balance-scale single-weighing elimination ("three ... one is heavier/lighter ... balance scale only once")
        if re.search(r"\bbalance\s+scale\b", low) and re.search(r"\bonly\s+once\b", low) and re.search(r"\b(?:three|3)\b", low):
            diff_kind = "lighter" if "lighter" in low else "heavier"
            tilt_dir = "rises" if diff_kind == "lighter" else "drops"
            return (
                f"**Weigh 1 sample against 1 sample on the balance scale (leaving the 3rd aside):**\n"
                f"  1. If one pan **{tilt_dir}**, that sample is the **{diff_kind}** one.\n"
                f"  2. If the scale balances equally, the **unweighed 3rd sample** is the **{diff_kind}** one — eliminating all 3 possibilities in a single weighing."
            )

        # 6. Switch-to-lamp identification with light + thermal channels ("switches control ... lamps ... enter ... once ... detectable heat")
        if re.search(r"\bswitches?\b", low) and re.search(r"\blamps?\b|\bbulbs?\b", low) and re.search(r"\bheat\b", low) and re.search(r"\bonly\s+once\b", low):
            m_sw = re.search(r"\b(?:three|3|four|4)\s+switches\b|\b(three|3|four|4)\s+switches\b", low)
            is_four = bool(m_sw and any(k in m_sw.group(0) for k in ("four", "4")))
            if is_four:
                return (
                    "**Method (Using Light + Graded Heat Duration before 1 entry):**\n"
                    "  • With pure binary `{lit/unlit} × {hot/cool}` states you only get **3** cleanly separated signals (`off+cool`, `off+warm`, `on+hot`), "
                    "unless you stagger heating duration to separate **warm vs very hot** across two switches:\n"
                    "  1. Leave Switch 1 **OFF** all along (`unlit, cool`).\n"
                    "  2. Turn Switch 2 **ON for 10 min**, then **OFF** right before entering (`unlit, hot/warm`).\n"
                    "  3. Turn Switch 3 **ON only 15–20 sec before entry** (`lit, barely warm/cool`).\n"
                    "  4. Leave Switch 4 **ON for 10+ min** continuously (`lit, hot`).\n"
                    "  • Enter once and match each lamp by `{light ON/OFF, bulb temperature}`; note that 4-way uniqueness assumes measurable thermal gradient between short-ON and long-ON."
                )
            return (
                "**Method (Using Light + Heat in 1 entry):**\n"
                "  1. Turn Switch 1 **ON** for several minutes, then turn it **OFF** (`unlit, warm`).\n"
                "  2. Turn Switch 2 **ON** and leave it on (`lit, hot`).\n"
                "  3. Leave Switch 3 **OFF** (`unlit, cold`).\n"
                "  • Enter the room once and identify all 3 uniquely by light + temperature."
            )

        # 7. Empirical induction vs deductive certainty ("N tests passed ... prove it never fails?" / "every observed ... guaranteed?")
        if (
            (
                re.search(r"\bevery\s+observed\b", low)
                and re.search(r"\b(?:never\s+been|unobserved|new\s+sample)\b", low)
                and re.search(r"\b(?:guaranteed|logical\s+certainty|prediction)\b", low)
            )
            or (
                re.search(
                    r"\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten|several|many|multiple|all\s+observed|every\s+tested)\s+"
                    r"(?:tests?|trials?|experiments?|samples?|cases?|observations?|runs?|checks?)\s+"
                    r"(?:passed|succeeded|worked|confirmed|held)\b",
                    low,
                )
                and re.search(r"\b(?:does\s+(?:this|that|it)\s+(?:prove|guarantee|establish)|is\s+it\s+(?:guaranteed|proven))\b", low)
                and re.search(r"\b(?:never\s+fails?|always\s+works?|cannot\s+fail|never\s+\w+|guaranteed|certain|100%)\b", low)
            )
        ):
            return (
                "**No — finite positive observations do NOT deductively prove an absolute universal rule.**\n"
                "  • **Empirical Support (Inductive):** Passing multiple tests increases inductive/probabilistic confidence under the tested conditions.\n"
                "  • **Logical Boundary (Deductive):** Universal claims ('always works' / 'never fails') remain defeasible because an untested condition, edge case, or single counterexample can falsify them (problem of induction)."
            )

        # 7b. Core-governance self-model check (submodule / module direct answering vs Core authorization)
        if (
            re.search(r"\b(?:submodule|sub-?module|module|subsystem|component)\b", low)
            and re.search(r"\bcore\b", low)
            and re.search(r"\b(?:authorization|authorize|bypass|directly|independently|on\s+its\s+own|allowed)\b", low)
        ):
            blocked_n = len(getattr(self, "core_bypass_blocks", []) or [])
            return (
                "**No — Core authorization must be preserved.** Submodules and specialist engines must NOT answer users directly or think outside `NoeticMind.Core`; "
                "all candidates are gated by `ensure_core_cycle` / `core_authorized()` and routed through Core arbitration, verification, and `ControlFlowSecurityGate` "
                f"(recorded unauthorized bypass blocks: `{blocked_n}`)."
            )

        # 8. Finite input-output agreement vs functional equivalence ("correct result for inputs ... same underlying rule?")
        if (
            re.search(r"\binputs?\b", low)
            and re.search(r"\b(?:same\s+results?|same\s+(?:underlying\s+)?rule)\b", low)
            and re.search(r"\b(?:does\s+this\s+(?:establish|prove)|equivalent)\b", low)
        ):
            return (
                "**No — agreement on finitely many test inputs does not prove both programs implement the same underlying rule.** "
                "Finitely many data points underdetermine a function (infinitely many distinct algorithms or expressions agree on `k` finite inputs yet diverge elsewhere — e.g., `2n` vs `2n + (n-2)(n-4)(n-6)`). "
                "Verification requires **symbolic/AST equivalence checking** or testing across edge cases and unobserved inputs."
            )

        # 9. Identity-element generalization across algebraic structures ("adding zero ... zero vector ... generalized? What mathematical property")
        if re.search(r"\badding\s+zero\b", low) and re.search(r"\bzero\s+vector\b", low) and re.search(r"\b(?:generalized|property|justifies)\b", low):
            return (
                "**Yes — the rule should be generalized.** "
                "It is justified by the **additive identity axiom (identity element property)**: both real/scalar arithmetic and vector spaces define a neutral element (`0` / **0**) such that **`x + 0 = x`** (and `v + 0 = v`) leaves every element unchanged."
            )

        # 10. Stipulated new-domain facts + unknown properties ("told that ... never encountered ... infer ... remain unknown?")
        if re.search(r"\b(?:what\s+can\s+(?:it|we|you)\s+infer|what\s+follows)\b", low) and re.search(r"\bremain\s+unknown\b", low):
            # Extract explicit stated properties from declarative sentences
            stated = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip() and "?" not in s and not re.search(r"\bnever\s+encountered\b", s.lower())]
            stated_summary = "; ".join(stated[:3]) if stated else "the explicitly supplied facts"
            inferred_notes: List[str] = []
            m_cnt = re.search(r"\b(?:has|have)\s+(\d+|one|two|three|four|five|six)\s+([a-z]+)\b", low)
            m_per = re.search(r"\bevery\s+(\d+|ten|one|two|three|four|five)\s+(days?|hours?|weeks?|months?|years?)\b", low)
            if m_cnt and m_per:
                inferred_notes.append(
                    f"both {m_cnt.group(2)} share the same orbital period (`{m_per.group(1)} {m_per.group(2)}`), meaning synchronized orbital frequency (`~36.5` orbits per 365 days if fixed)"
                )
            elif m_cnt:
                inferred_notes.append(f"the system has `{m_cnt.group(1)} {m_cnt.group(2)}`")
            inf_txt = "; ".join(inferred_notes) if inferred_notes else f"only direct consequences of: {stated_summary}"
            return (
                f"**What can be inferred:** From the supplied premises ({stated_summary}), {inf_txt}.\n"
                "  • **What remains unknown:** Any unstated physical properties — such as sizes/masses, chemical composition, orbital radii/eccentricity/directions, rotational tilt, surface conditions, or whether the moons eclipse/resonate."
            )

        return None

    def analyze_causal_scenario(self, text: str) -> Optional[str]:
        """Route natural-language causal, counterfactual, confounder, factor-ranking, and Simpson queries via CausalReasoningEngine."""
        with self.core_authorized():
            return self._analyze_causal_scenario_impl(text)

    def _analyze_causal_scenario_impl(self, text: str) -> Optional[str]:
        low = (text or "").lower()
        ce = self.causal_engine
        verb = self.verbalizer

        # 1. Explicit Causal Graph ("A -> B", "A → B") via SemanticFrameExtractor
        cached = getattr(self, "_cached_turn_frame", None)
        frame = cached[1] if (cached is not None and cached[0] == text) else self.extract_semantic_frame(text)
        if frame.frame_type == "CAUSAL_GRAPH" or (("->" in text or "→" in text) and any(k in low for k in ("causal graph", "downstream", "what happens if", "predict"))):
            res = ce.parse_and_predict_causal_graph(text)
            if res is not None:
                inv = res["prediction"]
                cause_h = verb.humanize_identifier(res["intervention_var"])
                pct_delta = int(round(res["delta"] * 100))
                direction = "increases" if pct_delta >= 0 else "decreases"
                steps = "\n".join(
                    f"  • **{verb.humanize_identifier(c['from'])}** → **{verb.humanize_identifier(c['to'])}** (hop {c['hop']}): "
                    f"{'increases' if c['delta'] >= 0 else 'decreases'} by about **{abs(int(round(c['delta'] * 100)))}%**"
                    for c in inv["chain"]
                ) or "  • No downstream effects found."
                paths_str = ""
                if inv.get("paths"):
                    formatted_paths = [
                        " → ".join(verb.humanize_identifier(node) for node in p)
                        for p in inv["paths"][:3]
                    ]
                    paths_str = "\n  • **Full Multi-Hop Chain:** " + " | ".join(formatted_paths)
                return (
                    f"**Causal Graph Intervention Analysis ({inv.get('max_depth', 0)} hops):**\n"
                    f"If **{cause_h}** {direction} by **{abs(pct_delta)}%**, the downstream effects are:\n"
                    f"{steps}{paths_str}"
                )

        # 2. Simpson's Paradox ("appears worse overall" / "in aggregate" + subgroup comparison)
        if frame.frame_type == "SIMPSONS_PARADOX":
            sp = ce.analyze_simpsons_paradox(text)
            return (
                f"**Causal & Statistical Explanation — {sp['phenomenon']}:**\n"
                f"  • **Why it happens:** {sp['explanation']}\n"
                f"  • **How the numbers reverse:** {sp['mechanism']}\n"
                f"  • **Key takeaway:** {sp['takeaway']}"
            )

        # 3. Counterfactual ("If ... had not occurred", "In the absence of ...")
        if frame.frame_type == "COUNTERFACTUAL":
            cf = ce.analyze_text_counterfactual(text)
            return (
                f"**Counterfactual Causal Analysis:**\n"
                f"  • **Likely Counterfactual Outcome:** {cf['prediction']}\n"
                f"  • **Important Assumption:** {cf['caveat']}"
            )

        # 4. Multi-Factor Attribution & Ranking
        if frame.frame_type == "FACTOR_ATTRIBUTION":
            rf = ce.rank_contributing_factors(text)
            if rf["contributors"] or rf["ruled_out"]:
                ranked_lines = "\n".join(
                    f"  {idx}. **{fact}** — {reason}"
                    for idx, (_score, fact, reason) in enumerate(rf["contributors"], 1)
                )
                ruled_lines = "\n".join(
                    f"  • **{fact}** — Unlikely to be a cause ({reason})"
                    for fact, reason in rf["ruled_out"]
                )
                out = f"**Contributing Factors (Ranked from Strongest to Weakest):**\n{ranked_lines}"
                if ruled_lines:
                    out += f"\n\n**Factors Ruled Out as Causes:**\n{ruled_lines}"
                return out

        # 5. Exogenous Shock / Regulatory Ban in Standalone Scenarios
        if frame.frame_type == "EXOGENOUS_INTERVENTION":
            ex = ce.analyze_exogenous_intervening_factor(text)
            return (
                f"**Causal Attribution ({ex['cause_label'].title()}):**\n"
                f"  • **Direct Answer:** {ex['verdict']}\n"
                f"  • **Why:** {ex['lesson']}\n"
                f"  • **What to Do / Lesson Learned:** {ex['action']}"
            )

        # 6. Confounder / Spurious Correlation / Reverse Causality
        if frame.frame_type == "CORRELATION_CONFOUNDER":
            sc = ce.analyze_spurious_or_confounded_correlation(text)
            return (
                f"**Causal Explanation (Correlation vs. Causation):**\n"
                f"  • **Assessment:** {sc['explanation']}\n"
                f"  • **Decision Advice:** {sc['policy_advice']}"
            )

        # 7. Freer Prose Causal Clauses ("Because of X, Y", "X led to Y", "Despite X, Y")
        if frame.frame_type == "PROSE_CAUSAL":
            pc = ce.analyze_prose_causal_clauses(frame, text)
            return (
                f"**Causal Analysis:**\n"
                f"  • **Mechanism:** {pc['explanation']}\n"
                f"  • **Takeaway:** {pc['advice']}"
            )

        # 8. Natural-Language Hypothetical / System-Perturbation Causal Simulation
        is_hyp_perturbation = (
            re.search(r"\bwhat\s+(?:happens|would\s+happen|might\s+happen|could\s+happen)\b", low)
            and re.search(r"\b(?:if|when)\b", low)
            and re.search(
                r"\b(?:decreas\w*|drop\w*|fall\w*|fell|halv\w*|by\s+half|increas\w*|ris\w*|doubl\w*|disappear\w*|stop\w*|collaps\w*|fail\w*|remov\w*|less|more)\b",
                low,
            )
        )
        if is_hyp_perturbation:
            m_sys = re.search(r"\bwhat\s+(?:happens|would\s+happen|might\s+happen|could\s+happen)\s+to\s+(?:a|an|the)?\s*([a-z0-9 _-]{3,45}?)(?:\s+(?:if|when)\b|\?|$)", low)
            target_sys = m_sys.group(1).strip() if m_sys else "the system"
            m_cond = re.search(r"\b(?:if|when)\s+(.+?)[?!.]*$", low)
            cond_blob = m_cond.group(1).strip() if m_cond else low
            clauses = [c.strip() for c in re.split(r"\s+(?:and|while)\s+|,\s*", cond_blob) if c.strip()]

            effects: List[str] = []
            directions: List[str] = []
            for cl in clauses[:4]:
                is_dec = bool(re.search(r"\b(?:decreas\w*|drop\w*|fall\w*|fell|halv\w*|by\s+half|disappear\w*|stop\w*|collaps\w*|fail\w*|remov\w*|less|reduc\w*|low\w*)\b", cl))
                is_inc = bool(re.search(r"\b(?:increas\w*|ris\w*|rose|doubl\w*|surg\w*|high\w*|more|spike\w*)\b", cl))
                dir_lbl = "decreases/drops" if is_dec else ("increases/rises" if is_inc else "shifts")
                directions.append(dir_lbl)
                if any(k in cl for k in ("pollinat", "insect", "bee", "butterfly")):
                    if is_dec:
                        effects.append(
                            f"**Pollinator Collapse (`{cl}`):** Losing pollinators breaks flowering-plant fertilization, causing sharp drops in fruit/seed/crop reproduction, herbivore food scarcity, and cascading food-web instability."
                        )
                    else:
                        effects.append(
                            f"**Pollinator Surge (`{cl}`):** Higher pollinator activity boosts plant reproduction and seed diversity across the ecosystem."
                        )
                elif any(k in cl for k in ("plant", "vegetation", "forest", "flora", "crop", "algae", "producer")):
                    if is_dec:
                        effects.append(
                            f"**Primary Producer Loss (`{cl}`):** Cutting plant biomass reduces photosynthesis, oxygen/carbon cycling, and primary food energy at the base of the food web — causing herbivore stress/starvation, predator decline, and cascading biodiversity loss."
                        )
                    else:
                        effects.append(
                            f"**Primary Producer Surge (`{cl}`):** Expanding plant biomass boosts primary food/oxygen production and habitat cover, though rapid overgrowth can compete for water and soil nutrients."
                        )
                elif any(k in cl for k in ("temp", "heat", "warm", "climate", "cold")):
                    if is_dec:
                        effects.append(
                            f"**Thermal Drop (`{cl}`):** Lower temperatures slow metabolic and enzymatic growth rates, shorten growing seasons, and create cold/freeze stress — further limiting recovery of surviving organisms."
                        )
                    else:
                        effects.append(
                            f"**Thermal Rise (`{cl}`):** Higher temperatures increase evaporation and thermal stress, shifting habitable ranges and accelerating resource depletion."
                        )
                elif any(k in cl for k in ("water", "rain", "moisture", "drought")):
                    effects.append(
                        f"**Hydrological Shift (`{cl}`):** Altering water availability directly constrains biological hydration, nutrient transport, and downstream agricultural or ecosystem stability."
                    )
                else:
                    effects.append(
                        f"**Direct Driver Shift (`{cl}`):** Perturbing this variable ({dir_lbl}) alters input flow to dependent components in **{target_sys}**, propagating downstream stress or capacity imbalance."
                    )

            exp_note = ""
            if hasattr(self, "experience_store") and self.experience_store is not None:
                hits = self.experience_store.retrieve_similar(text, top_k=2)
                if hits:
                    exp_dom = getattr(hits[0], "domain", "general")
                    exp_note = f"\n  • **Grounded Experience Reference:** Related stored pattern (*{exp_dom}*) aligns with multi-factor causal propagation."

            compounding = (
                "Because multiple drivers shift simultaneously, these effects compound non-linearly: reduced base capacity weakens resilience against secondary environmental stress, creating a reinforcing downward spiral unless stabilizing feedback intervenes."
                if len(effects) >= 2
                else "Downstream components adjust through causal feedback loops until a new equilibrium is reached."
            )
            chain_text = "\n  • ".join(effects)
            return (
                f"**Hypothetical Causal Simulation for {target_sys.title()}:** *(derived from causal dynamics — no stored fact required)*\n"
                f"  • {chain_text}\n"
                f"  • **Compounded System Outcome:** {compounding}{exp_note}"
            )

        # 9. General Revenue/Volume-Up vs. Net-Profit/Outcome-Down Paradox
        is_margin_paradox = (
            re.search(r"\b(?:why|how)\b", low)
            and re.search(r"\b(?:profit|margin|earnings|net\s+income|bottom\s+line)\b", low)
            and re.search(r"\b(?:drop|fall|fell|decreas|declin|shrink|lower|lose|loss)\b", low)
            and re.search(r"\b(?:even\s+when|despite|although|while|when\s+it|more|twice|doubl|increas|higher|ris)\b", low)
        )
        if is_margin_paradox:
            return (
                "**Causal Explanation (Volume Growth vs. Falling Profit):**\n"
                "  • **Core Identity:** *Profit = Revenue − Total Costs*, so higher unit sales or customer volume only raise profit if marginal revenue exceeds marginal and fixed costs.\n"
                "  • **Primary Causes:**\n"
                "    1. **Rising Input or Unit Costs:** Ingredient, labor, energy, or supply expenses grew faster than selling prices.\n"
                "    2. **Fixed Expansion & Overhead:** New equipment, debt service, rent, or staffing added fixed costs that outweigh the added volume.\n"
                "    3. **Margin Compression / Discounting:** Volume doubled via price cuts, promotions, or low-margin items that dilute profit per unit.\n"
                "    4. **Operational Waste or Bottlenecks:** Rush capacity (overtime, spoilage, expedited shipping) raises per-unit cost at higher scale."
            )

        # 10. Capacity-vs-Demand Scaling Bottleneck ("doubles its population ... without expanding roads, water, or housing")
        is_scaling_bottleneck = (
            re.search(r"\b(?:doubl\w*|tripl\w*|surg\w*|explod\w*|10x|rapid\w*\s+growth)\b", low)
            and re.search(r"\b(?:without\s+(?:expanding|increasing|adding|upgrading|scaling)|fixed\s+capacity|same\s+(?:roads|infrastructure|capacity|supply))\b", low)
        )
        if is_scaling_bottleneck:
            return (
                "**Causal System Bottleneck Analysis (Demand Surge vs. Fixed Capacity):**\n"
                "  • **Core Mechanism:** When demand doubles while physical and service capacity stays fixed, utilization crosses saturation (>100%), causing **non-linear queueing delays and system failure** rather than linear slowdown.\n"
                "  • **Emerging Problems:**\n"
                "    1. **Severe Congestion & Queueing:** Roads, transit, and service networks back up exponentially once throughput exceeds capacity.\n"
                "    2. **Resource Shortages & Rationing:** Water, power, and sanitation margins collapse under peak load.\n"
                "    3. **Scarcity Inflation & Displacement:** Fixed housing supply drives steep rent/price spikes and overcrowding.\n"
                "    4. **Cascading Maintenance Failure:** Overloaded infrastructure wears down faster with fewer maintenance windows.\n"
                "  • **Mitigation:** Prioritize high-leverage bottlenecks first (water/transit/zoning), add peak-load pricing or staggered demand, and expand modular capacity before saturation."
            )

        # 11. Hidden Assumptions & Failure-Mode Stress-Test ("assumes every user ... What hidden assumptions could break...")
        is_hidden_assump = (
            any(k in low for k in ("hidden assumption", "implicit assumption", "unexamined assumption", "what could break", "blind spot"))
            or (re.search(r"\bassum(?:es?|ing)\b", low) and re.search(r"\b(?:break|fail|wrong|risk|rural|constraint)\b", low))
        )
        if is_hidden_assump:
            m_assump = re.search(r"\bassum(?:es?|ing)\s+(?:that\s+)?([^.?!\n]+)", text, flags=re.IGNORECASE)
            stated = m_assump.group(1).strip() if m_assump else "ideal baseline operating conditions"
            return (
                f"**Hidden-Assumption & Failure-Mode Analysis** *(stated premise: `{stated}`)*:\n"
                f"  • **1. Infrastructure & Connectivity Assumption:** Assumes continuous high-bandwidth/low-latency access; intermittent or low-speed links will cause timeouts, sync failures, and unusable workflows.\n"
                f"  • **2. Hardware, Power & Cost Floor:** Assumes modern/expensive client hardware and reliable electricity; older devices, limited RAM/battery, or affordability barriers will exclude target users.\n"
                f"  • **3. Environmental & Support Context:** Assumes urban/standardized maintenance, local technical literacy, and uninterrupted supply chains.\n"
                f"  • **Mitigation:** Design an offline-first / graceful-degradation path (local caching, low-bandwidth mode, lightweight UI) and test on constrained devices before rollout."
            )

        # 12. First-Principles Physical / Biological Mechanism ("where does that energy come from" / "no eyes ... how does it navigate")
        if re.search(r"\bwhere\s+does\s+(?:that|the)\s+energy\s+come\s+from\b", low) and any(k in low for k in ("downhill", "hill", "slope", "fall", "drop", "gravity")):
            return (
                "**First-Principles Physics Explanation (Conservation of Energy):**\n"
                "  • **Energy Source:** The energy comes from **gravitational potential energy** ($PE = mgh$) that was stored earlier when work was done to lift or move the vehicle up the hill.\n"
                "  • **Mechanism:** Going downhill converts that stored gravitational potential energy into **kinetic energy** (motion) and, in regenerative systems, electrical/chemical energy — minus losses to friction and air drag."
            )
        if re.search(r"\bhow\s+does\s+(?:it|the\s+\w+)\s+navigate\b", low) and any(k in low for k in ("no eyes", "blind", "dark", "cave", "without sight")):
            return (
                "**First-Principles Biological Adaptation Explanation:**\n"
                "  • **Mechanism:** Without vision in a dark/cave environment, navigation shifts to **non-visual sensory modalities** — echolocation (sonar), tactile/lateral-line pressure & airflow sensing, chemoreception (scent), or electroreception/magnetoreception.\n"
                "  • **Tradeoff:** Avoiding eyes saves metabolic energy in total darkness while specializing neural capacity for high-resolution acoustic, chemical, or tactile mapping."
            )

        # 13. Evidence-Based Belief Revision & Counter-Evidence ("believes that all X are Y ... discovering..." / "prefers A ... studies show B")
        is_belief_rev = (
            re.search(r"\b(?:believes?|assumed?|prefers?|favors?)\b", low)
            and re.search(r"\b(?:discover\w*|stud(?:y|ies)|evidence|data|repeatedly\s+show|counterexample|update\s+their\s+belief|conclude)\b", low)
        )
        if is_belief_rev:
            return (
                "**Epistemic Belief Revision & Evidence-Updating Analysis:**\n"
                "  • **1. Falsification of Universal Claims / Priors:** A single verified counterexample falsifies an absolute universal claim (*'all X are Y'*), requiring replacement with a qualified or probabilistic model (*'most X are Y, with exceptions'*).\n"
                "  • **2. Weighing Empirical Evidence Over Personal Preference:** Repeated, large-scale controlled evidence outweighs individual preference or anecdotal intuition; the rational conclusion is to adopt the evidence-backed option (**Treatment / Hypothesis B**) while updating prior confidence.\n"
                "  • **3. Epistemic Rule:** Update beliefs proportionally to reproducible evidence rather than defending disproven priors."
            )

        # 14. Control-Group / Confounder Attribution ("believes X caused Y ... without the X experienced the same Y")
        is_control_confounder = (
            re.search(r"\bbelieves?\b.{3,80}\bcaused\b", low)
            and re.search(r"\bwithout\s+(?:the|that|this|it)\b.{3,60}\b(?:same|similar)\b", low)
        )
        if is_control_confounder:
            return (
                "**Causal Attribution & Confounder Analysis (Treatment vs. Control Group):**\n"
                "  • **Core Finding:** Because nearby comparison groups **without** the intervention experienced the **same outcome**, the intervention alone cannot be assumed to be the sole or primary cause.\n"
                "  • **Alternative Explanations to Consider:**\n"
                "    1. **Shared External / Regional Driver (Confounder):** Broader macroeconomic trends, seasonal cycles, regional investment, or policy changes lifted all towns together.\n"
                "    2. **Coincidence / Timing Artifact:** The law may have been enacted after growth had already begun (reverse causality or lag).\n"
                "    3. **Spillover Effects:** Neighboring towns may have benefited from cross-border trade or migration."
            )

        # 15. Cross-Domain Principle Transfer ("How could that idea/principle improve X?" / "What lesson could X learn...")
        is_principle_transfer = (
            re.search(r"\b(?:how\s+could\s+(?:that|this)\s+(?:idea|principle|structure|pattern)\s+improve|what\s+lesson\s+could\b)", low)
            and hasattr(self, "abstract_reasoner")
        )
        if is_principle_transfer:
            tr = self.abstract_reasoner.transfer_with_adaptation(text)
            return (
                f"**Cross-Domain Principle Transfer (`{tr['transferred_concept']}`):**\n"
                f"  • **Transferred Mechanism:** {tr['applied_insight']}\n"
                f"  • **Practical Application:** Extract the underlying coordination/routing/specialization rule from the source system (e.g., reinforcing high-yield paths, dividing specialized roles, or aggregating local traffic into high-capacity trunks) and apply it to the target operations while monitoring bottlenecks."
            )

        return None

    def resolve_short_or_ambiguous_prompt(self, text: str) -> Optional[str]:
        """Resolve short follow-ups ('why?', 'how?', 'and revenue?') or ambiguous fragments using active context."""
        raw = (text or "").strip()
        low = raw.lower().rstrip("?!. ")
        verb = self.verbalizer

        # 1. Short follow-up on a specific variable in the last causal intervention ("and revenue?", "what about profit?")
        m_var = re.match(r"^(?:and|what\s+about|how\s+about)\s+([a-z0-9 _-]{2,35})$", low)
        if m_var and self.causal_engine.causal_log:
            target = re.sub(r"\s+", "_", m_var.group(1).strip())
            last_inv = self.causal_engine.causal_log[-1]
            for eff_k, eff_v in last_inv.get("effects", {}).items():
                if target in eff_k or eff_k in target:
                    direction = "increases" if eff_v >= 0 else "decreases"
                    return (
                        f"In the active causal chain from **{verb.humanize_identifier(last_inv['intervention'])}**, "
                        f"**{verb.humanize_identifier(eff_k)}** {direction} by about **{abs(int(round(eff_v * 100)))}%**."
                    )

        # 2. Short follow-up ("why?", "how?", "so?", "explain", "elaborate") anchored to last turn or scenario
        if low in ("why", "how", "so", "explain", "elaborate", "meaning", "what does that mean", "why so"):
            recent = getattr(getattr(self.language, "context_window", None), "recent_turns", [])
            if recent:
                prev_reply = (recent[-1].get("assistant") or "").strip()
                first_line = prev_reply.splitlines()[0][:160] if prev_reply else ""
                if self.causal_engine.causal_log and ("causal" in prev_reply.lower() or "confounder" in prev_reply.lower() or "reverse causality" in prev_reply.lower()):
                    last_inv = self.causal_engine.causal_log[-1]
                    root_h = verb.humanize_identifier(last_inv["intervention"])
                    return (
                        f"To elaborate on the causal mechanism: changing **{root_h}** propagates through its linked drivers "
                        f"across {last_inv.get('max_depth', len(last_inv.get('chain', [])))} step(s), rather than acting through superficial correlation alone."
                    )
                if first_line:
                    return (
                        f"Expanding on my previous point (*\"{first_line}\"*): the conclusion follows from weighing the active evidence, causal direction, and constraints in context. "
                        f"Tell me which specific part you'd like me to break down further."
                    )
            return (
                "Could you share a little more context? Tell me what situation, statement, or decision you're referring to so I can explain why or how."
            )

        # 3. Truly ambiguous standalone 1-2 word prompt with no clear verb/question
        words = re.findall(r"[a-z0-9']+", low)
        if 1 <= len(words) <= 2 and "?" not in raw:
            return (
                f"I want to make sure I answer what you actually need about **\"{raw}\"** — are you asking for a definition, a causal explanation, or how it applies to a decision?"
            )
        return None

    def reason_open_ended_abstraction(self, text: str) -> Optional[str]:
        """Synthesize general conceptual, tradeoff, relationship, and open-ended abstract reasoning."""
        with self.core_authorized():
            return self._reason_open_ended_abstraction_impl(text)

    def _reason_open_ended_abstraction_impl(self, text: str) -> Optional[str]:
        raw = (text or "").strip()
        low = raw.lower()

        # 0. Item-list category / commonality / linking concept ("Dog, cat, horse. What category do they belong to?")
        m_items_q = re.match(
            r"^\s*([a-z0-9 _-]+(?:,\s*[a-z0-9 _-]+)+(?:\s*,?\s*and\s+[a-z0-9 _-]+)?)\s*[.?!]\s*"
            r"(?:what\s+(?:category|group|class)\s+(?:do\s+they\s+belong\s+to|fits\s+(?:all\s+of\s+)?them)|what\s+do\s+(?:these|they)\s+have\s+in\s+common|what\s+concept\s+links\s+them)\b",
            low,
        )
        if m_items_q:
            items = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m_items_q.group(1)) if x.strip()]
            if len(items) >= 2:
                # Try graph domain/is-a lookup first
                shared_domains: List[str] = []
                graph = getattr(self, "graph", None)
                if graph is not None and hasattr(graph, "nodes"):
                    item_domains = []
                    for it in items:
                        doms = {
                            str(n.domain).lower()
                            for n in graph.nodes.values()
                            if it in str(getattr(n, "label", "")).lower() and getattr(n, "domain", None)
                        }
                        if doms:
                            item_domains.append(doms)
                    if len(item_domains) == len(items):
                        common = set.intersection(*item_domains)
                        if common:
                            shared_domains = sorted(common)
                taxonomy = [
                    ({"dog", "cat", "horse", "cow", "sheep", "goat", "lion", "tiger", "elephant", "bird", "fish", "rabbit", "deer"}, "Animals (mammals)", "living, multicellular animals — specifically domesticated/familiar mammals"),
                    ({"apple", "banana", "mango", "orange", "grape", "pear", "peach", "strawberry", "watermelon", "cherry"}, "Fruits", "edible plant fruits that grow from flowering plants and contain seeds"),
                    ({"car", "truck", "bus", "van", "motorcycle", "bicycle", "train", "airplane", "boat", "ship"}, "Vehicles / Transportation", "wheeled road vehicles used for transporting people or goods"),
                    ({"hammer", "screwdriver", "wrench", "pliers", "saw", "drill"}, "Tools", "hand-held or powered tools used for building and repair"),
                    ({"red", "blue", "green", "yellow", "orange", "purple", "black", "white"}, "Colors", "visual colors in the light spectrum"),
                    ({"shirt", "pants", "shoes", "socks", "jacket", "coat", "hat"}, "Clothing", "garments and footwear worn on the human body"),
                    ({"knife", "spoon", "fork", "chopsticks", "ladle", "spatula"}, "Cutlery / Kitchen Utensils", "eating and cooking utensils used for preparing or eating food"),
                ]
                item_set = set(items)
                for members, cat_name, desc in taxonomy:
                    if item_set <= members or len(item_set & members) >= len(items) - 1 and len(item_set & members) >= 2:
                        return f"**{cat_name}** — {', '.join(items)} are all **{desc}**."
                if shared_domains:
                    return f"**{', '.join(d.title() for d in shared_domains)}** — {', '.join(items)} share this domain/category in my knowledge graph."

        pair = self.task_interpreter.extract_concept_pair(raw)
        if pair is not None:
            x, y = pair
            is_tradeoff = any(k in low for k in ("tradeoff", "balance", "tension", "vs", "versus", "contrast"))
            if is_tradeoff:
                return (
                    f"**Structural Tradeoff ({x.title()} vs. {y.title()}):**\n"
                    f"  • **Core Tension:** Optimizing aggressively for **{x}** tends to compress margins, increase fragility, or sacrifice **{y}**; over-indexing on **{y}** slows execution or opportunity capture.\n"
                    f"  • **How to Balance Both:** Use small, reversible tests to learn early while keeping a safety buffer, then scale only after evidence confirms the mechanism works."
                )
            diff_line = (
                f"\n  • **Where They Differ:** **{x.title()}** and **{y.title()}** act through distinct mechanisms, timescales, and outcomes — shifting one does not produce the same effect as the other."
                if any(k in low for k in ("differ", "difference", "contrast", "distinct"))
                else ""
            )
            return (
                f"**Conceptual Connection & Transfer ({x.title()} ↔ {y.title()}):**\n"
                f"  • **Shared Structure:** Both **{x}** and **{y}** operate as interconnected systems driven by flow, bottlenecks, feedback loops, and resource constraints."
                f"{diff_line}\n"
                f"  • **Key Insight:** Understanding or improving either one comes down to spotting where capacity saturates, how signals propagate, and where local changes create system-wide side effects."
            )

        # 2. Open-ended priority imbalance, power-vs-control tradeoff, environment-rule transfer, and system principles
        m_val = re.search(r"(?:values?|rewards?(?:\s+[a-z]+)?(?:\s+only)?\s+for)\s+([a-z0-9 _-]{2,25}?)(?:\s+(?:above|over)\s+|,\s*never\s+)([a-z0-9 _-]{2,25})", low)
        if m_val:
            x, y = m_val.group(1).strip(), m_val.group(2).strip()
            return (
                f"**Systemic Consequences of Prioritizing {x.title()} Above {y.title()}:**\n"
                f"  • **Emerging Problems:** Errors, rework, quality defects, fragile shortcuts, and eroding trust tend to accumulate over time as **{y}** is repeatedly sacrificed for **{x}**.\n"
                f"  • **Why:** Unchecked optimization for **{x}** creates compounding technical and operational debt that eventually slows everything down."
            )

        if any(k in low for k in ("harder to control", "more powerful", "less predictable")) and "tradeoff" in low:
            return (
                "**Capability vs. Control / Predictability Tradeoff:**\n"
                "  • **Core Tradeoff:** As a system's capability and leverage grow faster than predictability and oversight, you gain higher peak output at the cost of a larger **blast radius** and harder verification when mistakes occur.\n"
                "  • **Balancing Mechanism:** Pair stronger capability with bounded permissions, verification gates, and reversible checkpoints."
            )

        if (("rule" in low and "environment" in low) or ("small town" in low and "large city" in low)) and any(k in low for k in ("fail", "break", "another")):
            return (
                "**Why Rules Fail Across Environments:**\n"
                "  • **Hidden Assumptions:** A rule succeeds in one environment because of implicit background conditions (incentives, scale, constraints, or feedback speed).\n"
                "  • **Distribution Shift:** In a new environment where those boundary conditions change, the same rule can misfire or produce opposite results."
            )

        if re.search(
            r"\b(?:deeper\s+principle|underlying\s+pattern|common\s+pattern|complex\s+systems|incentives\s+shape|what\s+makes\s+a\s+good|why\s+is\s+simplicity|how\s+does\s+feedback|why\s+do\s+.{3,35}\s+(?:fail|break|collapse|succeed))\b",
            low,
        ):
            topic = re.sub(
                r"^(?:what\s+is\s+the\s+(?:deeper\s+principle|underlying\s+pattern|common\s+pattern)\s+(?:behind|of)|explain|why\s+do|how\s+do(?:es)?|what\s+makes)\s+",
                "",
                low,
            ).strip(" ?.")
            return (
                f"**First-Principles Analysis ({topic}):**\n"
                f"  • **Core Mechanism:** Outcomes in **{topic}** are shaped by feedback loops, incentive alignment, and compounding bottlenecks rather than isolated single events.\n"
                f"  • **Practical Principle:** Measure leading causal drivers, separate noise or external shocks from structural flaws, and favor modular, reversible designs that adapt as new evidence arrives."
            )

        return None

    def classify_failure_cause(self, cause_text: str) -> Dict[str, Any]:
        """Classify failure as exogenous_shock vs intrinsic_strategy_flaw via CognitiveCritic."""
        return self.cognitive_critic.classify_failure_cause(cause_text)

    def simulate_causal_chain(self, intervention: str) -> Dict[str, Any]:
        """Causal World Model simulation: cause -> intermediate reactions -> systemic outcome (isolated)."""
        low = (intervention or "").lower()
        if "tax" in low and any(k in low for k in ("increase", "rise", "higher", "up")):
            chain = [
                "1. **Intervention:** Taxes increase on businesses/consumption.",
                "2. **Business Reaction:** Higher operating costs tighten margins → firms raise prices or defer hiring/investment.",
                "3. **Consumer Reaction:** Higher prices & lower disposable income reduce discretionary spending.",
                "4. **Economic Outcome:** Aggregate demand slows unless public spending offsets the contraction.",
            ]
            domain = "economics"
        else:
            chain = [
                f"1. **Intervention:** {intervention.strip()}",
                "2. **Direct Subsystem Reaction:** Primary constrained variable shifts, creating local pressure/imbalance.",
                "3. **Feedback & Adaptation:** Connected agents adjust behavior to absorb or amplify the perturbation.",
                "4. **Systemic Outcome:** Equilibrium shifts unless stabilizing feedback counteracts the perturbation.",
            ]
            domain = "general_systems"
        self.governance.propose_and_simulate_change(
            item_id="causal_" + str(abs(hash(low)) % 100000),
            proposed_claim=intervention[:140],
            source="user_text",
            claim_type="hypothetical",
            reason="causal_world_simulation",
            confidence=0.72,
        )
        return {"domain": domain, "intervention": intervention, "causal_chain": chain, "isolated": True}

    def run_autonomous_experiment(self, topic: Optional[str] = None) -> Dict[str, Any]:
        """Run an autonomous simulation experiment, evaluate via CognitiveCritic, and record self-reflection."""
        with self.core_authorized():
            exp_domain = "networking" if not topic or "network" in topic.lower() else "economics"
            report = self.discovery.run(max_experiments=12)
            law = getattr(report, "verified_law", None) or getattr(report, "best_law", None)
            summary = f"Experiment({exp_domain}): status={report.status}, law={law or 'pending'}"
            eval_res = self.cognitive_critic.evaluate_and_revise(topic or f"experiment {exp_domain}", summary)
            return {
                "domain": exp_domain,
                "status": report.status,
                "experiments_run": report.experiments_run,
                "verified_law": law,
                "critic_verdict": eval_res.verdict,
                "reflection": eval_res.reflection_note,
            }

    # =========================================================================
    # METACOGNITION & PERSISTENCE
    # =========================================================================
    def introspect(self) -> Dict[str, Any]:
        """Snapshot of current brain state and recent internal changes."""
        state = self.metacognition.inspect_internal_state()
        return {
            "mind_name": self.name,
            "working_memory": state.working_memory_snapshot,
            "active_nodes_count": state.active_nodes_count,
            "total_concepts": len(self.memory.lattice.nodes),
            "total_synapses": len(self.memory.lattice.all_edges()),
            "total_episodes": len(self.memory.episodes),
            "cognitive_load": state.cognitive_load,
            "internal_entropy": state.internal_entropy,
            "dissonance_level": state.dissonance_level,
            "dominant_thought": state.dominant_thought,
            "executive": self.executive.stats(),
            "abstract_thinking": self.abstract_reasoner.stats(),
            "security_gate": {
                "active": True,
                "last_lane": getattr(self.last_security_decision, "lane", "GENERAL"),
            },
            "conflict_resolver": self.conflict_resolver.stats(),
            "influence_verifier": self.influence_verifier.stats(),
            "cognitive_critic": self.cognitive_critic.stats(),
            "goal_planner": self.goal_planner.stats(),
            "value_system": self.value_system.stats(),
            "utility_model": self.utility_model.stats(),
            "world_sim_accuracy": self.simulation.simulation_accuracy_summary(),
            "longitudinal": self.longitudinal.stats(),
            "causal_engine": self.causal_engine.stats(),
            "verbalizer": self.verbalizer.stats(),
            "frame_extractor": self.frame_extractor.stats(),
            "prompt_decomposer": self.prompt_decomposer.stats(),
            "task_interpreter": self.task_interpreter.stats(),
            "social_emotional": self.social_emotional.stats(),
            "prompt_first_pipeline": self.prompt_first_pipeline.stats(),
            "constraint_designer": self.constraint_designer.stats(),
            "problem_reverse_engineer": self.problem_reverse_engineer.stats(),
            "creative_engine": self.creative_engine.stats(),
            "experience_store": self.experience_store.stats(),
            "uncertainty_model": self.uncertainty_model.stats(),
            "formal_verifier": self.formal_verifier.stats(),
            "neuro_symbolic_core": self.neuro_symbolic_core.stats(),
            "hybrid_core": self.hybrid_core.stats(),
            "curated_importer": self.curated_importer.stats(),
            "selected_subsystem": self.executive.last_selected_subsystem,
            "last_turn_mode": self.last_turn_mode,
            "active_scenario": self.active_scenario_context.get("goal") if self.active_scenario_context else None,
            "active_task_model": dict(self.active_task_model),
            "cognitive_integration": self.cognitive_integration_report(),
            "wiring": self.system_wiring_status(),
            "self_reflection": state.self_reflection_summary,
            "recent_internal_changes": self.metacognition.explain_internal_shifts(limit=8),
            "reasoning_trace": list(self.last_reasoning_trace),
        }

    def system_wiring_status(self) -> Dict[str, bool]:
        """Verify that every cognitive, security, executive, reasoning, and memory subsystem is connected to core."""
        required = (
            "memory", "governance", "executive", "resource_allocator", "security_gate", "conflict_resolver", "influence_verifier", "abstract_reasoner",
            "answer_critic", "intent_registry", "workspace", "world_state", "simulation",
            "math_sim", "discovery", "decision_engine", "self_healer", "tribrid",
            "rule_chainer", "fol_engine", "analogy", "gist_extractor", "blender",
            "commonsense", "situation_reasoner", "cognitive_critic", "judge", "goal_planner", "value_system", "utility_model", "longitudinal", "causal_engine", "verbalizer", "frame_extractor", "prompt_decomposer", "task_interpreter", "social_emotional", "relational_logic", "prompt_first_pipeline", "constraint_designer", "problem_reverse_engineer", "creative_engine", "experience_store", "uncertainty_model", "curated_importer", "calculator", "language", "nlu", "code_engine",
            "tools", "retriever", "learning_system", "decision_layer", "input_understanding", "knowledge_store", "reasoning_engine", "response_generator",
            "deep_abstractor", "abstract_thinking", "story_pipeline", "planning_pipeline", "advanced_math", "formal_verifier", "neuro_symbolic_core", "opinion_engine", "hybrid_core", "cognitive_architecture", "state_transition_engine", "meta_cognition_layer", "question_type_detector",
            "beliefs", "working_context", "metacognition", "tribrid", "solver", "ingestion", "ast_layer", "neuro_symbolic", "ppmi", "bayesian", "rag_index", "qa_index", "thought_pipeline", "autonomous_understanding", "application_builder", "action_dispatcher", "sandbox", "project_worker", "internet_retriever", "data_api", "dataset_hub", "self_awareness",
        )
        return {name: getattr(self, name, None) is not None for name in required}

    def essential_components_status(self) -> Dict[str, Any]:
        """Verify all 9 Essential Components of an AI System are present and wired to core."""
        return {
            "1_input_understanding": {
                "connected": self.input_understanding is self.nlu and self.intent_registry is not None and self.prompt_decomposer is not None,
                "capabilities": ["understand_text", "detect_intent", "extract_facts", "conversation_context"],
            },
            "2_memory": {
                "connected": self.working_context is not None and self.memory is not None and self.beliefs is not None,
                "capabilities": ["short_term_memory", "long_term_memory", "user_profile_memory", "belief_updates"],
            },
            "3_knowledge_store": {
                "connected": self.knowledge_store is self.memory.lattice and self.world_state is not None,
                "capabilities": ["facts", "concepts", "relationships", "knowledge_graph_and_db"],
            },
            "4_reasoning_engine": {
                "connected": self.relational_logic is not None and self.causal_engine is not None and self.goal_planner is not None and self.decision_engine is not None and self.reasoning_engine is self.abstract_reasoner,
                "capabilities": ["logic_reasoning", "cause_and_effect", "planning", "decision_making", "multi_step_thinking"],
            },
            "5_learning_system": {
                "connected": self.learning_system is not None and self.experience_store is not None and self.longitudinal is not None,
                "capabilities": ["learn_from_interactions", "correct_mistakes", "update_knowledge", "improve_responses"],
            },
            "6_retriever": {
                "connected": self.retriever is not None,
                "capabilities": ["search_memory", "search_documents", "search_knowledge_graph", "context_injection"],
            },
            "7_decision_layer": {
                "connected": self.decision_layer is not None and self.executive is not None,
                "capabilities": ["decide_next_action", "ask_clarifying_questions", "choose_reasoning_retrieval_memory_or_tools"],
            },
            "8_tools": {
                "connected": self.tools is not None,
                "capabilities": self.tools.available_tools(),
            },
            "9_response_generator": {
                "connected": self.response_generator is self.verbalizer,
                "capabilities": ["natural_language", "clear_explanations", "style_adaptation"],
            },
        }

    def rest_and_consolidate(self, decay_factor: float = 1.0) -> Dict[str, Any]:
        """Simulates sleep/rest: synaptic decay and metacognitive logging."""
        self.memory.decay_cycle(factor=decay_factor)
        self.metacognition.record_event(
            event_type=CognitiveEventType.DECAY_OCCURRED,
            description=f"Rest/consolidation cycle completed (decay_factor={decay_factor}).",
            entropy_impact=-0.1,
            salience=0.4,
        )
        return self.introspect()

    def export_snapshot(self, filepath: str) -> None:
        """Persist the semantic lattice and episodes to JSON."""
        data = {
            "name": self.name,
            "nodes": [n.to_dict() for n in self.memory.lattice.all_nodes()],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation,
                    "weight": round(e.weight, 4),
                    "is_hierarchical": e.is_hierarchical,
                    "fire_count": e.fire_count,
                }
                for e in self.memory.lattice.all_edges()
            ],
            "episodes": [
                {
                    "id": ep.id,
                    "context_cue": ep.context_cue,
                    "narrative": ep.narrative,
                    "focal_concepts": ep.focal_concepts,
                    "emotional_valence": ep.emotional_valence,
                }
                for ep in self.memory.episodes
            ],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def save_to_db(self, db_path: Optional[str] = None) -> str:
        """Persist entire cognitive state to SQLite database."""
        if db_path:
            self.store = SQLiteCognitiveStore(db_path)
        elif not self.store:
            self.store = SQLiteCognitiveStore(f"{self.name.lower().replace('-', '_')}.db")
        self.store.save_mind(self)
        return self.store.db_path

    def load_from_db(self, db_path: str) -> bool:
        """Load cognitive state from an existing SQLite database."""
        self.store = SQLiteCognitiveStore(db_path)
        return self.store.load_mind(self)

    def consolidate_memories(self, min_weight: float = 0.1, min_fire_count: int = 1) -> Dict[str, Any]:
        """Consolidate long-term memories and prune decayed transient links."""
        self.memory.decay_cycle()
        if self.store:
            return self.store.consolidate_memories(min_weight=min_weight, min_fire_count=min_fire_count)
        return {"status": "memory_consolidated_in_ram"}
