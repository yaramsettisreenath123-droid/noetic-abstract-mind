"""
Noetic Abstract Mind
====================
A cognitive architecture implementing brain-like associative memory,
metacognitive internal state introspection, tree & graph dual-representation,
a tribrid reasoning core (Abductive, Inductive, Deductive),
and non-linear abstract thinking / analogy mapping.
"""

from .core import NoeticMind
from .memory.models import AbstractionLevel, ConceptNode, SynapticEdge, Episode
from .storage.persistence import SQLiteCognitiveStore
from .problem_solver.solver import LateralProblemSolver, LateralSolution
from .ingestion.reader import CognitiveIngestionEngine, IngestionResult
from .ingestion.dataset_hub import DataPermissions, DatasetIngestionSummary
from .startup import StartupReport, StartupService

__version__ = "0.4.0"
__all__ = [
    "NoeticMind",
    "AbstractionLevel",
    "ConceptNode",
    "SynapticEdge",
    "Episode",
    "SQLiteCognitiveStore",
    "LateralProblemSolver",
    "LateralSolution",
    "CognitiveIngestionEngine",
    "IngestionResult",
    "DataPermissions",
    "DatasetIngestionSummary",
    "StartupReport",
    "StartupService",
]
