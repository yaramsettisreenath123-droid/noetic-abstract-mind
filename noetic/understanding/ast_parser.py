"""
Abstract Syntax Tree (AST) & Code Understanding Layer.

Parses programming code into abstract conceptual representations:
- Maps Classes, Functions, and Control Flow into Tree & Graph nodes
- Discovers algorithmic paradigms and maps them to Universal Archetypes
  (e.g., Recursion <-> Fractal Flow, Try-Except <-> Boundary Defense,
   Loops <-> Evolutionary / Feedback Cascades)
- Synthesizes non-linear analogies between software structures and nature
"""

import ast
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set
from ..memory.models import AbstractionLevel, ConceptNode
from ..metacognition.state_events import CognitiveEventType

if TYPE_CHECKING:
    from ..core import NoeticMind


@dataclass
class ASTIngestionReport:
    module_name: str
    classes_extracted: List[str]
    functions_extracted: List[str]
    call_graph_edges: List[Dict[str, str]]
    algorithmic_archetypes: List[str]
    analogous_natural_systems: List[str]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module_name": self.module_name,
            "classes_count": len(self.classes_extracted),
            "functions_count": len(self.functions_extracted),
            "call_edges_count": len(self.call_graph_edges),
            "classes": self.classes_extracted,
            "functions": self.functions_extracted,
            "archetypes": self.algorithmic_archetypes,
            "natural_analogies": self.analogous_natural_systems,
            "summary": self.summary,
        }


class ASTUnderstandingLayer:
    def __init__(self, mind: "NoeticMind"):
        self.mind = mind

    def parse_source_code(
        self,
        source_code: str,
        module_name: str = "custom_module",
        domain: str = "software_architecture",
    ) -> ASTIngestionReport:
        """
        Parses raw code through Python AST, constructs semantic concept nodes,
        maps call graphs, and discovers analogies with natural/biological systems.
        """
        if not self.mind.permissions.allow_learning:
            return ASTIngestionReport(
                module_name=module_name,
                classes_extracted=[],
                functions_extracted=[],
                call_graph_edges=[],
                algorithmic_archetypes=[],
                analogous_natural_systems=[],
                summary="Learning is disabled by the current permissions; code was not added to memory.",
            )

        try:
            tree = ast.parse(source_code)
        except SyntaxError as e:
            # Fallback to pseudo-code line parser if not strict Python
            return self._parse_pseudocode(source_code, module_name, domain)

        classes_found = []
        funcs_found = []
        call_edges = []
        has_recursion = False
        has_loop = False
        has_exception_handling = False

        # 1. Module Root Concept
        mod_id = f"ast_mod_{module_name.lower().replace('.', '_')}"
        self.mind.perceive_concept(
            concept_id=mod_id,
            label=f"Module: {module_name}",
            domain=domain,
            level=AbstractionLevel.SCHEMA,
            properties={"code_module": module_name},
            focus=False,
        )

        # 2. Walk AST
        current_scope = mod_id
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While)):
                has_loop = True
            elif isinstance(node, (ast.Try, ast.ExceptHandler)):
                has_exception_handling = True

        for item in tree.body:
            if isinstance(item, ast.ClassDef):
                cls_id = f"ast_cls_{module_name}_{item.name.lower()}"
                classes_found.append(item.name)

                # Find base classes for inheritance
                base_names = [b.id for b in item.bases if isinstance(b, ast.Name)]

                cls_node = self.mind.perceive_concept(
                    concept_id=cls_id,
                    label=f"Class: {item.name}",
                    domain=domain,
                    level=AbstractionLevel.CATEGORICAL,
                    properties={"base_classes": base_names, "methods_count": len([m for m in item.body if isinstance(m, ast.FunctionDef)])},
                    structural_roles={"archetype_schema": "object_oriented_blueprint"},
                    focus=False,
                )
                self.mind.link(cls_id, mod_id, "part_of", weight=0.9, is_hierarchical=True)

                # Methods in class
                for sub in item.body:
                    if isinstance(sub, ast.FunctionDef):
                        meth_id = f"ast_meth_{item.name}_{sub.name.lower()}"
                        funcs_found.append(f"{item.name}.{sub.name}")
                        is_rec = False
                        for call_node in ast.walk(sub):
                            if isinstance(call_node, ast.Call):
                                # check self.method() or method()
                                if isinstance(call_node.func, ast.Attribute) and call_node.func.attr == sub.name:
                                    is_rec = True
                                elif isinstance(call_node.func, ast.Name) and call_node.func.id == sub.name:
                                    is_rec = True
                        if is_rec:
                            has_recursion = True

                        self.mind.perceive_concept(
                            concept_id=meth_id,
                            label=f"Method: {item.name}.{sub.name}",
                            domain=domain,
                            level=AbstractionLevel.SENSORY,
                            properties={"args": [a.arg for a in sub.args.args], "is_recursive": is_rec},
                            structural_roles={"effector": "computational_action"},
                            focus=False,
                        )
                        self.mind.link(meth_id, cls_id, "part_of", weight=0.9, is_hierarchical=True)

            elif isinstance(item, ast.FunctionDef):
                fn_id = f"ast_fn_{module_name}_{item.name.lower()}"
                funcs_found.append(item.name)

                # Check for recursion
                is_rec = False
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == item.name:
                        is_rec = True
                if is_rec:
                    has_recursion = True

                self.mind.perceive_concept(
                    concept_id=fn_id,
                    label=f"Function: {item.name}",
                    domain=domain,
                    level=AbstractionLevel.SENSORY,
                    properties={"args": [a.arg for a in item.args.args], "is_recursive": is_rec},
                    structural_roles={"effector": "computational_action"},
                    focus=False,
                )
                self.mind.link(fn_id, mod_id, "part_of", weight=0.9, is_hierarchical=True)

        # Helper for safe linking
        def _safe_link(src: str, tgt: str, rel: str, weight: float = 0.85, is_hierarchical: bool = False):
            if src in self.mind.memory.lattice.nodes and tgt in self.mind.memory.lattice.nodes:
                self.mind.link(src, tgt, rel, weight=weight, is_hierarchical=is_hierarchical)

        # 3. Map Algorithmic Paradigms to Universal Archetypes
        archetypes_linked = []
        natural_analogies = []

        if has_recursion:
            archetypes_linked.append("Branching Resource Distribution Network (Fractal Recursion)")
            natural_analogies.append("Arterial vascular bifurcations & river tributaries")
            _safe_link(mod_id, "arch_flow_network", "is_a", weight=0.92, is_hierarchical=True)
            _safe_link(mod_id, "anat_vascular_tree", "analogous_to", weight=0.88)

        if has_exception_handling:
            archetypes_linked.append("Adaptive Boundary Defense System (Fault Isolation)")
            natural_analogies.append("Immune sentinel surveillance & cellular apoptosis")
            _safe_link(mod_id, "arch_boundary_defense", "is_a", weight=0.92, is_hierarchical=True)
            _safe_link(mod_id, "bio_immune_system", "analogous_to", weight=0.89)

        if has_loop:
            archetypes_linked.append("Runaway Feedback & Equilibrium Regulation")
            natural_analogies.append("Autonomic vagal damping & circadian pacing")
            _safe_link(mod_id, "arch_feedback_cascade", "is_a", weight=0.88, is_hierarchical=True)

        if not archetypes_linked:
            archetypes_linked.append("General Algorithmic Transformation Mesh")
            _safe_link(mod_id, "arch_flow_network", "is_a", weight=0.85, is_hierarchical=True)

        # Log to Metacognition
        self.mind.metacognition.record_event(
            event_type=CognitiveEventType.CONCEPT_STORED,
            description=f"Parsed AST for '{module_name}': {len(classes_found)} classes, {len(funcs_found)} functions.",
            details={"classes": classes_found, "functions": funcs_found, "archetypes": archetypes_linked},
            entropy_impact=-0.1,
            salience=0.8,
        )

        summary = (
            f"Code understanding complete for '{module_name}': extracted {len(classes_found)} classes, "
            f"{len(funcs_found)} functions. Algorithmic patterns mapped to {archetypes_linked}."
        )

        return ASTIngestionReport(
            module_name=module_name,
            classes_extracted=classes_found,
            functions_extracted=funcs_found,
            call_graph_edges=call_edges,
            algorithmic_archetypes=archetypes_linked,
            analogous_natural_systems=natural_analogies,
            summary=summary,
        )

    def _parse_pseudocode(self, text: str, name: str, domain: str) -> ASTIngestionReport:
        """Fallback regex parser for pseudocode or non-python code."""
        fn_matches = re.findall(r"\b(?:def|function|fn|void|int|func)\s+([a-zA-Z_][a-zA-Z0-9_]*)", text)
        cls_matches = re.findall(r"\b(?:class|struct|interface|type)\s+([a-zA-Z_][a-zA-Z0-9_]*)", text)

        mod_id = f"ast_pseudo_{name.lower().replace('.', '_')}"
        self.mind.perceive_concept(
            mod_id, f"Pseudocode: {name}", domain=domain, level=AbstractionLevel.SCHEMA,
            properties={"raw_code": text[:200]}, focus=False,
        )
        self.mind.link(mod_id, "arch_flow_network", "is_a", weight=0.85, is_hierarchical=True)

        return ASTIngestionReport(
            module_name=name,
            classes_extracted=cls_matches,
            functions_extracted=fn_matches,
            call_graph_edges=[],
            algorithmic_archetypes=["Branching Flow Computation"],
            analogous_natural_systems=["Distributed neural routing"],
            summary=f"Parsed pseudocode '{name}': {len(cls_matches)} classes, {len(fn_matches)} functions.",
        )
