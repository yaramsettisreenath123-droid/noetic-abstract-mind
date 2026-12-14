"""Unified Learning System for NoeticMind (Interactions, Corrections, Knowledge Updates, Adaptation)."""

from __future__ import annotations

from typing import Any, Dict, Optional


class LearningSystem:
    """Coordinates interaction learning, mistake correction, knowledge updates, and response improvement."""

    def __init__(self, mind: Any = None) -> None:
        self.mind = mind
        self.interactions_learned: int = 0
        self.corrections_applied: int = 0
        self.knowledge_updates: int = 0

    def learn_from_interaction(
        self,
        user_text: str,
        reply: str,
        *,
        source: str = "core",
        confidence: float = 0.75,
        success: bool = True,
    ) -> Dict[str, Any]:
        self.interactions_learned += 1
        exp = getattr(self.mind, "experience_store", None)
        if exp is not None and hasattr(exp, "record"):
            try:
                exp.record(
                    domain="interaction",
                    task_type=source,
                    prompt=(user_text or "")[:240],
                    outcome_summary=(reply or "")[:240],
                    strategy=source,
                    success=success,
                    confidence=confidence,
                )
            except Exception:
                pass
        return {"interactions_learned": self.interactions_learned, "success": success}

    def correct_mistake(self, correction_text: str) -> Dict[str, Any]:
        self.corrections_applied += 1
        applied = False
        if self.mind is not None and hasattr(self.mind, "_ingest_structured_fact_sentence"):
            applied = bool(self.mind._ingest_structured_fact_sentence(correction_text))
        ws = getattr(self.mind, "world_state", None)
        if ws is not None and hasattr(ws, "record_claim"):
            try:
                ws.record_claim(correction_text, epistemic_type="FACT", source="user_correction", confidence=0.95)
                applied = True
            except Exception:
                pass
        return {"ok": True, "applied": applied, "corrections_applied": self.corrections_applied}

    def update_knowledge(self, subject: str, predicate: str, obj: str, confidence: float = 0.90) -> Dict[str, Any]:
        self.knowledge_updates += 1
        beliefs = getattr(self.mind, "beliefs", None)
        if beliefs is not None:
            beliefs.assert_belief(
                subject,
                predicate,
                obj,
                confidence=confidence,
                source="learning_system",
                functional=True,
                evidence_kind="statement",
                note=f"{subject} {predicate.replace('_', ' ')} {obj}",
            )
        return {"ok": True, "knowledge_updates": self.knowledge_updates}

    def improve_responses(self, style: str) -> Dict[str, Any]:
        clean = (style or "balanced").strip().lower()
        lang = getattr(self.mind, "language", None)
        if lang is not None and hasattr(lang, "dialogue_state"):
            lang.dialogue_state["user_style"] = clean
        return {"ok": True, "user_style": clean}

    def stats(self) -> Dict[str, Any]:
        return {
            "interactions_learned": self.interactions_learned,
            "corrections_applied": self.corrections_applied,
            "knowledge_updates": self.knowledge_updates,
        }
