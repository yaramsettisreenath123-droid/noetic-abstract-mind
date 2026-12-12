"""Cognitive regression tests: goals, beliefs, critic override, and shared context.

These are behavioural tests for coherence across turns rather than unit tests of
a single module.  They run on a fresh (non-preloaded) mind so they stay fast.
"""

import os
import tempfile
import unittest

from noetic import NoeticMind
from noetic.beliefs import BeliefStore


class TestBeliefSystem(unittest.TestCase):
    def test_revision_tracks_confidence_evidence_and_history(self):
        store = BeliefStore()
        store.assert_belief("python", "created_by", "ada lovelace", 0.9, "user_statement")
        store.assert_belief(
            "python", "created_by", "guido van rossum", 0.95, "user_correction",
            functional=True, note="explicit correction",
        )
        self.assertEqual(store.answer("python", "created_by"), "guido van rossum")
        history = store.history("python", "created_by")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].status, "superseded")
        self.assertEqual(history[1].status, "active")
        self.assertGreaterEqual(len(history[1].evidence), 1)
        self.assertTrue(store.contradictions())

    def test_lower_confidence_statement_does_not_override_correction(self):
        store = BeliefStore()
        store.assert_belief("planet", "is_a", "rocky world", 0.95, "user_correction", functional=True)
        store.assert_belief("planet", "is_a", "gas giant", 0.5, "user_statement", functional=True)
        self.assertEqual(store.answer("planet", "is_a"), "rocky world")

    def test_revision_chain_resolves_to_terminal_value(self):
        store = BeliefStore()
        store.assert_belief("python", "created_by", "ada lovelace", 0.9, "user_statement", functional=True)
        store.assert_belief("python", "created_by", "guido van rossum", 0.95, "user_correction", functional=True)
        store.assert_belief("python", "created_by", "python software foundation", 0.97, "user_correction", functional=True)
        pairs = store.supersessions()
        self.assertTrue(pairs)
        self.assertTrue(all(current.object == "python software foundation" for _, current in pairs))


class TestCorrectionHandling(unittest.TestCase):
    def test_creation_correction_updates_belief_and_answer(self):
        mind = NoeticMind()
        mind.converse("remember that Ada Lovelace invented Python")
        reply = mind.converse("Actually, Guido van Rossum created Python. Who created Python?")
        self.assertIn("guido", reply.lower())
        self.assertNotIn("ada", reply.lower())
        self.assertEqual(mind.recall_belief("python", "created_by"), "guido van rossum")
        revisions = mind.beliefs.contradictions()
        self.assertTrue(revisions)
        self.assertEqual(revisions[-1]["previous"], "ada lovelace")
        self.assertEqual(revisions[-1]["current"], "guido van rossum")

    def test_category_and_location_corrections_update_beliefs(self):
        mind = NoeticMind()
        cats = mind.converse("Cats are reptiles. Actually, cats are mammals. What are cats?")
        self.assertIn("mammals", cats.lower())
        self.assertNotIn("reptiles", cats.lower())
        self.assertEqual(mind.recall_belief("cat", "is_a"), "mammals")

        moved = mind.converse("John lives in Delhi. Actually, John moved to Mumbai. Where does John live?")
        self.assertIn("mumbai", moved.lower())
        self.assertEqual(mind.recall_belief("john", "located_in"), "mumbai")

    def test_critic_overrides_answer_that_uses_superseded_value(self):
        mind = NoeticMind()
        mind.remember_belief("python", "created_by", "ada lovelace", 0.9, "user_statement", functional=True)
        mind.remember_belief("python", "created_by", "guido van rossum", 0.95, "user_correction", functional=True)

        evaluation = mind.cognitive_critic.evaluate_and_revise(
            "Who created Python?", "Ada Lovelace invented Python."
        )
        self.assertEqual(evaluation.verdict, "REVISED")
        self.assertIsNotNone(evaluation.revised_answer)
        self.assertIn("Guido", evaluation.revised_answer)
        self.assertNotIn("Ada", evaluation.revised_answer)
        self.assertTrue(evaluation.contradictions)

        verification = mind.executive.verify_response(
            "Who created Python?", "Ada Lovelace invented Python."
        )
        self.assertFalse(verification.ok)
        self.assertIn("Guido", verification.corrected_reply)


class TestExecutiveGoals(unittest.TestCase):
    def test_goal_persists_and_followups_become_subgoals(self):
        mind = NoeticMind()
        mind.converse("plan a budget app")
        for followup in ("add categories", "add monthly reports", "fix the total bug", "export data"):
            mind.converse(followup)
        goal = mind.executive.active_goal
        self.assertIsNotNone(goal)
        self.assertIn("budget", goal.title.lower())
        self.assertGreaterEqual(len(goal.subgoals), 4)
        self.assertEqual(mind.working_context.current_goal, goal.title)

    def test_task_switch_pauses_previous_goal_and_keeps_history(self):
        mind = NoeticMind()
        mind.converse("plan a budget app")
        mind.converse("plan a weather app")
        titles = [(g.title, g.status) for g in mind.executive.goals]
        self.assertEqual(titles[0][1], "paused")
        self.assertEqual(titles[1][1], "active")
        self.assertIn("weather", mind.executive.current_goal_title().lower())

    def test_question_never_becomes_a_goal(self):
        mind = NoeticMind()
        mind.converse("Who created Python?")
        self.assertIsNone(mind.executive.current_goal_title())

    def test_goal_and_belief_persist_across_context_reload(self):
        mind = NoeticMind()
        mind.converse("plan a budget app")
        mind.converse("Actually, Guido van Rossum created Python.")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "context.json")
            mind.save_active_context(path)
            restored = NoeticMind()
            self.assertTrue(restored.load_active_context(path))
            self.assertIn("budget", (restored.executive.current_goal_title() or "").lower())
            self.assertEqual(restored.recall_belief("python", "created_by"), "guido van rossum")
            self.assertGreaterEqual(restored.working_context.turn_index, 1)


class TestCoherence(unittest.TestCase):
    def test_shared_working_context_records_the_turn(self):
        mind = NoeticMind()
        mind.converse("remember that solar wind causes auroras")
        snapshot = mind.working_context_summary()
        self.assertGreaterEqual(snapshot["turn_index"], 1)
        self.assertTrue(snapshot["recent_decisions"])
        self.assertTrue(any(d["module"] == "executive" for d in snapshot["recent_decisions"]))
        self.assertIs(mind.language.dialogue_state, mind.working_context.dialogue_state)
        self.assertIsNotNone(mind.working_context.response_candidate)
        self.assertEqual(
            mind.working_context.selected_response_source,
            mind.working_context.response_candidate.source,
        )

    def test_working_context_collects_claims_and_design_constraints(self):
        mind = NoeticMind()
        mind.converse("Dogs can fly.")
        self.assertEqual(mind.working_context.facts[-1]["subject"], "dog")
        self.assertEqual(mind.working_context.facts[-1]["object"], "yes")

        mind.converse(
            "Plan a community event.\n\n"
            "Constraints:\n- Budget: $5000\n- 100 attendees\n- Indoor venue"
        )
        self.assertEqual(
            mind.working_context.constraints,
            ["Budget: $5000", "100 attendees", "Indoor venue"],
        )

    def test_multi_step_deduction_and_plan_execution(self):
        mind = NoeticMind()
        deduction = mind.converse("All birds can fly. A sparrow is a bird. Can a sparrow fly?")
        self.assertIn("yes", deduction.lower())
        self.assertIn("bird", deduction.lower())

        plan = mind.create_long_term_goal("Learn biology")
        self.assertIn("subgoals", plan)
        first_progress = plan["progress_pct"]
        advanced = mind.advance_long_term_goal("Learn biology")
        self.assertGreater(advanced["progress_pct"], first_progress)

    def test_analogy_transfer_uses_shared_functional_role(self):
        mind = NoeticMind()
        reply = mind.converse(
            "Memory stores information. Library stores books. How are they similar?"
        )
        self.assertIn("memory", reply.lower())
        self.assertIn("library", reply.lower())
        self.assertIn("stores", reply.lower())


if __name__ == "__main__":
    unittest.main()
