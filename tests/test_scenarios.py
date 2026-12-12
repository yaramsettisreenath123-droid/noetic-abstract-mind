"""End-to-end scenario tests for multi-turn coherence.

These complement the unit-style tests: they assert that a whole conversation
keeps its requirements, evaluates new features against them, and reports the
conflict a human would expect.
"""

import unittest

from noetic import NoeticMind
from benchmarks.fitness_app import _run_block, _run_separate, _score


class TestFitnessAppScenario(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.separate_mind = NoeticMind.create_preloaded(name="FitnessScenarioSeparate")
        cls.separate_log = _run_separate(cls.separate_mind)
        cls.separate_result = _score(cls.separate_log, cls.separate_mind)

        cls.block_mind = NoeticMind.create_preloaded(name="FitnessScenarioBlock")
        cls.block_log = _run_block(cls.block_mind)
        cls.block_result = _score(cls.block_log, cls.block_mind)

    def test_requirement_tracking_and_violation_review(self):
        self.assertEqual(
            self.separate_result["raw_score"],
            self.separate_result["raw_total"],
            [c for c in self.separate_result["checks"] if not c["passed"]],
        )
        self.assertTrue(self.separate_result["hard_gates_passed"])

        review = self.separate_log[-1]["noetic"].lower()
        self.assertIn("social sharing", review)
        self.assertIn("offline", review)
        self.assertIn("violat", review)
        self.assertNotIn("all tracked features satisfy", review)

    def test_single_pasted_block_is_decomposed_in_order(self):
        self.assertEqual(self.block_result["raw_score"], self.block_result["raw_total"])
        reply = self.block_log[0]["noetic"].lower()
        self.assertIn("design brief", reply)
        self.assertIn("feature suggestions", reply)
        self.assertIn("calorie tracking", reply)
        self.assertIn("social sharing", reply)
        self.assertIn("violat", reply)
        self.assertLess(reply.index("design brief"), reply.index("feature suggestions"))
        self.assertLess(reply.index("feature suggestions"), reply.index("design review"))

    def test_design_state_persists(self):
        design = self.separate_mind.working_context.snapshot().get("design") or {}
        self.assertEqual(len(design.get("requirements") or []), 3)
        names = [f["name"].lower() for f in design.get("features") or []]
        self.assertIn("calorie tracking", names)
        self.assertIn("social sharing", names)


class TestDesignSessionDomains(unittest.TestCase):
    def test_coffee_shop_reuses_budget_capacity_and_outdoor_requirements(self):
        mind = NoeticMind.create_preloaded(name="CoffeeScenario")
        reply = mind.converse(
            "Task: Design a coffee shop.\n\n"
            "Requirements:\n- Under $50,000\n- Seats 20 people\n- Has outdoor seating\n\n"
            "Remember these requirements.\n\n"
            "Now suggest furniture.\n\n"
            "Now suggest lighting.\n\n"
            "Now suggest menu items.\n\n"
            "Now review the final design. Did it satisfy all original requirements?"
        )
        low = reply.lower()
        for phrase in ("coffee shop", "furniture plan", "lighting plan", "menu plan", "verdict"):
            self.assertIn(phrase, low)
        self.assertNotIn("zero-capex", low)
        self.assertIn("outdoor", low)
        self.assertIn("budget", low)
        self.assertIn("requirement status", low)
        self.assertIn("seats 20 people**: satisfied", low)
        design = mind.working_context.snapshot().get("design") or {}
        self.assertEqual(len(design.get("requirements") or []), 3)
        self.assertGreaterEqual(len(design.get("features") or []), 3)

    def test_creative_design_without_requirements_is_left_alone(self):
        mind = NoeticMind()
        reply = mind.converse("Design a futuristic bicycle.")
        self.assertNotIn("design brief", reply.lower())
        self.assertIsNone(mind.working_context.snapshot().get("design"))

    def test_event_constraints_updates_and_review_bypass_generic_planner(self):
        mind = NoeticMind.create_preloaded(name="CommunityEventScenario")
        reply = mind.converse(
            "Plan a community event.\n\n"
            "Constraints:\n"
            "- Budget: $5000\n"
            "- 100 attendees\n"
            "- Indoor venue\n\n"
            "Remember these constraints.\n\n"
            "Now add live music.\n"
            "Now add free food.\n"
            "Now increase attendance to 300.\n"
            "Now review the plan and identify every constraint conflict."
        )
        low = reply.lower()
        self.assertIn("design brief: community event", low)
        self.assertIn("live music", low)
        self.assertIn("free food", low)
        self.assertIn("attendance changed to 300", low)
        self.assertIn("100 attendees", low)
        self.assertIn("violat", low)
        self.assertNotIn("constraint-based reasoning synthesis", low)

    def test_project_brief_records_revisions_instead_of_generic_phases(self):
        mind = NoeticMind.create_preloaded(name="ProjectAtlasScenario")
        reply = mind.converse(
            "Remember this:\n\n"
            "Project Atlas\n"
            "Budget: $100,000\n"
            "Deadline: June\n"
            "Team: 5 developers\n\n"
            "Now:\n\n"
            "1. Create a project plan.\n"
            "2. Reduce budget to $70,000.\n"
            "3. Add 2 more developers.\n"
            "4. Delay deadline by 2 months.\n"
            "5. Review the plan.\n"
            "6. Explain every change you made and why."
        )
        low = reply.lower()
        self.assertIn("project plan: project atlas", low)
        self.assertIn("$100,000", reply)
        self.assertIn("$70,000", reply)
        self.assertIn("7 developers", low)
        self.assertIn("2 months", low)
        self.assertIn("recorded changes", low)
        self.assertNotIn("realistic plan for reach your target milestone", low)


class TestImperativeBeliefHygiene(unittest.TestCase):
    def test_review_instruction_does_not_create_a_creation_fact(self):
        mind = NoeticMind()
        mind.converse(
            "Now review the design and identify which features violate the original requirements. Why?"
        )
        self.assertIsNone(
            mind.recall_belief(
                "and identify which features violate the original requirements", "created_by"
            )
        )
        self.assertEqual(mind.beliefs.summary()["active"], 0)

    def test_past_tense_creation_fact_still_records(self):
        mind = NoeticMind()
        mind.converse("remember that Ada Lovelace invented Python")
        self.assertEqual(mind.recall_belief("python", "created_by"), "ada lovelace")


class TestWorldStateConversationRouting(unittest.TestCase):
    def test_world_state_commands_use_the_world_model(self):
        mind = NoeticMind()

        world_state = mind.converse("show world state")
        self.assertIn("Continuous World State Model", world_state)

        recorded = mind.converse("Remember that Hyderabad is experiencing heavy rain.")
        self.assertIn("hyderabad is experiencing heavy rain", recorded.lower())
        self.assertTrue(
            any("hyderabad is experiencing heavy rain" in record.claim.lower()
                for record in mind.world_state.epistemic_log)
        )

        explanation = mind.converse(
            "Explain belief: Hyderabad is experiencing heavy rain."
        )
        self.assertIn("**Current belief:**", explanation)
        self.assertIn("user_statement", explanation)

        belief_state = mind.converse("What is the current belief state?")
        self.assertIn("Tracked Beliefs:** 1 claim(s)", belief_state)

    def test_remembered_claim_respects_learning_permission(self):
        mind = NoeticMind()
        mind.permissions.allow_learning = False

        reply = mind.converse("Remember that Hyderabad is experiencing heavy rain.")

        self.assertIn("learning is disabled", reply.lower())
        self.assertEqual(mind.world_state.epistemic_log, [])


if __name__ == "__main__":
    unittest.main()
