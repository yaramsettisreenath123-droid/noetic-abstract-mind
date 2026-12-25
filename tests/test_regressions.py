"""Regression tests for memory merging, constraint preservation, correction routing, and permission gating."""

import unittest

from noetic import NoeticMind
from noetic.language.prompt_decomposer import PromptDecomposer
from noetic.memory.associative_network import AssociativeMemoryNetwork
from noetic.memory.models import AbstractionLevel
from noetic.world_model import retrieve_reason_answer


class TestMemoryMerge(unittest.TestCase):
    def test_reencoding_concept_preserves_properties_roles_and_edges(self):
        memory = AssociativeMemoryNetwork()
        node = memory.store_concept(
            "python",
            "Python",
            domain="programming",
            level=AbstractionLevel.SCHEMA,
            properties={"creator": "Guido van Rossum", "year": 1991},
            structural_roles={"language": "programming"},
        )
        memory.store_concept("guido", "Guido van Rossum", domain="people")
        memory.connect("python", "guido", "created_by")

        memory.store_concept("python", "Python")

        self.assertEqual(node.domain, "programming")
        self.assertEqual(node.abstraction_level, AbstractionLevel.SCHEMA)
        self.assertIn("programming", memory.lattice.domains)
        self.assertEqual(node.properties["creator"], "Guido van Rossum")
        self.assertEqual(node.structural_roles["language"], "programming")
        self.assertTrue(
            any(edge.source == "python" and edge.target == "guido" for edge in memory.lattice.all_edges())
        )

    def test_domain_change_updates_domain_index(self):
        memory = AssociativeMemoryNetwork()
        memory.store_concept("thing", "Thing", domain="old")
        memory.store_concept("thing", "Thing", domain="new")
        self.assertNotIn("thing", memory.lattice.domains.get("old", set()))
        self.assertIn("thing", memory.lattice.domains.get("new", set()))


class TestConstraintPreservation(unittest.TestCase):
    def test_single_code_spec_with_trailing_rule_is_not_split(self):
        prompt = (
            'Write a Python function named `categorize_expense(amount, category)` that returns a '
            'dictionary. If `amount <= 0`, raise a `ValueError`.'
        )
        decomposed = PromptDecomposer().decompose(prompt)
        self.assertFalse(decomposed.is_multi_part)
        self.assertEqual(len(decomposed.sub_prompts), 1)
        self.assertIn("ValueError", decomposed.sub_prompts[0].text)

    def test_structured_function_spec_keeps_rule_block(self):
        prompt = (
            "Write a Python function:\n"
            "Function name: categorize_expense\n"
            "Inputs: amount (float), category (str)\n"
            "Rules and edge cases:\n"
            "- Raise ValueError if amount <= 0"
        )
        decomposed = PromptDecomposer().decompose(prompt)
        self.assertFalse(decomposed.is_multi_part)
        self.assertIn("ValueError", decomposed.sub_prompts[0].text)


class TestCorrectionRouting(unittest.TestCase):
    def test_creation_correction_revises_previous_fact(self):
        mind = NoeticMind()
        mind.converse("remember that Ada Lovelace invented Python")
        reply = mind.converse("Actually, Guido van Rossum created Python. Who created Python?")
        self.assertIn("guido", reply.lower())
        self.assertNotIn("ada", reply.lower())

    def test_passive_creation_fact_answers_question(self):
        mind = NoeticMind()
        mind.converse("The telephone was invented by Alexander Graham Bell.")
        reply = mind.converse("Who invented the telephone?")
        self.assertIn("bell", reply.lower())

    def test_knowledge_question_about_python_is_not_code_generation(self):
        mind = NoeticMind()
        reply = mind.converse("Who created Python?")
        self.assertNotIn("requested program's behavior", reply.lower())

    def test_chatty_statement_with_created_is_not_code_generation(self):
        mind = NoeticMind()
        reply = mind.converse("Actually, Guido van Rossum created Python.")
        self.assertNotIn("requested program's behavior", reply.lower())


class TestNetworkPermissionGate(unittest.TestCase):
    def test_explicit_online_request_cannot_bypass_disabled_permission(self):
        mind = NoeticMind()
        mind.permissions.allow_network = False

        def fail(*_args, **_kwargs):
            raise AssertionError("network retriever called while allow_network is False")

        mind.internet_retriever.fetch_wikipedia_summary = fail
        mind.internet_retriever.fetch_weather = fail
        mind.internet_retriever.search_answer_fallback = fail
        mind.internet_retriever.fetch_duckduckgo_instant = fail

        self.assertIsNone(retrieve_reason_answer(mind, "search online for Python programming language"))
        with mind.core_authorized():
            reply = retrieve_reason_answer(mind, "search online for Python programming language")
            weather = retrieve_reason_answer(mind, "what is the weather in Hyderabad tomorrow")
        self.assertIn("disabled", (reply or "").lower())
        self.assertIn("offline", (weather or "").lower())


class TestArithmeticNormalization(unittest.TestCase):
    def test_symbolic_multiplication_operators(self):
        from noetic.reasoning.offline_calculator import OfflineCalculator

        calc = OfflineCalculator()
        self.assertIn("408", calc.calculate("17 x 24"))
        self.assertIn("408", calc.calculate("17 * 24"))
        self.assertIn("408", calc.calculate("what is 17 times 24"))
        self.assertIn("408", calc.calculate("solve 17 x 24"))
        self.assertIn("408", calc.calculate("solve: 17 " + chr(0x00D7) + " 24"))


class TestTravelRouting(unittest.TestCase):
    def test_personal_travel_is_not_a_design_brief(self):
        from noetic.reasoning.constraint_design import ConstraintDesignEngine
        from noetic.reasoning.travel_planner import is_travel_question

        prompt = (
            "I need to travel from Hyderabad to New York.\n\n"
            "My passport expires in 2 months.\n"
            "I have $1500.\n"
            "I need to arrive within 3 weeks.\n\n"
            "What should I do first?"
        )
        self.assertTrue(is_travel_question(prompt))
        self.assertFalse(ConstraintDesignEngine.is_constraint_problem(prompt))

        mind = NoeticMind()
        reply = mind.converse(prompt)
        low = reply.lower()
        self.assertIn("passport", low)
        self.assertIn("1,500", low)
        self.assertIn("3 weeks", low)
        self.assertNotIn("situation assessment", low)

    def test_object_location_passport_is_not_travel_planning(self):
        from noetic.reasoning.travel_planner import is_travel_question

        self.assertFalse(is_travel_question("My passport is in the blue bag."))


class TestInstructionBurst(unittest.TestCase):
    def test_pasted_burst_answers_each_instruction_in_order(self):
        mind = NoeticMind.create_preloaded(name="BurstRegression")
        reply = mind.converse(
            "Tell me a joke.\n"
            "Now solve:\n"
            "17 x 24\n"
            "Now create a shopping list for pasta.\n"
            "Now explain gravity.\n"
            "Now summarize everything we have done."
        )
        self.assertIn("408", reply)
        self.assertIn("shopping list for pasta", reply.lower())
        self.assertIn("what we did", reply.lower())
        self.assertIn("joke", reply.lower())


class TestClaimRevision(unittest.TestCase):
    def test_capability_claim_revision_and_fictional_scope(self):
        mind = NoeticMind()
        reply = mind.converse(
            "Dogs can fly.\n\n"
            "Actually dogs cannot fly.\n\n"
            "Actually some fictional dogs can fly.\n\n"
            "Can dogs fly?"
        )
        low = reply.lower()
        self.assertIn("fictional", low)
        self.assertIn("cannot fly", low)
        snapshot = mind.beliefs.snapshot(limit=10)
        real = [b for b in snapshot if b["subject"] == "dog" and b["status"] == "active"]
        self.assertEqual(real[0]["object"], "no")

    def test_transitive_category_chain(self):
        mind = NoeticMind()
        reply = mind.converse(
            "Rule:\nEvery Zorp is a Flarn.\nEvery Flarn is a Kelt.\n\nWhat is a Zorp?"
        )
        low = reply.lower()
        self.assertIn("kelt", low)
        self.assertNotIn("rule h_", low)

    def test_conflicting_premises_reported(self):
        mind = NoeticMind()
        reply = mind.converse(
            "All blue birds can swim.\n\n"
            "Tweety is a blue bird.\n\n"
            "Tweety cannot swim.\n\n"
            "What assumptions conflict?"
        )
        low = reply.lower()
        self.assertIn("tweety", low)
        self.assertIn("cannot swim", low)
        self.assertNotIn("rule h_", low)


class TestAnalogyAndEstimation(unittest.TestCase):
    def test_that_analogy_keeps_antecedent(self):
        mind = NoeticMind()
        reply = mind.converse(
            "A library organizes books by category.\n\n"
            "How is that similar to organizing files on a computer?"
        )
        low = reply.lower()
        self.assertIn("library", low)
        self.assertIn("folder", low)
        self.assertNotIn("both **that**", low)

    def test_fermi_estimate_decomposes_and_critiques(self):
        mind = NoeticMind()
        reply = mind.converse(
            "Estimate how many piano tuners are in London.\n\n"
            "After answering, critique your estimate and identify weaknesses."
        )
        low = reply.lower()
        self.assertIn("piano", low)
        self.assertIn("weakest assumptions", low)
        self.assertRegex(low, r"\d{2,3}")

    def test_explain_uses_local_definition_not_unrelated_concept(self):
        mind = NoeticMind.create_preloaded(name="DefinitionRegression")
        reply = mind.converse("explain gravity")
        low = reply.lower()
        self.assertIn("gravity", low)
        self.assertIn("mass", low)
        self.assertNotIn("solar system", low)


class TestCoreUnifiedRouting(unittest.TestCase):
    def test_world_state_uses_core_dispatch_and_nlu_alias(self):
        mind = NoeticMind()

        reply = mind.converse("show world state")

        self.assertIn("Continuous World State Model", reply)
        self.assertIs(mind.nlu, mind.language)
        trace = mind.pipeline_trace()
        self.assertIsNotNone(trace)
        self.assertIn("central_response_selection", trace["stages_executed"])
        snapshot = mind.working_context.snapshot()
        self.assertIn("core_dispatch", [
            decision["module"] for decision in snapshot["recent_decisions"]
        ])

    def test_remember_and_explain_belief_use_shared_core_state(self):
        mind = NoeticMind()

        remembered = mind.converse(
            "Remember that Hyderabad is experiencing heavy rain."
        )
        explanation = mind.converse(
            "Explain belief: Hyderabad is experiencing heavy rain."
        )

        self.assertIn("Belief recorded", remembered)
        self.assertIn("Current belief", explanation)
        self.assertTrue(any(
            "hyderabad is experiencing heavy rain" in record.claim.lower()
            for record in mind.world_state.epistemic_log
        ))

    def test_every_core_subsystem_reports_wired(self):
        mind = NoeticMind()

        wiring = mind.system_wiring_status()

        self.assertTrue(wiring)
        self.assertTrue(all(wiring.values()))

    def test_irrelevant_lattice_nodes_and_persona_retrieval_cannot_hijack_questions(self):
        mind = NoeticMind.create_preloaded(name="RetrievalIsolationRegression")
        questions = (
            "Who invented the telephone?",
            "What will it be after one year?",
            "Why did you use Blue City instead of Red City?",
            "Who is the oldest?",
            "How many boxes remain?",
        )

        for question in questions:
            with self.subTest(question=question):
                reply = mind.converse(question)
                self.assertNotIn("nephron", reply.lower())
                self.assertNotIn("dirty trick", reply.lower())

    def test_stored_user_claim_can_be_retrieved_without_treating_it_as_verified(self):
        mind = NoeticMind()
        mind.converse("Remember that Mars has a population of 5 million.")

        reply = mind.converse("What is the population of Mars?")

        self.assertIn("Mars has a population of 5 million", reply)
        self.assertIn("not independently verified", reply)

    def test_facts_used_reports_previous_workspace_candidate_evidence(self):
        mind = NoeticMind.create_preloaded(name="PreviousEvidenceRegression")
        mind.converse("Tell me about kidneys in human anatomy.")

        reply = mind.converse("Show the facts you used.")

        self.assertIn("Evidence used for the previous response", reply)
        self.assertIn("Renal Glomerular & Tubular Nephron Filter", reply)

    def test_followup_comparison_uses_recent_premises_via_core(self):
        mind = NoeticMind.create_preloaded(name="RelationalFollowupRegression")
        mind.converse("John is older than Sarah.")
        mind.converse("Sarah is older than Mike.")

        reply = mind.converse("Who is the oldest?")

        self.assertIn("john", reply.lower())
        self.assertIn("oldest", reply.lower())
        self.assertNotIn("nephron", reply.lower())

    def test_persona_chat_cannot_answer_knowledge_requests(self):
        mind = NoeticMind.create_preloaded(name="PersonaQuestionIsolationRegression")

        reply = mind.converse("do you anything about cricket")

        self.assertNotIn("eat bugs", reply.lower())

    def test_narrative_location_reasoning_follows_moved_contents(self):
        mind = NoeticMind()
        prompt = (
            "Sarah put her phone in the kitchen drawer before leaving for work.\n\n"
            "At lunch, her coworker called and asked where the phone charger was. "
            "Sarah replied, \"It's probably near my phone.\"\n\n"
            "After work, Sarah stopped at a store, bought groceries, and went home. "
            "She noticed the kitchen had been cleaned and the drawer contents had "
            "been moved into a cabinet.\n\n"
            "Sarah now wants to charge her phone.\n\n"
            "Question: Where will Sarah most likely look first for her charger, "
            "and why?"
        )

        reply = mind.converse(prompt)

        self.assertIn("cabinet", reply.lower())
        self.assertIn("charger", reply.lower())
        self.assertIn("phone", reply.lower())
        self.assertIn("moved", reply.lower())

    def test_all_but_word_problem_and_spatial_movement_reasoning(self):
        mind = NoeticMind()

        sheep_reply = mind.converse(
            "A farmer has 17 sheep. All but 9 die. How many sheep remain?"
        )
        ball_reply = mind.converse(
            "John puts a ball in a box. He moves it into a basket. "
            "Where is the ball?"
        )

        self.assertIn("9", sheep_reply)
        self.assertIn("remain", sheep_reply.lower())
        self.assertIn("basket", ball_reply.lower())
        self.assertIn("moved", ball_reply.lower())

    def test_final_response_gate_rejects_unrelated_reasoning_candidate(self):
        mind = NoeticMind()
        mind.language.converse = lambda _text: (
            "No — it does not prove causation. Recovery could be due to placebo effects "
            "or a control group."
        )

        reply = mind.converse(
            "Analyze the architecture routing failure across memory, beliefs, and world state."
        )

        self.assertNotIn("placebo", reply.lower())
        self.assertNotIn("recovery", reply.lower())
        self.assertIn("verified local evidence", reply.lower())
        self.assertIn(
            "response_relevance_gate",
            mind.pipeline_trace()["stages_executed"],
        )


if __name__ == "__main__":
    unittest.main()
