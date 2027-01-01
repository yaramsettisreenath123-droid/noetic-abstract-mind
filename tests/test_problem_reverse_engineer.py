"""Unit and unseen-paraphrase tests for ProblemReverseEngineer."""

import unittest

from noetic import NoeticMind


class TestProblemReverseEngineer(unittest.TestCase):
    def setUp(self) -> None:
        self.mind = NoeticMind(auto_seed=False, db_path=None, auto_persist=False, test_mode=True)

    def test_blocked_outside_core_cycle(self) -> None:
        res = self.mind.problem_reverse_engineer.solve(
            "A pump fills a tank in 6 hours and another fills it in 3 hours. Working together, how long does it take?"
        )
        self.assertIsNone(res)
        self.assertIn(
            "ProblemReverseEngineer",
            {b.get("module") for b in self.mind.core_bypass_blocks},
        )

    def test_combined_rates_and_opposing_drain(self) -> None:
        r1 = self.mind.converse(
            "A pump fills a tank in 6 hours and another fills it in 3 hours. Working together, how long does it take?"
        )
        self.assertIn("2 hours", r1.lower())
        self.assertTrue(self.mind.problem_reverse_engineer.last_ir.verified)

        # Unseen wording: 3 workers
        r2 = self.mind.converse(
            "Worker A finishes a fence in 12 days, Worker B in 6 days, and Worker C in 4 days. Working together, how long will it take?"
        )
        self.assertIn("2 days", r2.lower())

        # Mixed units: 30 minutes and 1 hour
        r3 = self.mind.converse(
            "One hose fills a tub in 30 minutes while a second fills it in 1 hour. Running together, how many minutes does it take?"
        )
        self.assertIn("20 minutes", r3.lower())

        # Opposing drain
        r4 = self.mind.converse(
            "A pipe fills a pool in 4 hours and a drain empties it in 12 hours. Both are open together. How long does it take to fill?"
        )
        self.assertIn("6 hours", r4.lower())

        # Net rate <= 0
        r5 = self.mind.converse(
            "A faucet fills a sink in 5 hours and a drain empties it in 3 hours. Open together, how long to fill?"
        )
        self.assertIn("never finish", r5.lower())

    def test_clock_and_duration_arithmetic(self) -> None:
        r1 = self.mind.converse("Meeting A starts at 2:15 PM and lasts 95 minutes. When does it end?")
        self.assertIn("3:50 pm", r1.lower())

        # Overnight wrap
        r2 = self.mind.converse("A backup job begins at 11:30 PM and takes 1 hour and 45 minutes. What time does it finish?")
        self.assertIn("1:15 am", r2.lower())
        self.assertIn("next day", r2.lower())

        # Duration between two clock times
        r3 = self.mind.converse("A flight leaves at 8:20 AM and arrives at 10:55 AM. How long is it?")
        self.assertIn("2 hours and 35 minutes", r3.lower())

        # Backward / start-by time
        r4 = self.mind.converse("The show starts at 7:00 PM. You need to arrive 45 minutes before. What time should you arrive?")
        self.assertIn("6:15 pm", r4.lower())

    def test_sequential_pricing_and_order_sensitivity(self) -> None:
        r1 = self.mind.converse(
            "A store sells shirts for $20 each. It offers a 25% discount on 4 shirts, then adds 10% tax. What is the total cost?"
        )
        self.assertIn("$66", r1)

        # Unseen items + flat coupon + shipping
        r2 = self.mind.converse(
            "You buy 3 lamps at $40 each with a $20 coupon and $15 shipping. What is the total price?"
        )
        self.assertIn("$115", r2)

        # Order check: 10% discount on $100 with 8% tax
        r3 = self.mind.converse(
            "An item costs $100. There is a 10% off markdown followed by 8% sales tax. What is the final cost?"
        )
        self.assertIn("$97.20", r3)

    def test_entity_variable_chains_with_sympy_verification(self) -> None:
        r1 = self.mind.converse(
            "Box A weighs 12 kg. Box B weighs twice as much as Box A. Box C weighs 5 kg less than Box B. Which box is heaviest and how much does it weigh?"
        )
        self.assertIn("box b", r1.lower())
        self.assertIn("24 kg", r1.lower())
        self.assertTrue(self.mind.problem_reverse_engineer.last_ir.verified)

        # Lightest + unseen names/units
        r2 = self.mind.converse(
            "Tower X is 50 m. Tower Y is 15 m shorter than Tower X. Tower Z is triple Tower Y. Which tower is the lightest?"
        )
        self.assertIn("tower y", r2.lower())
        self.assertIn("35 m", r2.lower())

        # Sum / total
        r3 = self.mind.converse(
            "Crate P weighs 10 kg. Crate Q weighs 2 times as much as Crate P. Crate R weighs 4 kg heavier than Crate Q. What is the total weight?"
        )
        self.assertIn("54 kg", r3.lower())

        # Difference
        r4 = self.mind.converse(
            "Silo A holds 30 liters. Silo B holds half as much as Silo A. What is the difference?"
        )
        self.assertIn("15 liters", r4.lower())

    def test_safety_and_non_interference(self) -> None:
        # Missing adjustment should not fabricate a total
        r_miss = self.mind.converse("What is the total cost of the shirts?")
        self.assertNotIn("$", r_miss)

        # Timestamped false-belief story must still go to false_belief
        r_fb = self.mind.converse(
            "At 3 PM, Nina plans to move the tablet into her office tomorrow. At 4 PM, she leaves the tablet in the living room. Where is the tablet at 4 PM?"
        )
        self.assertIn("living room", r_fb.lower())
        self.assertNotIn("office", r_fb.lower())

        # Core wiring check
        self.assertTrue(self.mind.system_wiring_status().get("problem_reverse_engineer"))
        self.assertEqual(
            self.mind.conflict_resolver.tier_for_source("ProblemReverseEngineer"),
            "VERIFIED_FACT",
        )


if __name__ == "__main__":
    unittest.main()
