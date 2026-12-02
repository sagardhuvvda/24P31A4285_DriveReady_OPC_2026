"""
Tests for Day 3: LangChain Chain, Agent with 4 Pillars, Wardrobe Follow-Up, and tests.csv Pass Rate.
"""

import unittest

from day3_agent import (
    ask_agent,
    create_furniture_agent,
    create_simple_chain,
    evaluate_tests_csv,
)


class TestDay3Agent(unittest.TestCase):
    def test_simple_lcel_chain(self):
        chain = create_simple_chain(temperature=0.1)
        reply = chain.invoke({"history": [], "question": "Do you offer sliding wardrobes?"})
        self.assertTrue(len(reply) > 15)

    def test_wardrobe_agent_asks_missing_details_and_remembers(self):
        agent = create_furniture_agent(temperature=0.1)
        r1 = ask_agent(agent, "I want a wardrobe for my bedroom.", thread_id="t_wardrobe")
        lowered = r1.lower()
        self.assertTrue(
            any(w in lowered for w in ["dimension", "size", "door", "material", "budget", "colour", "color"]),
            f"Expected wardrobe follow-up questions, got: {r1}",
        )
        r2 = ask_agent(
            agent,
            "My name is Ananya, 7x6 ft, 3 sliding doors, matte white plywood, hanging space + drawers, budget 70000.",
            thread_id="t_wardrobe",
        )
        r3 = ask_agent(agent, "What name and budget did I share?", thread_id="t_wardrobe")
        self.assertIn("Ananya", r3)

    def test_csv_evaluation_pass_rate(self):
        report = evaluate_tests_csv()
        print(f"\nDay 3 tests.csv Pass Rate: {report['passed']}/{report['total']} ({report['pass_rate']:.1f}%)")
        self.assertEqual(report["total"], 10)
        self.assertGreaterEqual(report["pass_rate"], 80.0, f"Low pass rate: {report}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
