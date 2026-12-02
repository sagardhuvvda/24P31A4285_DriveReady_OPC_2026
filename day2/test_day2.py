"""
Tests for Day 2: Prompts, Conversation Isolation, Missing Measurement Handling, and JSON Extraction.
"""

import unittest

from day2_assistant import ConversationManager, REALISTIC_TEST_QUESTIONS


class TestDay2Assistant(unittest.TestCase):
    def setUp(self):
        self.manager = ConversationManager()

    def test_ten_realistic_questions_available(self):
        self.assertGreaterEqual(len(REALISTIC_TEST_QUESTIONS), 10)

    def test_conversation_isolation_and_memory(self):
        self.manager.chat("c1", "Hi, my name is Meera and I need a 3-door wardrobe.")
        reply_c1 = self.manager.chat("c1", "What is my name?")
        self.assertIn("Meera", reply_c1)

        # Separate conversation c2 must NOT know Meera
        reply_c2 = self.manager.chat("c2", "Do you know my name?")
        self.assertNotIn("Meera", reply_c2)

    def test_asks_for_missing_room_measurements(self):
        reply = self.manager.chat("c3", "I want a wardrobe for my bedroom.")
        lowered = reply.lower()
        self.assertTrue(
            any(word in lowered for word in ["dimension", "size", "measurement", "space", "feet", "width"]),
            f"Expected assistant to ask for measurements, got: {reply}",
        )

    def test_structured_json_extraction(self):
        self.manager.chat(
            "c4",
            "I am Karthik from Bengaluru. I need a modern L-shape sofa for my 15x12 ft living room. Budget is 80000.",
        )
        data = self.manager.extract_customer_info("c4")
        self.assertNotIn("error", data)
        self.assertEqual(data.get("customer_name"), "Karthik")
        self.assertIn("missing_details", data)
        self.assertIn("next_recommended_step", data)
        # Should not invent contact_details
        self.assertIsNone(data.get("contact_details"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
