"""
Tests for Day 1: Furniture & Interior Design AI Assistant.
Covers missing API key handling, live Groq API call, token usage, temperature, and memory.
"""

import os
import unittest
from unittest.mock import patch

from day1_assistant import ask_assistant, get_groq_client


class TestDay1Assistant(unittest.TestCase):
    def test_missing_api_key_raises_clear_error(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with self.assertRaises(ValueError) as ctx:
                get_groq_client()
            self.assertIn("GROQ_API_KEY", str(ctx.exception))

    def test_live_api_call_and_token_usage(self):
        result = ask_assistant("I need a modern sofa for my living room.", temperature=0.2)
        self.assertTrue(len(result["reply"]) > 20)
        self.assertIsNotNone(result["usage"])
        self.assertGreater(result["usage"]["total_tokens"], 0)

    def test_stateless_vs_history(self):
        first_msg = "My name is Arjun and I need a modular kitchen."
        r1 = ask_assistant(first_msg, temperature=0.1)
        self.assertTrue(len(r1["reply"]) > 0)

        # Without history, it should not know the name
        r_no_mem = ask_assistant("What is my name?", temperature=0.1)
        self.assertNotIn("Arjun", r_no_mem["reply"])

        # With history, it should remember Arjun
        history = [
            {"role": "user", "content": first_msg},
            {"role": "assistant", "content": r1["reply"]},
        ]
        r_with_mem = ask_assistant("What is my name?", temperature=0.1, history=history)
        self.assertIn("Arjun", r_with_mem["reply"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
