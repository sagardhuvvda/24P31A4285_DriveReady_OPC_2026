"""
Tests for Day 5: Short-Term Memory, Long-Term Preference Storage, and ChromaDB RAG Retrieval.
"""

import tempfile
import unittest
from pathlib import Path

from Day5.day5_rag_memory import (
    get_customer_preferences,
    query_knowledge_base,
    refresh_knowledge_base,
    save_customer_preferences,
)
from Day5.day5_agent import ask_day5_agent, create_day5_agent


class TestDay5MemoryAndRAG(unittest.TestCase):
    def test_long_term_memory_filters_sensitive_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_file = Path(tmp) / "memory.json"
            saved = save_customer_preferences(
                "c100",
                {
                    "preferred_interior_style": "Scandinavian",
                    "room_type": "Bedroom",
                    "budget_range": "1.5 lakhs",
                    "phone_number": "9999999999",  # should NOT be stored
                    "aadhaar": "1234-5678",        # should NOT be stored
                },
                memory_file=mem_file,
            )
            self.assertEqual(saved["preferred_interior_style"], "Scandinavian")
            self.assertNotIn("phone_number", saved)
            self.assertNotIn("aadhaar", saved)

            loaded = get_customer_preferences("c100", memory_file=mem_file)
            self.assertEqual(loaded["room_type"], "Bedroom")

    def test_chromadb_refresh_and_retrieval_with_source(self):
        count = refresh_knowledge_base()
        self.assertGreater(count, 0)
        hits = query_knowledge_base("marine plywood modular kitchen", top_k=2)
        self.assertTrue(len(hits) > 0)
        sources = [h["source"] for h in hits]
        self.assertIn("sample_materials_guide.md", sources)

    def test_rag_agent_cites_source_and_handles_unknown(self):
        agent = create_day5_agent()
        ans = ask_day5_agent(
            agent,
            "Which plywood is recommended for a modular kitchen?",
            thread_id="t5_rag",
        )
        self.assertIn("marine", ans.lower())
        self.assertIn("sample_materials_guide.md", ans)

        unknown = ask_day5_agent(
            agent,
            "What is your exact showroom street address and GST number?",
            thread_id="t5_unknown",
        )
        lowered = unknown.lower()
        self.assertTrue("confirm" in lowered or "team" in lowered or "not" in lowered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
