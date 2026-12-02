"""
Tests for Day 6: Simple if/else router and LangGraph workflow routing across all categories.
"""

import unittest

from Day6.day6_workflow import run_workflow_with_trace, simple_if_else_router


class TestDay6Workflow(unittest.TestCase):
    def test_simple_if_else_router(self):
        self.assertEqual(simple_if_else_router("I want a quotation for a sofa"), "Quotation request")
        self.assertEqual(simple_if_else_router("I want to design my living room"), "Design enquiry")
        self.assertEqual(simple_if_else_router("asdfghjkl"), "Other")

    def test_langgraph_design_enquiry_route(self):
        out = run_workflow_with_trace("I want to design my living room with a modern look.")
        self.assertIn(out["intent"], ("Design enquiry", "New project"))
        self.assertTrue(any("design_enquiry_node" in s for s in out["steps_log"]))
        self.assertTrue(len(out["final_reply"]) > 20)

    def test_langgraph_product_question_route(self):
        out = run_workflow_with_trace("Which plywood is recommended for a modular kitchen?")
        self.assertEqual(out["intent"], "Product question")
        self.assertTrue(any("product_info_node" in s for s in out["steps_log"]))
        self.assertIn("marine", out["final_reply"].lower())

    def test_langgraph_quotation_route(self):
        out = run_workflow_with_trace("Please send me a price quotation for a 3-door wardrobe.")
        self.assertEqual(out["intent"], "Quotation request")
        self.assertEqual(out["approval_status"], "Pending Owner Approval")
        self.assertIn("owner", out["final_reply"].lower())

    def test_langgraph_project_update_and_unclear_routes(self):
        upd = run_workflow_with_trace("What is the current progress update on my bedroom project?")
        self.assertEqual(upd["intent"], "Project update")
        self.assertTrue(any("general_support_node" in s for s in upd["steps_log"]))

        unclear = run_workflow_with_trace("ummm hello??")
        self.assertEqual(unclear["intent"], "Other")
        self.assertTrue(any("general_support_node" in s for s in unclear["steps_log"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
