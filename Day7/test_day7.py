"""
Tests for Day 7: Checkpointed Sales -> Owner Approval (Approve & Reject) -> Operations Hand-off.
"""

import unittest

from langgraph.types import Command

from Day7.day7_handoff_approval import HandoffState, build_day7_graph


def _sample_state() -> HandoffState:
    return {
        "customer_message": "I want a sliding 3-door wardrobe for my 11x12 ft bedroom.",
        "customer_details": {
            "name": "Neha",
            "contact": "9800011122",
            "enquiry_type": "Furniture",
            "room_type": "Bedroom",
            "budget": "80000",
            "style": "Contemporary",
        },
        "requested_work": "Sliding 3-door wardrobe in plywood with matte laminate",
        "retrieved_info": "",
        "draft_quotation": "",
        "protected_action": "Final quotation",
        "approval_status": "Pending",
        "owner_reason": "",
        "operations_plan": "",
        "final_response": "",
        "audit_log": [],
    }


class TestDay7ApprovalWorkflow(unittest.TestCase):
    def test_owner_approval_allows_operations(self):
        app = build_day7_graph()
        cfg = {"configurable": {"thread_id": "test_approve_1"}}

        paused = app.invoke(_sample_state(), config=cfg)
        self.assertIn("__interrupt__", paused)
        interrupt_val = paused["__interrupt__"][0].value
        self.assertEqual(interrupt_val["action_requiring_approval"], "Final quotation")

        resumed = app.invoke(
            Command(resume={"decision": "approve", "reason": "Rates checked by owner."}),
            config=cfg,
        )
        self.assertEqual(resumed["approval_status"], "Approved")
        self.assertTrue(len(resumed["operations_plan"]) > 20)
        self.assertIn("approved", resumed["final_response"].lower())

    def test_owner_rejection_blocks_operations_and_records_reason(self):
        app = build_day7_graph()
        cfg = {"configurable": {"thread_id": "test_reject_1"}}

        paused = app.invoke(_sample_state(), config=cfg)
        self.assertIn("__interrupt__", paused)

        resumed = app.invoke(
            Command(resume={"decision": "reject", "reason": "Need exact wall height measurement first."}),
            config=cfg,
        )
        self.assertEqual(resumed["approval_status"], "Rejected")
        self.assertEqual(resumed["operations_plan"], "")
        self.assertIn("Need exact wall height measurement first.", resumed["final_response"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
