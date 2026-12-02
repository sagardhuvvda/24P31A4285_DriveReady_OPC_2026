"""
Tests for Day 8: Supervisor Routing, Approval Bypass Guard, Missing Info Handling, and End-to-End Flow.
"""

import unittest

from langgraph.types import Command

from Day8.day8_supervisor import (
    DESIGN_TOOLS,
    RESEARCH_TOOLS,
    TeamState,
    build_day8_graph,
    operations_agent_node,
    route_from_supervisor,
)


def _base_state(**overrides) -> TeamState:
    state: TeamState = {
        "customer_request": "I want a complete modern living room interior with a sofa and TV unit.",
        "customer_details": {
            "name": "Aarav",
            "contact": "9876543210",
            "enquiry_type": "Interior Design",
            "room_type": "Living Room",
            "room_dimensions": "15x13 ft",
            "budget": "1.8 lakhs",
            "style": "Modern",
        },
        "project_information": {},
        "completed_tasks": [],
        "agent_results": {},
        "retrieved_information": "",
        "draft_estimate": "",
        "approval_status": "Not Requested",
        "owner_reason": "",
        "next_agent": "",
        "step_count": 0,
        "max_steps": 8,
        "final_response": "",
    }
    state.update(overrides)
    return state


class TestDay8Supervisor(unittest.TestCase):
    def test_tool_scoping_safety(self):
        # Research agent must NOT have save/purchase/confirm tools
        research_names = {t.name for t in RESEARCH_TOOLS}
        self.assertNotIn("save_enquiry", research_names)
        self.assertEqual(len(DESIGN_TOOLS), 0)

    def test_approval_bypass_is_blocked(self):
        # Even if supervisor tries to route to operations_agent without approval, guard redirects to owner_approval
        unapproved = _base_state(next_agent="operations_agent", approval_status="Pending")
        self.assertEqual(route_from_supervisor(unapproved), "owner_approval")

        with self.assertRaises(PermissionError):
            operations_agent_node(unapproved)

    def test_missing_information_stops_and_asks_customer(self):
        app = build_day8_graph()
        missing_state = _base_state(customer_details={"name": "Riya"})
        out = app.invoke(missing_state, config={"configurable": {"thread_id": "d8_missing"}})
        self.assertIn("room dimensions", out["final_response"].lower())
        self.assertNotIn("__interrupt__", out)

    def test_end_to_end_living_room_approval_and_operations(self):
        app = build_day8_graph()
        cfg = {"configurable": {"thread_id": "d8_e2e"}}
        paused = app.invoke(_base_state(), config=cfg)
        self.assertIn("__interrupt__", paused)

        done = app.invoke(
            Command(resume={"decision": "approve", "reason": "Approved by owner."}),
            config=cfg,
        )
        self.assertEqual(done["approval_status"], "Approved")
        self.assertIn("sales_agent", done["completed_tasks"])
        self.assertIn("design_agent", done["completed_tasks"])
        self.assertIn("research_agent", done["completed_tasks"])
        self.assertIn("operations_agent", done["completed_tasks"])
        self.assertIn("Price needs owner confirmation.", done["final_response"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
