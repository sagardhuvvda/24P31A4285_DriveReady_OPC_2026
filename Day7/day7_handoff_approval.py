"""
Day 7: Agent Hand-offs, Checkpoints, and Human Owner Approval (LangGraph interrupt/resume).
Roles:
1. Sales & Customer Support Agent -> collects requirements, searches catalogue/docs, prepares draft quotation.
2. Owner Approval Node -> pauses via LangGraph `interrupt()` and waits for approve/reject + reason.
3. Project Operations Agent -> runs ONLY after owner approval to plan implementation & materials.
"""

import sys
from pathlib import Path
from typing import Any
from typing_extensions import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm import get_chat_model  # noqa: E402
from Day4.day4_tools import CustomerEnquiry, save_enquiry_record, search_catalogue  # noqa: E402
from Day5.day5_rag_memory import search_business_knowledge  # noqa: E402

PROTECTED_ACTIONS = {
    "Final quotation",
    "Order confirmation",
    "Purchase request",
    "Site visit commitment",
    "Delivery promise",
    "Project status change",
    "Payment commitment",
}


class HandoffState(TypedDict):
    customer_message: str
    customer_details: dict[str, Any]
    requested_work: str
    retrieved_info: str
    draft_quotation: str
    protected_action: str
    approval_status: str        # "Pending", "Approved", "Rejected"
    owner_reason: str
    operations_plan: str
    final_response: str
    audit_log: list[str]


def sales_support_node(state: HandoffState) -> dict[str, Any]:
    """Sales & Customer Support Agent: collects enquiry, checks docs, prepares draft quotation."""
    msg = state["customer_message"]
    details = state.get("customer_details", {})
    cat_info = search_catalogue.invoke({"keyword": msg})
    doc_info = search_business_knowledge.invoke({"query": msg})
    retrieved = f"{cat_info}\n\n{doc_info}"

    # Save validated enquiry if basic details are present
    enquiry = CustomerEnquiry(
        customer_name=details.get("name", "Customer"),
        contact=details.get("contact", "Not provided"),
        enquiry_type=details.get("enquiry_type", "Interior Design"),
        room_type=details.get("room_type", "Living Room"),
        requirements=state.get("requested_work") or msg,
        budget=details.get("budget", "Not specified"),
        preferred_style=details.get("style", "Modern"),
    )
    save_res = save_enquiry_record(enquiry)

    draft = (
        f"Draft Quotation for {enquiry.customer_name} ({enquiry.room_type}):\n"
        f"- Enquiry ID: {save_res['enquiry_id']}\n"
        f"- Requested Work: {enquiry.requirements}\n"
        f"- Budget Shared: {enquiry.budget}\n"
        f"- Estimated Rate: Price needs owner confirmation."
    )

    audit = list(state.get("audit_log", []))
    audit.append(f"Sales Agent prepared draft quotation ({save_res['enquiry_id']}).")

    return {
        "retrieved_info": retrieved,
        "draft_quotation": draft,
        "protected_action": state.get("protected_action") or "Final quotation",
        "approval_status": "Pending",
        "audit_log": audit,
    }


def owner_approval_node(state: HandoffState) -> dict[str, Any]:
    """Pause workflow with LangGraph interrupt() and ask the owner to approve or reject."""
    approval_payload = {
        "action_requiring_approval": state["protected_action"],
        "customer_details": state["customer_details"],
        "requested_work": state["requested_work"],
        "draft_quotation": state["draft_quotation"],
        "relevant_info": state["retrieved_info"][:400],
        "options": ["approve", "reject"],
    }

    # Execution pauses here until resumed with Command(resume={"decision": ..., "reason": ...})
    owner_decision = interrupt(approval_payload)

    decision = str(owner_decision.get("decision", "reject")).strip().lower()
    reason = str(owner_decision.get("reason", "")).strip()
    audit = list(state.get("audit_log", []))

    if decision == "approve":
        audit.append(f"Owner APPROVED '{state['protected_action']}'. Note: {reason or 'None'}")
        return {
            "approval_status": "Approved",
            "owner_reason": reason or "Approved by owner",
            "audit_log": audit,
        }

    audit.append(f"Owner REJECTED '{state['protected_action']}'. Reason: {reason or 'Not specified'}")
    return {
        "approval_status": "Rejected",
        "owner_reason": reason or "Owner requested changes before confirming.",
        "audit_log": audit,
    }


def route_after_approval(state: HandoffState) -> str:
    if state.get("approval_status") == "Approved":
        return "project_operations"
    return "rejection_response"


def project_operations_node(state: HandoffState) -> dict[str, Any]:
    """Project Operations Agent: plans implementation & materials ONLY after owner approval."""
    llm = get_chat_model(temperature=0.2)
    prompt = (
        "You are the Project Operations Agent for a Furniture & Interior Design business. "
        "The owner has APPROVED this request. Prepare a short, clear implementation plan "
        "(site measurement check, material list, installation steps) without inventing delivery dates.\n\n"
        f"Requested Work: {state['requested_work']}\n"
        f"Draft Quotation: {state['draft_quotation']}\n"
        f"Owner Note: {state['owner_reason']}"
    )
    ops_plan = llm.invoke(prompt).content.strip()
    audit = list(state.get("audit_log", []))
    audit.append("Project Operations Agent created implementation plan.")

    final_msg = (
        f"Good news! Your request has been approved by our owner.\n\n"
        f"{ops_plan}\n\n"
        f"Our team will confirm exact site visit and delivery dates with you shortly."
    )
    return {
        "operations_plan": ops_plan,
        "final_response": final_msg,
        "audit_log": audit,
    }


def rejection_response_node(state: HandoffState) -> dict[str, Any]:
    """Prepare a polite customer response when the owner rejects or requests changes."""
    reason = state.get("owner_reason", "Additional review is needed.")
    audit = list(state.get("audit_log", []))
    audit.append("Prepared polite customer response for rejected action (no operations executed).")

    final_msg = (
        f"Thank you for your patience. Before we can confirm your {state['protected_action'].lower()}, "
        f"our owner reviewed the request and noted: {reason} "
        f"Please let us know if you would like to adjust the details so we can prepare an updated draft."
    )
    return {
        "operations_plan": "",
        "final_response": final_msg,
        "audit_log": audit,
    }


def build_day7_graph(checkpointer=None):
    """Build and compile the Day 7 Sales -> Approval -> Operations workflow with checkpoints."""
    graph = StateGraph(HandoffState)
    graph.add_node("sales_support", sales_support_node)
    graph.add_node("owner_approval", owner_approval_node)
    graph.add_node("project_operations", project_operations_node)
    graph.add_node("rejection_response", rejection_response_node)

    graph.add_edge(START, "sales_support")
    graph.add_edge("sales_support", "owner_approval")
    graph.add_conditional_edges(
        "owner_approval",
        route_after_approval,
        {
            "project_operations": "project_operations",
            "rejection_response": "rejection_response",
        },
    )
    graph.add_edge("project_operations", END)
    graph.add_edge("rejection_response", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


if __name__ == "__main__":
    app = build_day7_graph()
    config = {"configurable": {"thread_id": "day7_demo_approve"}}
    initial: HandoffState = {
        "customer_message": "I want a modern L-shape sofa and wall-mounted TV unit for my 14x12 ft living room.",
        "customer_details": {
            "name": "Rohan",
            "contact": "9876512345",
            "enquiry_type": "Interior Design",
            "room_type": "Living Room",
            "budget": "1.5 lakhs",
            "style": "Modern",
        },
        "requested_work": "Modern L-shape sofa + Wall-mounted TV unit for 14x12 ft living room",
        "retrieved_info": "",
        "draft_quotation": "",
        "protected_action": "Final quotation",
        "approval_status": "Pending",
        "owner_reason": "",
        "operations_plan": "",
        "final_response": "",
        "audit_log": [],
    }

    print("=== STEP 1: RUN UNTIL OWNER APPROVAL INTERRUPT ===")
    paused = app.invoke(initial, config=config)
    print("Interrupt payload:", paused.get("__interrupt__"))

    print("\n=== STEP 2: OWNER APPROVES & WORKFLOW RESUMES ===")
    resumed = app.invoke(
        Command(resume={"decision": "approve", "reason": "Verified dimensions and material scope."}),
        config=config,
    )
    print("Approval Status:", resumed["approval_status"])
    print("Audit Log:", resumed["audit_log"])
    print("Final Response:\n", resumed["final_response"])
