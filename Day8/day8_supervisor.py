"""
Day 8: AI Workforce with a Supervisor Agent
Brings together 4 specialist agents under one Supervisor with:
- Fixed validated routing choices
- Strict tool scoping per agent
- Mandatory owner approval gate (cannot be bypassed)
- Max step limit, missing-info handling, and error handling
"""

import sys
from pathlib import Path
from typing import Any, Literal
from typing_extensions import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm import get_chat_model  # noqa: E402
from Day4.day4_tools import (  # noqa: E402
    CustomerEnquiry,
    check_business_hours,
    estimate_material_cost,
    get_product_details,
    save_enquiry_record,
    search_catalogue,
)
from Day5.day5_rag_memory import search_business_knowledge  # noqa: E402

SupervisorRoute = Literal[
    "sales_agent",
    "design_agent",
    "research_agent",
    "owner_approval",
    "operations_agent",
    "FINISH",
]

# Scoped tool lists (each agent only has tools for its own job)
SALES_TOOLS = [check_business_hours]
DESIGN_TOOLS = []  # No drawing tool implemented; must not claim to create professional drawings
RESEARCH_TOOLS = [search_catalogue, get_product_details, search_business_knowledge, estimate_material_cost]
OPERATIONS_TOOLS = []  # Operations plans approved projects only


class TeamState(TypedDict):
    customer_request: str
    customer_details: dict[str, Any]
    project_information: dict[str, Any]
    completed_tasks: list[str]
    agent_results: dict[str, str]
    retrieved_information: str
    draft_estimate: str
    approval_status: str   # "Not Requested", "Pending", "Approved", "Rejected"
    owner_reason: str
    next_agent: str
    step_count: int
    max_steps: int
    final_response: str


class SupervisorDecision(BaseModel):
    next_agent: SupervisorRoute = Field(
        description="Next specialist to run, owner_approval, or FINISH."
    )
    reason: str = Field(description="Short reason for this routing decision.")


def _has_minimum_project_details(details: dict[str, Any]) -> bool:
    """Check if customer provided room dimensions and basic requirements."""
    return bool(details.get("room_dimensions")) and bool(details.get("room_type"))


# --- 1. Specialist Agents ---

def sales_agent_node(state: TeamState) -> dict[str, Any]:
    """Sales & Customer Support Agent: collects requirements and saves enquiry."""
    req = state["customer_request"]
    details = dict(state.get("customer_details", {}))
    completed = list(state.get("completed_tasks", []))
    results = dict(state.get("agent_results", {}))

    if not _has_minimum_project_details(details):
        missing = []
        if not details.get("room_type"):
            missing.append("room type")
        if not details.get("room_dimensions"):
            missing.append("room dimensions")
        if not details.get("budget"):
            missing.append("approximate budget")

        msg = (
            "Sales Agent noted missing customer details: "
            + ", ".join(missing)
            + ". Asked customer for these details before proceeding."
        )
        results["sales_agent"] = msg
        completed.append("sales_agent_missing_info")
        return {
            "completed_tasks": completed,
            "agent_results": results,
            "final_response": (
                "Thank you for reaching out! To help plan your furniture or interior project, "
                f"could you please share your {', '.join(missing)}?"
            ),
        }

    enquiry = CustomerEnquiry(
        customer_name=details.get("name", "Customer"),
        contact=details.get("contact", "Not provided"),
        enquiry_type=details.get("enquiry_type", "Interior Design"),
        room_type=details.get("room_type", "Living Room"),
        requirements=req,
        budget=details.get("budget", "Not specified"),
        preferred_style=details.get("style", "Modern"),
    )
    save_res = save_enquiry_record(enquiry)
    summary = f"Collected requirements for {enquiry.customer_name} ({enquiry.room_type}, {details.get('room_dimensions')}). {save_res['message']}"
    results["sales_agent"] = summary
    completed.append("sales_agent")

    proj = dict(state.get("project_information", {}))
    proj["enquiry_id"] = save_res["enquiry_id"]
    proj["room_type"] = enquiry.room_type
    proj["dimensions"] = details.get("room_dimensions")

    return {
        "project_information": proj,
        "completed_tasks": completed,
        "agent_results": results,
    }


def design_agent_node(state: TeamState) -> dict[str, Any]:
    """Interior Design Support Agent: prepares a draft design brief (no drawing claims)."""
    req = state["customer_request"]
    details = state.get("customer_details", {})
    llm = get_chat_model(temperature=0.3)

    prompt = (
        "[ROLE] You are an Interior Design Support Agent for an Indian Furniture & Interior Design business.\n"
        "[RULES]\n"
        "- Communicate in polite, natural Indian English.\n"
        "- Keep your response between 50 and 100 words.\n"
        "- Give concise layout, colour palette, and lighting suggestions.\n"
        "- Politely ask if the customer has any preferred colours, materials, or budget details to add.\n"
        "- IMPORTANT: Do NOT claim to create CAD/2D/3D professional drawings, and do NOT invent prices.\n\n"
        f"Customer Request: {req}\nCustomer Details: {details}"
    )
    brief = llm.invoke(prompt).content.strip()

    completed = list(state.get("completed_tasks", []))
    completed.append("design_agent")
    results = dict(state.get("agent_results", {}))
    results["design_agent"] = brief
    return {"completed_tasks": completed, "agent_results": results}


def research_agent_node(state: TeamState) -> dict[str, Any]:
    """Product & Materials Research Agent: searches catalogue and RAG docs, prepares draft estimate."""
    req = state["customer_request"]
    cat_info = search_catalogue.invoke({"keyword": req})
    rag_info = search_business_knowledge.invoke({"query": req})
    combined = f"{cat_info}\n\n{rag_info}"

    draft_estimate = (
        "Draft Estimate (Verified Rates Only):\n"
        "- No fixed material or product rates are confirmed in system records.\n"
        "- Status: Price needs owner confirmation."
    )

    completed = list(state.get("completed_tasks", []))
    completed.append("research_agent")
    results = dict(state.get("agent_results", {}))
    results["research_agent"] = "Searched sample catalogue and approved business documents."
    return {
        "retrieved_information": combined,
        "draft_estimate": draft_estimate,
        "completed_tasks": completed,
        "agent_results": results,
    }


def owner_approval_node(state: TeamState) -> dict[str, Any]:
    """Mandatory Human Approval Gate before any Operations work."""
    payload = {
        "action_requiring_approval": "Approve Draft Design, Estimate & Start Operations",
        "customer_details": state.get("customer_details", {}),
        "project_information": state.get("project_information", {}),
        "draft_estimate": state.get("draft_estimate", ""),
        "design_brief": state.get("agent_results", {}).get("design_agent", "")[:350],
        "options": ["approve", "reject"],
    }
    decision_data = interrupt(payload)
    decision = str(decision_data.get("decision", "reject")).strip().lower()
    reason = str(decision_data.get("reason", "")).strip()

    completed = list(state.get("completed_tasks", []))
    completed.append("owner_approval")
    results = dict(state.get("agent_results", {}))

    if decision == "approve":
        results["owner_approval"] = f"Approved by owner. Note: {reason or 'None'}"
        return {
            "approval_status": "Approved",
            "owner_reason": reason or "Approved",
            "completed_tasks": completed,
            "agent_results": results,
        }

    results["owner_approval"] = f"Rejected by owner. Reason: {reason or 'Not specified'}"
    return {
        "approval_status": "Rejected",
        "owner_reason": reason or "Owner requested changes.",
        "completed_tasks": completed,
        "agent_results": results,
    }


def operations_agent_node(state: TeamState) -> dict[str, Any]:
    """Project Operations Agent: runs ONLY when approval_status == 'Approved'."""
    if state.get("approval_status") != "Approved":
        raise PermissionError("Safety Violation: Operations cannot run without owner approval.")

    proj = dict(state.get("project_information", {}))
    proj["implementation_status"] = "Approved - Ready for Site Verification & Material Planning"

    completed = list(state.get("completed_tasks", []))
    completed.append("operations_agent")
    results = dict(state.get("agent_results", {}))
    results["operations_agent"] = (
        f"Project {proj.get('enquiry_id', 'N/A')} scheduled for site verification, "
        "material procurement planning, and installation tracking (dates to be confirmed by owner)."
    )
    return {
        "project_information": proj,
        "completed_tasks": completed,
        "agent_results": results,
    }


# --- 2. Supervisor Agent & Safety Guard ---

def supervisor_node(state: TeamState) -> dict[str, Any]:
    """Supervisor decides the next specialist or FINISH, enforcing step limits and workflow order."""
    step = state.get("step_count", 0) + 1
    max_steps = state.get("max_steps", 8)
    completed = state.get("completed_tasks", [])

    if step > max_steps:
        return {
            "step_count": step,
            "next_agent": "FINISH",
            "final_response": "Reached maximum workflow steps. Our team will review and follow up with you.",
        }

    # Stop immediately if sales found missing required customer info
    if "sales_agent_missing_info" in completed:
        return {"step_count": step, "next_agent": "FINISH"}

    # If owner rejected, finish politely without calling operations
    if state.get("approval_status") == "Rejected":
        reason = state.get("owner_reason", "Additional review needed.")
        return {
            "step_count": step,
            "next_agent": "FINISH",
            "final_response": (
                f"Thank you for your enquiry. Our owner reviewed the draft and noted: {reason} "
                "Please let us know how you would like to proceed."
            ),
        }

    # Deterministic + LLM-assisted supervisor decision over fixed choices
    if "sales_agent" not in completed:
        next_choice = "sales_agent"
    elif "design_agent" not in completed and any(
        w in state["customer_request"].lower() for w in ["design", "interior", "living", "bedroom", "kitchen", "2bhk", "3bhk", "modern"]
    ):
        next_choice = "design_agent"
    elif "research_agent" not in completed:
        next_choice = "research_agent"
    elif state.get("approval_status") != "Approved":
        next_choice = "owner_approval"
    elif "operations_agent" not in completed:
        next_choice = "operations_agent"
    else:
        next_choice = "FINISH"

    if next_choice == "FINISH":
        results = state.get("agent_results", {})
        final_reply = (
            "Here is your complete project update:\n\n"
            f"1. Sales & Enquiry: {results.get('sales_agent', 'Recorded')}\n"
            f"2. Design Brief:\n{results.get('design_agent', 'Not requested')}\n\n"
            f"3. Draft Estimate: {state.get('draft_estimate', 'Price needs owner confirmation.')}\n"
            f"4. Owner Approval: {state.get('approval_status')}\n"
            f"5. Operations Update: {results.get('operations_agent', 'Pending')}"
        )
        return {"step_count": step, "next_agent": "FINISH", "final_response": final_reply}

    return {"step_count": step, "next_agent": next_choice}


def route_from_supervisor(state: TeamState) -> str:
    """
    Validated routing function with HARD safety guard:
    Supervisor can NEVER route to operations_agent unless approval_status == 'Approved'.
    """
    choice = state.get("next_agent", "FINISH")
    allowed = {"sales_agent", "design_agent", "research_agent", "owner_approval", "operations_agent", "FINISH"}
    if choice not in allowed:
        return END

    # Hard safety guard against approval bypass
    if choice == "operations_agent" and state.get("approval_status") != "Approved":
        return "owner_approval"

    if choice == "FINISH":
        return END
    return choice


def build_day8_graph(checkpointer=None):
    """Build and compile the Day 8 Supervisor Multi-Agent Graph."""
    graph = StateGraph(TeamState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("sales_agent", sales_agent_node)
    graph.add_node("design_agent", design_agent_node)
    graph.add_node("research_agent", research_agent_node)
    graph.add_node("owner_approval", owner_approval_node)
    graph.add_node("operations_agent", operations_agent_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "sales_agent": "sales_agent",
            "design_agent": "design_agent",
            "research_agent": "research_agent",
            "owner_approval": "owner_approval",
            "operations_agent": "operations_agent",
            END: END,
        },
    )

    for specialist in ["sales_agent", "design_agent", "research_agent", "owner_approval", "operations_agent"]:
        graph.add_edge(specialist, "supervisor")

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


if __name__ == "__main__":
    app = build_day8_graph()
    cfg = {"configurable": {"thread_id": "day8_living_room_demo"}}
    initial: TeamState = {
        "customer_request": "I want a complete modern living room interior with an L-shape sofa and TV unit.",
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

    print("=== RUNNING DAY 8 END-TO-END LIVING ROOM DEMO ===")
    paused = app.invoke(initial, config=cfg)
    print("Paused for Owner Approval:", paused.get("__interrupt__"))

    done = app.invoke(
        Command(resume={"decision": "approve", "reason": "Approved for site verification."}),
        config=cfg,
    )
    print("\nCompleted Tasks:", done["completed_tasks"])
    print("\nFinal Customer Update:\n", done["final_response"])
