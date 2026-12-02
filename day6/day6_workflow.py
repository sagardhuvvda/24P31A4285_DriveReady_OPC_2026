"""
Day 6: Workflows, Planning, and LangGraph Router
1. Simple Python if/else router.
2. LangGraph StateGraph workflow using Day 4 tools and Day 5 RAG search.
"""

import sys
from pathlib import Path
from typing import Any, Literal
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm import get_chat_model  # noqa: E402
from Day4.day4_tools import search_catalogue  # noqa: E402
from Day5.day5_rag_memory import search_business_knowledge  # noqa: E402

IntentCategory = Literal[
    "Product question",
    "Design enquiry",
    "New project",
    "Quotation request",
    "Project update",
    "Other",
]


# --- 1. Simple Python if/else Router (Before LangGraph) ---

def simple_if_else_router(message: str) -> str:
    """Basic keyword-based Python router showing the limitation of hard-coded rules."""
    text = message.lower()
    if any(w in text for w in ["price", "quote", "quotation", "estimate", "cost"]):
        return "Quotation request"
    elif any(w in text for w in ["update", "progress", "status"]):
        return "Project update"
    elif any(w in text for w in ["new project", "full home", "2bhk", "3bhk", "renovate"]):
        return "New project"
    elif any(w in text for w in ["design", "modern", "colour", "lighting", "style"]):
        return "Design enquiry"
    elif any(w in text for w in ["sofa", "wardrobe", "bed", "kitchen", "plywood", "material"]):
        return "Product question"
    else:
        return "Other"


# --- 2. LangGraph Shared State & Classifier ---

class WorkflowState(TypedDict):
    customer_message: str
    intent: str
    customer_details: dict[str, Any]
    project_details: dict[str, Any]
    retrieved_info: str
    draft_estimate: str
    approval_status: str
    final_reply: str
    steps_log: list[str]


class IntentClassification(BaseModel):
    intent: IntentCategory = Field(
        description="Choose the single best category for the customer message."
    )


CLASSIFIER_PROMPT = """Classify the customer message into ONE of these exact categories:
- "Product question": asking about sofas, beds, wardrobes, kitchens, materials, or specs.
- "Design enquiry": asking for interior design ideas, styles, colours, lighting, or room planning.
- "New project": starting a new full-room or full-home interior project.
- "Quotation request": asking for price, cost estimate, or quotation.
- "Project update": asking about status or progress of an ongoing project.
- "Other": greetings, unclear messages, or unrelated requests.

Customer message: {message}
"""


def classify_node(state: WorkflowState) -> dict[str, Any]:
    """Classify the customer message using the Groq LLM with structured output."""
    msg = state["customer_message"]
    llm = get_chat_model(temperature=0.0)
    try:
        classifier = llm.with_structured_output(IntentClassification)
        result = classifier.invoke(CLASSIFIER_PROMPT.format(message=msg))
        intent = result.intent
    except Exception:
        intent = simple_if_else_router(msg)

    steps = list(state.get("steps_log", []))
    steps.append(f"classify_node -> intent='{intent}'")
    return {"intent": intent, "steps_log": steps}


def route_by_intent(state: WorkflowState) -> str:
    """Conditional edge mapping the 6 intent categories to workflow nodes."""
    intent = state.get("intent", "Other")
    if intent == "Product question":
        return "product_info"
    if intent in ("Design enquiry", "New project"):
        return "design_enquiry"
    if intent == "Quotation request":
        return "estimate_preparation"
    return "general_support"


# --- 3. Workflow Handler Nodes ---

def product_info_node(state: WorkflowState) -> dict[str, Any]:
    """Use Day 4 catalogue search and Day 5 RAG search to answer product questions."""
    msg = state["customer_message"]
    cat_res = search_catalogue.invoke({"keyword": msg})
    rag_res = search_business_knowledge.invoke({"query": msg})
    combined = f"{cat_res}\n\n{rag_res}"

    llm = get_chat_model(temperature=0.2)
    prompt = (
        "You are a Furniture & Interior Design assistant. Answer the customer's product question "
        "using ONLY the retrieved information below. Always mention the source document if shown, "
        "and never invent prices or delivery dates.\n\n"
        f"Retrieved Info:\n{combined}\n\nCustomer: {msg}"
    )
    reply = llm.invoke(prompt).content.strip()
    steps = list(state.get("steps_log", []))
    steps.append("product_info_node -> searched catalogue & business knowledge")
    return {"retrieved_info": combined, "final_reply": reply, "steps_log": steps}


def design_enquiry_node(state: WorkflowState) -> dict[str, Any]:
    """Collect missing room dimensions, style, furniture needs, and budget for design/new projects."""
    msg = state["customer_message"]
    rag_res = search_business_knowledge.invoke({"query": msg})

    llm = get_chat_model(temperature=0.3)
    prompt = (
        "You are an Interior Design assistant. Acknowledge the customer's design request warmly, "
        "give 2-3 brief ideas if relevant, and ask for any missing details: room dimensions, "
        "preferred style, furniture list, material preference, and approximate budget. "
        "Never invent prices.\n\n"
        f"Reference Notes:\n{rag_res}\n\nCustomer: {msg}"
    )
    reply = llm.invoke(prompt).content.strip()
    steps = list(state.get("steps_log", []))
    steps.append("design_enquiry_node -> collected design requirements")
    return {
        "retrieved_info": rag_res,
        "project_details": {"stage": "Requirements Gathering", "intent": state["intent"]},
        "final_reply": reply,
        "steps_log": steps,
    }


def estimate_preparation_node(state: WorkflowState) -> dict[str, Any]:
    """Prepare a draft estimate placeholder and mark it pending owner approval."""
    msg = state["customer_message"]
    draft = (
        "Draft Estimate Status: Price needs owner confirmation. "
        "Required before binding quote: room dimensions, item list, and material selection."
    )
    reply = (
        "Thank you for your quotation request! Because material rates and custom sizes vary, "
        "our owner confirms all final prices. Could you please share your room dimensions, "
        "required furniture/interior items, preferred materials, and budget so we can prepare "
        "a draft estimate for owner approval?"
    )
    steps = list(state.get("steps_log", []))
    steps.append("estimate_preparation_node -> prepared draft estimate (pending owner approval)")
    return {
        "draft_estimate": draft,
        "approval_status": "Pending Owner Approval",
        "final_reply": reply,
        "steps_log": steps,
    }


def general_support_node(state: WorkflowState) -> dict[str, Any]:
    """Handle Project update and Other/unclear messages politely."""
    msg = state["customer_message"]
    intent = state.get("intent", "Other")
    if intent == "Project update":
        reply = (
            "I can help check on your project update. Could you please share your project reference "
            "or enquiry ID? Our operations team will confirm the latest progress with owner review."
        )
    else:
        reply = (
            "Hello! I am your Furniture & Interior Design assistant. I can help with furniture "
            "options, interior design enquiries, quotations, or project updates. How can I assist you today?"
        )
    steps = list(state.get("steps_log", []))
    steps.append(f"general_support_node -> handled '{intent}'")
    return {"final_reply": reply, "steps_log": steps}


def build_day6_graph():
    """Build and compile the Day 6 LangGraph router workflow."""
    graph = StateGraph(WorkflowState)
    graph.add_node("classify", classify_node)
    graph.add_node("product_info", product_info_node)
    graph.add_node("design_enquiry", design_enquiry_node)
    graph.add_node("estimate_preparation", estimate_preparation_node)
    graph.add_node("general_support", general_support_node)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_by_intent,
        {
            "product_info": "product_info",
            "design_enquiry": "design_enquiry",
            "estimate_preparation": "estimate_preparation",
            "general_support": "general_support",
        },
    )
    graph.add_edge("product_info", END)
    graph.add_edge("design_enquiry", END)
    graph.add_edge("estimate_preparation", END)
    graph.add_edge("general_support", END)

    return graph.compile()


def run_workflow_with_trace(message: str) -> WorkflowState:
    """Run the compiled LangGraph workflow and print each step."""
    app = build_day6_graph()
    initial_state: WorkflowState = {
        "customer_message": message,
        "intent": "",
        "customer_details": {},
        "project_details": {},
        "retrieved_info": "",
        "draft_estimate": "",
        "approval_status": "Not Requested",
        "final_reply": "",
        "steps_log": [],
    }
    final_state = app.invoke(initial_state)
    return final_state


if __name__ == "__main__":
    samples = [
        "I want to design my living room with a modern look.",
        "Which plywood is best for a modular kitchen?",
        "Can I get a quotation for a 3-door wardrobe?",
        "What is the update on my project?",
        "Hello, can you help me?",
    ]
    for s in samples:
        print(f"\n=== Customer: {s} ===")
        print("if/else router:", simple_if_else_router(s))
        out = run_workflow_with_trace(s)
        print("LangGraph Steps:", " -> ".join(out["steps_log"]))
        print("Final Reply:", out["final_reply"])
