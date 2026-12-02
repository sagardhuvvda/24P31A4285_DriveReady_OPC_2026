"""
Interactive Dual-Face Entry Point for the Furniture & Interior Design AI Workforce.
Supports:
1. Customer Face: Natural, polite multi-turn chat in Indian English (50-100 words)
   powered by openai/gpt-oss-120b. No robotic form inputs!
2. Owner Face: Review pending approvals (approve/reject with reason), view saved enquiries,
   refresh business documents, or ask owner-side operational queries.
"""

import csv
import json
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from config import ENQUIRIES_CSV
from Day4.day4_tools import check_business_hours, get_product_details, search_catalogue
from Day5.day5_rag_memory import refresh_knowledge_base, search_business_knowledge
from Day8.day8_supervisor import TeamState, build_day8_graph
from llm import get_chat_model

# Shared compiled graphs with in-memory checkpoints
WORKFORCE_APP = build_day8_graph()
PENDING_THREADS: dict[str, dict] = {}

CUSTOMER_CHAT_PROMPT = """[ROLE]
You are a warm, polite AI Sales & Interior Design Assistant for an Indian Furniture and Interior Design business.

[FACTS]
- We help with sofas, wardrobes, beds, dining tables, TV units, modular kitchens, and full home interiors.
- All prices, material rates, stock availability, and delivery dates require owner confirmation.

[RULES]
1. Communicate in polite, natural Indian English.
2. Keep every reply between 50 and 100 words.
3. Always greet the customer warmly and politely ask follow-up questions to collect missing details
   (name, room type, room dimensions in feet, preferred style, material preference, and approximate budget).
4. Use `search_catalogue`, `get_product_details`, `search_business_knowledge`, or `check_business_hours` when needed.
5. Never invent prices, material rates, stock availability, or delivery dates.
"""

_CUSTOMER_CHAT_AGENT = None


def _get_customer_chat_agent():
    global _CUSTOMER_CHAT_AGENT
    if _CUSTOMER_CHAT_AGENT is None:
        _CUSTOMER_CHAT_AGENT = create_agent(
            model=get_chat_model(temperature=0.3),
            tools=[search_catalogue, get_product_details, search_business_knowledge, check_business_hours],
            system_prompt=CUSTOMER_CHAT_PROMPT,
            checkpointer=InMemorySaver(),
        )
    return _CUSTOMER_CHAT_AGENT


def chat_with_customer(thread_id: str, user_message: str) -> str:
    """Have a natural multi-turn conversation with the customer."""
    agent = _get_customer_chat_agent()
    result = agent.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            return str(msg.content).strip()
    return "Namaste! How may I help you with your furniture or interior design needs today?"


def extract_details_from_chat(chat_log: list[dict[str, str]]) -> dict:
    """Extract structured customer details from natural chat messages for Owner review."""
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in chat_log)
    llm = get_chat_model(temperature=0.0)
    prompt = (
        "Extract customer enquiry details from this conversation as valid JSON with keys:\n"
        '{"name": str|null, "room_type": "Living Room"|"Bedroom"|"Kitchen"|"Dining"|"Office"|"Full Home"|"Other", '
        '"room_dimensions": str|null, "budget": str|null, "style": str|null, "summary": str}\n'
        "Use null if not provided — never guess.\n\n"
        f"Conversation:\n{transcript}"
    )
    try:
        raw = llm.invoke(prompt).content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        return json.loads(raw)
    except Exception:
        return {"summary": transcript}


def start_customer_request(
    thread_id: str,
    customer_request: str,
    customer_details: dict | None = None,
) -> dict:
    """Send a completed customer requirement to the Day 8 Supervisor Workforce."""
    state: TeamState = {
        "customer_request": customer_request,
        "customer_details": customer_details or {},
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
    cfg = {"configurable": {"thread_id": thread_id}}
    result = WORKFORCE_APP.invoke(state, config=cfg)

    if "__interrupt__" in result:
        PENDING_THREADS[thread_id] = result["__interrupt__"][0].value
    return result


def submit_owner_decision(thread_id: str, decision: str, reason: str) -> dict:
    """Resume a paused customer request with the owner's approve/reject decision and note."""
    cfg = {"configurable": {"thread_id": thread_id}}
    clean_decision = "approve" if decision.strip().lower().startswith("a") else "reject"
    resumed = WORKFORCE_APP.invoke(
        Command(resume={"decision": clean_decision, "reason": reason.strip()}),
        config=cfg,
    )
    PENDING_THREADS.pop(thread_id, None)
    return resumed


def owner_assistant_query(owner_prompt: str) -> str:
    """Answer an owner-side query using saved enquiries and business context."""
    enquiries_preview = "No saved enquiries yet."
    if ENQUIRIES_CSV.exists():
        with open(ENQUIRIES_CSV, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) > 1:
            enquiries_preview = "\n".join(", ".join(r) for r in rows[-6:])

    llm = get_chat_model(temperature=0.2)
    prompt = (
        "You are an assistant helping the Furniture & Interior Design business OWNER.\n"
        "Answer the owner's question clearly using the recent enquiries below.\n\n"
        f"Recent Enquiries:\n{enquiries_preview}\n\n"
        f"Owner Question: {owner_prompt}"
    )
    return llm.invoke(prompt).content.strip()


def _customer_face(turn_counter: int) -> None:
    chat_thread = f"chat_{turn_counter}"
    wf_thread = f"customer_{turn_counter}"
    chat_log: list[dict[str, str]] = []

    print("\n--- CUSTOMER CHAT (type 'submit' to send to Owner, or 'back' to return) ---")
    while True:
        customer_msg = input("\nCustomer: ").strip()
        if not customer_msg:
            continue
        if customer_msg.lower() == "back":
            return
        if customer_msg.lower() == "submit":
            if not chat_log:
                print("Please chat with the assistant first before submitting.")
                continue
            extracted = extract_details_from_chat(chat_log)
            summary = extracted.pop("summary", None) or chat_log[-1]["content"]
            result = start_customer_request(wf_thread, summary, extracted)
            if "__interrupt__" in result:
                print(f"\n[Enquiry sent to Owner for Approval | Thread ID: {wf_thread}]")
                print("Switch to 'Work as Owner' (Option 2) to approve or reject.")
            else:
                print("\nAssistant:", result.get("final_response", ""))
            return

        reply = chat_with_customer(chat_thread, customer_msg)
        chat_log.append({"role": "Customer", "content": customer_msg})
        chat_log.append({"role": "Assistant", "content": reply})
        print(f"\nAssistant: {reply}")


def _owner_face() -> None:
    print("\n--- OWNER FACE ---")
    print("a) Review pending customer approvals")
    print("b) Ask an owner query (about enquiries / operations)")
    print("c) Refresh business documents index (RAG)")
    sub = input("Choose (a/b/c): ").strip().lower()

    if sub == "a":
        if not PENDING_THREADS:
            print("No pending approvals right now.")
            return
        for tid, payload in list(PENDING_THREADS.items()):
            print(f"\nPending Thread: {tid}")
            print("Action:", payload.get("action_requiring_approval"))
            print("Customer Details:", payload.get("customer_details"))
            print("Draft Estimate:", payload.get("draft_estimate"))
            print("Design Brief Preview:", payload.get("design_brief"))

            decision = input("Owner decision (approve/reject): ").strip() or "approve"
            reason = input("Owner note / reason / confirmed rate note: ").strip() or "Reviewed by owner."
            done = submit_owner_decision(tid, decision, reason)
            print("\n[Updated Customer Response Sent]")
            print(done.get("final_response", ""))

    elif sub == "b":
        q = input("Enter your owner query: ").strip()
        if q:
            print("\nOwner Assistant:")
            print(owner_assistant_query(q))

    elif sub == "c":
        count = refresh_knowledge_base()
        print(f"Refreshed knowledge base: indexed {count} document chunks.")
    else:
        print("Invalid owner option.")


def main() -> None:
    print("============================================================")
    print("  Furniture & Interior Design AI Workforce (Dual-Face CLI)  ")
    print("============================================================")
    turn_counter = 1

    while True:
        print(f"\nPending Owner Approvals: {len(PENDING_THREADS)}")
        print("1. Chat as Customer")
        print("2. Work as Owner")
        print("3. Exit")
        choice = input("Select mode (1/2/3): ").strip()

        if choice == "1":
            _customer_face(turn_counter)
            turn_counter += 1
        elif choice == "2":
            _owner_face()
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
