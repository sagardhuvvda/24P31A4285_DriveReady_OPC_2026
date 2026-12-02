"""
Day 5: Agent combining Short-Term Memory (thread_id), Long-Term Preferences, and RAG Search.
"""

import sys
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm import get_chat_model  # noqa: E402
from Day5.day5_rag_memory import (  # noqa: E402
    get_customer_preferences,
    refresh_knowledge_base,
    save_customer_preferences,
    search_business_knowledge,
)

DAY5_SYSTEM_PROMPT = """[ROLE]
You are a warm, polite AI assistant for an Indian Furniture and Interior Design business.

[FACTS]
- Approved furniture, material, and FAQ details live in our business documents.
- Exact prices, material rates, and delivery dates are always confirmed by the owner.

[RULES]
1. Communicate in polite, natural Indian English.
2. Keep every customer reply between 50 and 100 words.
3. Every time you reply, politely ask follow-up questions to collect missing customer details (room dimensions, style, material preference, or budget).
4. Whenever a customer asks about products, materials, site visits, quotations, warranty, or policies,
   you MUST call `search_business_knowledge` before answering.
5. Always mention the source document filename (e.g., `sample_materials_guide.md`) when answering from documents.
6. If the answer is not in the retrieved documents, say clearly: "Our team will confirm this for you."
7. Never invent prices, material rates, stock availability, or delivery dates.
"""


def create_day5_agent(temperature: float = 0.1):
    """Ensure RAG index is ready and return the Day 5 agent with short-term memory."""
    refresh_knowledge_base()
    llm = get_chat_model(temperature=temperature)
    return create_agent(
        model=llm,
        tools=[search_business_knowledge],
        system_prompt=DAY5_SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
    )


def ask_day5_agent(
    agent: Any,
    message: str,
    thread_id: str,
    customer_id: str | None = None,
) -> str:
    """Send a message with short-term thread_id and optional long-term preference context."""
    pref_context = ""
    if customer_id:
        prefs = get_customer_preferences(customer_id)
        if prefs:
            pref_context = f"\n[Saved Customer Preferences: {prefs}]\n"

    full_msg = f"{pref_context}{message}" if pref_context else message
    result = agent.invoke(
        {"messages": [HumanMessage(content=full_msg)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            return str(msg.content).strip()
    return ""


if __name__ == "__main__":
    chunks = refresh_knowledge_base()
    print(f"Indexed {chunks} document chunks into ChromaDB.")

    save_customer_preferences(
        "cust_priya",
        {
            "preferred_interior_style": "Modern Minimalist",
            "room_type": "Kitchen",
            "budget_range": "2-3 lakhs",
            "material_preferences": ["Marine Plywood", "Matte Laminate"],
        },
    )

    agent = create_day5_agent()
    q = "Which plywood is better for a modular kitchen and how are quotations prepared?"
    print("\nCustomer:", q)
    print("Assistant:", ask_day5_agent(agent, q, thread_id="priya_t1", customer_id="cust_priya"))
