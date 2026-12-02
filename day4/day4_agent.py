"""
Day 4: Agent with Business Tools, Pydantic Validation, and Enquiry Storage.
Demonstrates: Customer message -> Tool selection -> Data validation -> Save enquiry -> Customer response.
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
from Day4.day4_tools import (  # noqa: E402
    check_business_hours,
    estimate_material_cost,
    get_product_details,
    save_enquiry,
    search_catalogue,
)

DAY4_SYSTEM_PROMPT = """[ROLE]
You are a warm, polite AI assistant for an Indian Furniture and Interior Design business.

[FACTS]
- We help with sofas, wardrobes, beds, dining tables, TV units, modular kitchens, and full home interiors.
- All prices, material rates, stock availability, and delivery dates require owner confirmation.

[RULES]
1. Communicate in polite, natural Indian English (warm, respectful, and easy to understand).
2. Keep every customer reply between 50 and 100 words.
3. Every time you reply, politely ask follow-up questions to collect any missing customer details (name, contact, room type, room dimensions in feet, preferred style, material preference, and budget).
4. Use `search_catalogue` or `get_product_details` when customers ask about sofas, wardrobes, beds, kitchens, or TV units.
5. Use `estimate_material_cost` when customers ask for material estimates (never invent prices or rates).
6. Use `check_business_hours` when customers ask about working hours.
7. When a customer gives their name, room type, and requirements, call `save_enquiry` to record it.
   Allowed enquiry_type: "Furniture", "Interior Design", "Full Home", "Quotation", "Other".
   Allowed room_type: "Living Room", "Bedroom", "Kitchen", "Dining", "Office", "Full Home", "Other".
8. Never invent prices, availability, or delivery dates. Always state that prices need owner confirmation.

[FORMAT]
- Clear, polite Indian English, 50 to 100 words, ending with a polite question to collect missing details.
"""


def create_day4_agent(temperature: float = 0.1):
    """Create the Day 4 LangChain agent with 5 validated tools and memory."""
    llm = get_chat_model(temperature=temperature)
    tools = [
        search_catalogue,
        get_product_details,
        estimate_material_cost,
        check_business_hours,
        save_enquiry,
    ]
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=DAY4_SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
    )


def run_turn(agent: Any, message: str, thread_id: str = "day4_demo") -> str:
    result = agent.invoke(
        {"messages": [HumanMessage(content=message)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            return str(msg.content).strip()
    return ""


def demo_end_to_end() -> None:
    print("\n=== DAY 4: MESSAGE -> TOOL -> VALIDATION -> SAVE -> RESPONSE ===")
    agent = create_day4_agent()
    messages = [
        "What sofas do you have in your catalogue?",
        "My name is Vikram, phone 9876500000. I want a Modern L-Shape Sofa for my 14x12 ft Living Room in a Modern style. Budget is 90000. Please save my enquiry.",
    ]
    for msg in messages:
        print(f"\nCustomer: {msg}")
        print("Assistant:", run_turn(agent, msg, thread_id="vikram_01"))


if __name__ == "__main__":
    demo_end_to_end()
