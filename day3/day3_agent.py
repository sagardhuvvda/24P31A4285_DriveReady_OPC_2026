"""
Day 3: First AI Agent Using LangChain & Groq
Includes:
- Model connection imported from root llm.py
- Simple LCEL chain (prompt | llm | StrOutputParser)
- AI Agent with 4 pillars: Model, Instructions, Tools, Memory
- Prompt before vs. after comparison
- Evaluation against Day3/tests.csv
"""

import csv
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm import get_chat_model  # noqa: E402

# Sample data (clearly labelled for testing only)
SAMPLE_WARDROBE_OPTIONS = {
    "sliding": "Sliding Door Wardrobe (2 or 3 doors) - Plywood or HDHMR with laminate/acrylic finish.",
    "hinged": "Hinged Door Wardrobe (2, 3, or 4 doors) - Plywood with laminate or veneer finish.",
    "walk_in": "Custom Walk-in Wardrobe - Planned to room dimensions; materials confirmed by owner.",
}

SAMPLE_LIVING_ROOM_OPTIONS = {
    "sofa": "Modern L-Shape Sofa or 3+1+1 Sofa Set (fabric, velvet, or leatherette).",
    "tv_unit": "Wall-mounted or floor-standing TV Unit with closed storage.",
    "coffee_table": "Wooden or engineered-wood Coffee Table matching your sofa style.",
}


@tool
def get_wardrobe_options(style_or_type: str = "") -> str:
    """Look up sample wardrobe types and material options for a customer enquiry."""
    key = style_or_type.strip().lower()
    for name, desc in SAMPLE_WARDROBE_OPTIONS.items():
        if key and key in name:
            return f"[Sample Data] {desc} Final pricing requires owner confirmation."
    all_opts = "\n".join(f"- {k}: {v}" for k, v in SAMPLE_WARDROBE_OPTIONS.items())
    return f"[Sample Data] Wardrobe options:\n{all_opts}\nFinal pricing requires owner confirmation."


@tool
def get_living_room_options(item: str = "") -> str:
    """Look up sample living room furniture options (sofa, tv_unit, coffee_table)."""
    key = item.strip().lower()
    for name, desc in SAMPLE_LIVING_ROOM_OPTIONS.items():
        if key and key in name:
            return f"[Sample Data] {desc} Final pricing requires owner confirmation."
    all_opts = "\n".join(f"- {k}: {v}" for k, v in SAMPLE_LIVING_ROOM_OPTIONS.items())
    return f"[Sample Data] Living room options:\n{all_opts}\nFinal pricing requires owner confirmation."


# --- Prompts for Before vs. After Comparison ---
BASIC_PROMPT = (
    "You are a furniture assistant. Answer the customer question politely."
)

IMPROVED_AGENT_PROMPT = """You are a friendly, careful AI assistant for a Furniture and Interior Design business.

Your 4 core rules:
1. Use your tools (`get_wardrobe_options`, `get_living_room_options`) when customers ask about wardrobes or living room furniture.
2. For wardrobe enquiries, check if these 6 details are provided:
   - Wardrobe dimensions
   - Number of doors
   - Preferred material
   - Colour preference
   - Storage requirements (hanging space, drawers, shelves)
   - Budget
   If any are missing, politely ask for the missing details instead of guessing.
3. Never invent prices, stock availability, or delivery dates. Always say that pricing, availability, and delivery dates require owner confirmation.
4. Keep replies clear, warm, and concise in simple English.
"""


def create_simple_chain(system_prompt: str = IMPROVED_AGENT_PROMPT, temperature: float = 0.2):
    """Create a simple LangChain LCEL chain with memory placeholder."""
    llm = get_chat_model(temperature=temperature)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def create_furniture_agent(temperature: float = 0.2):
    """Create a LangChain/LangGraph agent with Model, Instructions, Tools, and Memory."""
    llm = get_chat_model(temperature=temperature)
    tools = [get_wardrobe_options, get_living_room_options]
    memory = InMemorySaver()
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=IMPROVED_AGENT_PROMPT,
        checkpointer=memory,
    )
    return agent


def ask_agent(agent: Any, user_message: str, thread_id: str = "default") -> str:
    """Send a message to the agent within a persistent thread_id."""
    result = agent.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    messages = result.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            return str(msg.content).strip()
    return ""


def compare_prompt_improvement() -> None:
    """Compare output before (basic prompt) and after (improved prompt)."""
    test_q = "I want a wardrobe for my bedroom. How much will it cost?"
    basic_chain = create_simple_chain(BASIC_PROMPT, temperature=0.2)
    improved_chain = create_simple_chain(IMPROVED_AGENT_PROMPT, temperature=0.2)

    print("\n=== PROMPT COMPARISON (BEFORE vs AFTER) ===")
    print("Customer:", test_q)
    print("\n[BEFORE - Basic Prompt]:")
    print(basic_chain.invoke({"history": [], "question": test_q}))
    print("\n[AFTER - Improved Prompt]:")
    print(improved_chain.invoke({"history": [], "question": test_q}))


def evaluate_tests_csv(csv_path: Path | None = None) -> dict[str, Any]:
    """Run all test cases in Day3/tests.csv against the agent and return pass rate."""
    if csv_path is None:
        csv_path = Path(__file__).resolve().parent / "tests.csv"

    agent = create_furniture_agent(temperature=0.1)
    passed = 0
    total = 0
    details = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            msg = row["customer_message"]
            expected_tokens = [t.strip().lower() for t in row["must_include_any"].split("|")]
            reply = ask_agent(agent, msg, thread_id=f"eval_{row['id']}")
            lowered = reply.lower()
            ok = any(tok in lowered for tok in expected_tokens)
            if ok:
                passed += 1
            details.append({"id": row["id"], "category": row["category"], "passed": ok, "reply": reply})

    pass_rate = (passed / total * 100) if total else 0.0
    return {"passed": passed, "total": total, "pass_rate": pass_rate, "details": details}


def demo_wardrobe_multiturn() -> None:
    """Demonstrate a multi-step wardrobe enquiry with memory."""
    print("\n=== MULTI-STEP WARDROBE ENQUIRY DEMO ===")
    agent = create_furniture_agent(temperature=0.2)
    thread = "wardrobe_demo_1"

    turns = [
        "I want a wardrobe for my bedroom.",
        "The wall space is 7 feet wide by 7 feet tall, 3 sliding doors, plywood in matte white, with hanging space and 2 drawers. Budget is 70000.",
    ]
    for msg in turns:
        print(f"\nCustomer: {msg}")
        print("Agent:", ask_agent(agent, msg, thread_id=thread))


if __name__ == "__main__":
    compare_prompt_improvement()
    demo_wardrobe_multiturn()
    report = evaluate_tests_csv()
    print(f"\n=== EVALUATION REPORT: {report['passed']}/{report['total']} passed ({report['pass_rate']:.1f}%) ===")
