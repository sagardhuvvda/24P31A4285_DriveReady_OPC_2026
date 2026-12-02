"""
Day 2: Prompts, Multi-Turn Memory (by Conversation ID), and Structured JSON Extraction
Builds on Day 1's Groq client connection.
"""

import json
import sys
from pathlib import Path
from typing import Any

from groq import APIConnectionError, AuthenticationError, RateLimitError

# Allow importing Day 1's Groq client setup without duplicating code
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Day1.day1_assistant import DEFAULT_MODEL, get_groq_client  # noqa: E402

MAX_TURNS = 8  # Keep last 8 messages (4 user + 4 assistant turns)

# Sample catalogue dictionary (clearly labelled as sample data)
SAMPLE_CATALOGUE: dict[str, dict[str, str]] = {
    "Modern L-Shape Sofa": {
        "category": "Sofas",
        "material_options": "Fabric, Velvet, Leatherette",
        "style": "Modern",
        "price": "Needs owner confirmation",
    },
    "Sliding 3-Door Wardrobe": {
        "category": "Wardrobes",
        "material_options": "Plywood with Laminate or Acrylic finish",
        "style": "Contemporary",
        "price": "Needs owner confirmation",
    },
    "L-Shape Modular Kitchen": {
        "category": "Kitchen",
        "material_options": "Marine Plywood / HDHMR with Matte or Gloss Laminate",
        "style": "Modern",
        "price": "Needs owner confirmation",
    },
    "Queen Storage Bed": {
        "category": "Bedroom Furniture",
        "material_options": "Engineered Wood / Solid Wood",
        "style": "Minimalist",
        "price": "Needs owner confirmation",
    },
}

SYSTEM_PROMPT_TEMPLATE = """You are a warm, professional AI assistant for a Furniture and Interior Design business.

[ROLE]
Help customers with furniture selection, interior design ideas, and project enquiries.

[BEHAVIOUR & LIMITATIONS]
1. Never invent a business name, address, phone number, price, material rate, stock availability, or delivery date.
2. Never guess missing customer details. If room dimensions, budget, or style are missing, politely ask for them.
3. Keep answers clear, friendly, and naturally human-written in simple English.
4. Use the sample catalogue below only as reference examples (never quote prices).

[SAMPLE CATALOGUE FOR TESTING]
{catalogue_json}

[EXAMPLE CONVERSATIONS]
Customer: "I want a wardrobe for my bedroom."
Assistant: "I would be happy to help you with a bedroom wardrobe! Could you share your room or wall dimensions, how many doors you prefer, your preferred material/colour, and your approximate budget?"

Customer: "How much does an L-shape sofa cost?"
Assistant: "We offer L-shape sofas in fabric, velvet, and leatherette finishes. Exact pricing depends on size and material, and our owner confirms all final prices. Could you share your living room size and preferred style so we can prepare an enquiry?"
"""

EXTRACTION_PROMPT_TEMPLATE = """Extract structured customer enquiry details from the conversation below.
Return ONLY valid JSON with these exact keys (use null if not mentioned — NEVER guess):
{{
  "customer_name": string or null,
  "contact_details": string or null,
  "enquiry_type": string or null,
  "room_type": string or null,
  "room_dimensions": string or null,
  "preferred_interior_style": string or null,
  "budget": string or null,
  "location": string or null,
  "furniture_requirements": list of strings,
  "material_preferences": list of strings,
  "missing_details": list of strings,
  "next_recommended_step": string
}}

Conversation:
{conversation_text}
"""


class ConversationManager:
    """Keeps separate conversation histories and extracted profiles per conversation_id."""

    def __init__(self) -> None:
        self.conversations: dict[str, list[dict[str, str]]] = {}

    def get_history(self, conversation_id: str) -> list[dict[str, str]]:
        return self.conversations.get(conversation_id, [])

    def chat(self, conversation_id: str, user_message: str, temperature: float = 0.3) -> str:
        """Send a message inside a specific conversation_id and remember the turn."""
        if not user_message or not user_message.strip():
            return "Please share a question or requirement so I can help you."

        client = get_groq_client()
        history = self.conversations.setdefault(conversation_id, [])

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            catalogue_json=json.dumps(SAMPLE_CATALOGUE, indent=2)
        )
        recent_history = history[-MAX_TURNS:]
        messages = (
            [{"role": "system", "content": system_prompt}]
            + recent_history
            + [{"role": "user", "content": user_message}]
        )

        try:
            response = client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=350,
            )
            reply = (response.choices[0].message.content or "").strip()
            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": reply})
            return reply
        except AuthenticationError:
            return "Authentication error: please check GROQ_API_KEY in .env."
        except RateLimitError:
            return "We are receiving many requests right now. Please try again shortly."
        except APIConnectionError:
            return "Connection error: please check your internet connection."
        except Exception as exc:
            return f"Unexpected error: {exc}"

    def extract_customer_info(self, conversation_id: str) -> dict[str, Any]:
        """Extract structured JSON customer information from a conversation."""
        history = self.get_history(conversation_id)
        if not history:
            return {"error": "No conversation found for this ID."}

        conversation_text = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in history
        )
        prompt = EXTRACTION_PROMPT_TEMPLATE.format(conversation_text=conversation_text)

        client = get_groq_client()
        try:
            response = client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=1000,
            )
            raw = (response.choices[0].message.content or "{}").strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"error": "Could not parse JSON from model response."}
        except Exception as exc:
            return {"error": f"Extraction failed: {exc}"}


REALISTIC_TEST_QUESTIONS: list[str] = [
    "Hi, I am Sneha. I need a modern L-shape sofa for my living room.",
    "Can you suggest furniture for a 10x10 ft small bedroom?",
    "We are renovating our 2BHK flat in Hyderabad and want full home interiors.",
    "I need a modular kitchen in matte grey finish. Budget is around 2.5 lakhs.",
    "Do you make custom wooden dining tables for 6 people?",
    "What is the price of your Sliding 3-Door Wardrobe?",
    "I want a study table and bookshelf for my son's room.",
    "Can you suggest warm lighting and wall colours for a minimalist bedroom?",
    "I need a TV unit with hidden storage for a 12x15 ft living room.",
    "When can you deliver a queen storage bed?",
]


def run_demo() -> None:
    manager = ConversationManager()

    print("\n=== MULTI-TURN CONVERSATION (ID: cust_101) ===")
    turns = [
        "Hi, I am Rahul from Pune. I want to design my living room in a modern style.",
        "The room is 14x12 feet. I need an L-shape sofa in fabric and a TV unit. Budget is 1.5 lakhs.",
    ]
    for msg in turns:
        print(f"Customer: {msg}")
        print("Assistant:", manager.chat("cust_101", msg))

    print("\n=== SEPARATE CONVERSATION (ID: cust_102) ===")
    print("Customer: What is my name and room size?")
    print("Assistant:", manager.chat("cust_102", "What is my name and room size?"))

    print("\n=== EXTRACTED STRUCTURED JSON (ID: cust_101) ===")
    info = manager.extract_customer_info("cust_101")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    run_demo()
