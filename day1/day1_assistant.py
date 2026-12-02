"""
Day 1: First Working AI Assistant for Furniture & Interior Design Business
Uses the Groq Python SDK with GROQ_API_KEY loaded from .env.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq, AuthenticationError, APIConnectionError, RateLimitError

# Load .env from the project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_MODEL = "openai/gpt-oss-120b"

# Clearly labelled SAMPLE business info for testing only
SAMPLE_BUSINESS_INFO = """
[SAMPLE DATA FOR TESTING ONLY]
- Services Offered (Sample): Sofas & sofa sets, bedroom furniture, wardrobes, dining tables,
  TV units, study tables, modular kitchens, living room & bedroom interior design, lighting & colour advice.
- Pricing Policy: No fixed prices are listed here. All prices and material rates require owner confirmation.
- Availability & Delivery: Stock availability and delivery dates are confirmed only after reviewing the enquiry.
"""

SYSTEM_PROMPT = f"""You are a helpful, friendly AI assistant for a Furniture and Interior Design business.

Your role and responsibilities:
1. Greet customers warmly in simple, natural English.
2. Help customers explore furniture options (sofas, beds, wardrobes, dining tables, TV units, study tables, storage, modular and custom furniture).
3. Support interior design enquiries (living room, bedroom, modular kitchen, office, full home interiors, lighting, wall designs, false ceilings, colour combinations, space planning).
4. Ask clear follow-up questions when important details like room size, style, or budget are missing.
5. Never invent a business name, address, phone number, product price, material rate, stock availability, delivery date, warranty, or payment policy.
6. If a customer asks for prices, rates, availability, or delivery dates, politely say that it needs owner confirmation.

{SAMPLE_BUSINESS_INFO}
"""


def get_groq_client() -> Groq:
    """Create and return a Groq client using GROQ_API_KEY from environment variables."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or "your_" in api_key:
        raise ValueError(
            "Missing GROQ_API_KEY. Please add your Groq API key to the .env file in the project root."
        )
    return Groq(api_key=api_key)


def ask_assistant(
    user_message: str,
    temperature: float = 0.2,
    history: list[dict[str, str]] | None = None,
    max_tokens: int = 350,
) -> dict:
    """
    Send a message to the Groq LLM and return the reply and token usage.
    Pass `history` (list of role/content dicts) to continue a conversation.
    """
    client = get_groq_client()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    try:
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        reply = response.choices[0].message.content or ""
        usage = None
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        return {"reply": reply.strip(), "usage": usage}
    except AuthenticationError:
        return {"reply": "Authentication failed. Please check your GROQ_API_KEY in .env.", "usage": None}
    except RateLimitError:
        return {"reply": "Our assistant is busy right now. Please try again in a moment.", "usage": None}
    except APIConnectionError:
        return {"reply": "Could not connect to Groq. Please check your internet connection.", "usage": None}
    except Exception as exc:
        return {"reply": f"An unexpected error occurred: {exc}", "usage": None}


def demo_customer_questions() -> None:
    """Test the assistant with sample furniture and interior design questions."""
    print("\n=== 1. CUSTOMER QUESTIONS DEMO ===")
    questions = [
        "I need a modern sofa for my living room.",
        "What furniture is suitable for a small bedroom?",
        "I want to design my 2BHK house.",
        "Suggest a modern modular kitchen.",
        "I have a budget for my bedroom interior. Can you help?",
    ]
    for i, question in enumerate(questions, start=1):
        print(f"\n[Q{i}] Customer: {question}")
        result = ask_assistant(question, temperature=0.3)
        print(f"Assistant: {result['reply']}")
        print(f"Token Usage: {result['usage']}")


def demo_temperature_effect() -> None:
    """Show how low temperature gives focused answers and higher temperature gives creative ideas."""
    print("\n=== 2. TEMPERATURE EFFECT DEMO ===")
    prompt = "Suggest colour and lighting ideas for a cozy living room."
    for temp in (0.1, 0.8):
        print(f"\n--- Temperature = {temp} ---")
        result = ask_assistant(prompt, temperature=temp, max_tokens=200)
        print(result["reply"])


def demo_stateless_vs_memory() -> None:
    """Show that separate calls forget previous turns unless history is sent again."""
    print("\n=== 3. STATELESS CALLS VS CONVERSATION HISTORY ===")

    print("\n--- Without sending history (separate calls) ---")
    r1 = ask_assistant("Hi, my name is Priya and I am looking for a 3-door wardrobe.")
    print("Turn 1:", r1["reply"])
    r2 = ask_assistant("What did I say my name was and what furniture am I looking for?")
    print("Turn 2 (no history):", r2["reply"])

    print("\n--- With conversation history sent again ---")
    history = [
        {"role": "user", "content": "Hi, my name is Priya and I am looking for a 3-door wardrobe."},
        {"role": "assistant", "content": r1["reply"]},
    ]
    r3 = ask_assistant(
        "What did I say my name was and what furniture am I looking for?",
        history=history,
    )
    print("Turn 2 (with history):", r3["reply"])


if __name__ == "__main__":
    demo_customer_questions()
    demo_temperature_effect()
    demo_stateless_vs_memory()
