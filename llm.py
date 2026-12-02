"""
Shared LLM connection module for the Furniture & Interior Design AI Assistant.
Connects to Groq using GROQ_API_KEY from .env (never hardcoded).
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_MODEL = "openai/gpt-oss-120b"


def get_groq_api_key() -> str:
    """Return GROQ_API_KEY from environment or raise a clear error."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or "your_" in api_key:
        raise ValueError(
            "Missing GROQ_API_KEY. Please add your Groq API key to .env in the project root."
        )
    return api_key


def get_chat_model(temperature: float = 0.2, model: str = DEFAULT_MODEL) -> ChatGroq:
    """Create and return a configured ChatGroq model instance."""
    api_key = get_groq_api_key()
    return ChatGroq(
        api_key=api_key,
        model=model,
        temperature=temperature,
    )
