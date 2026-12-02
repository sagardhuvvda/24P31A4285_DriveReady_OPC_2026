"""
Central configuration for the Furniture & Interior Design AI Workforce project.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DOCUMENTS_DIR = ROOT_DIR / "documents"
CHROMA_DIR = DATA_DIR / "chroma_db"
ENQUIRIES_CSV = DATA_DIR / "enquiries.csv"
CUSTOMER_MEMORY_FILE = DATA_DIR / "customer_memory.json"
DEFAULT_MODEL = "openai/gpt-oss-120b"
