"""
Day 5: Long-Term Customer Memory + ChromaDB RAG over Business Documents.
"""

import json
from pathlib import Path
from typing import Any

import chromadb
from langchain_core.tools import tool

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "documents"
CHROMA_DIR = ROOT_DIR / "data" / "chroma_db"
MEMORY_FILE = ROOT_DIR / "data" / "customer_memory.json"
COLLECTION_NAME = "business_knowledge"


# --- 1. Long-Term Customer Preference Memory (Non-sensitive only) ---

ALLOWED_MEMORY_KEYS = {
    "preferred_interior_style",
    "room_type",
    "budget_range",
    "furniture_requirements",
    "project_reference",
    "material_preferences",
}


def load_all_memories(memory_file: Path = MEMORY_FILE) -> dict[str, dict[str, Any]]:
    if not memory_file.exists():
        return {}
    try:
        with open(memory_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_customer_preferences(
    customer_id: str,
    preferences: dict[str, Any],
    memory_file: Path = MEMORY_FILE,
) -> dict[str, Any]:
    """Store only approved non-sensitive customer preferences for a customer_id."""
    memory_file.parent.mkdir(parents=True, exist_ok=True)
    all_data = load_all_memories(memory_file)
    existing = all_data.get(customer_id, {})

    filtered = {k: v for k, v in preferences.items() if k in ALLOWED_MEMORY_KEYS and v}
    existing.update(filtered)
    all_data[customer_id] = existing

    with open(memory_file, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)
    return existing


def get_customer_preferences(customer_id: str, memory_file: Path = MEMORY_FILE) -> dict[str, Any]:
    return load_all_memories(memory_file).get(customer_id, {})


# --- 2. Document Loading, Splitting, and ChromaDB Indexing ---

def split_text(text: str, chunk_size: int = 450, overlap: int = 60) -> list[str]:
    """Simple character-based text splitter with overlap."""
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _get_chroma_client(chroma_dir: Path = CHROMA_DIR) -> chromadb.PersistentClient:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def refresh_knowledge_base(
    docs_dir: Path = DOCS_DIR,
    chroma_dir: Path = CHROMA_DIR,
) -> int:
    """Load all .md/.txt files from documents/, split into chunks, and rebuild ChromaDB index."""
    client = _get_chroma_client(chroma_dir)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str]] = []

    if docs_dir.exists():
        for file_path in sorted(docs_dir.glob("*")):
            if file_path.suffix.lower() not in {".md", ".txt"}:
                continue
            content = file_path.read_text(encoding="utf-8")
            chunks = split_text(content)
            for idx, chunk in enumerate(chunks):
                ids.append(f"{file_path.stem}__{idx}")
                documents.append(chunk)
                metadatas.append({"source": file_path.name})

    if documents:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)

    return len(documents)


def query_knowledge_base(
    query: str,
    top_k: int = 3,
    chroma_dir: Path = CHROMA_DIR,
    docs_dir: Path = DOCS_DIR,
) -> list[dict[str, str]]:
    """Retrieve top_k relevant chunks with source document filenames."""
    client = _get_chroma_client(chroma_dir)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        if collection.count() == 0:
            refresh_knowledge_base(docs_dir=docs_dir, chroma_dir=chroma_dir)
            collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        refresh_knowledge_base(docs_dir=docs_dir, chroma_dir=chroma_dir)
        collection = client.get_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        return []

    results = collection.query(query_texts=[query], n_results=min(top_k, collection.count()))
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    items: list[dict[str, str]] = []
    for doc, meta in zip(docs, metas):
        items.append({"source": meta.get("source", "unknown"), "content": doc})
    return items


@tool
def search_business_knowledge(query: str) -> str:
    """
    Search approved business documents (catalogue, materials, FAQs, policies).
    Always returns the source document name. Never invents answers.
    """
    hits = query_knowledge_base(query, top_k=3)
    if not hits:
        return "No matching information found in our business documents. Our team will confirm."

    formatted = []
    for hit in hits:
        formatted.append(f"[Source: {hit['source']}]\n{hit['content']}")
    return "\n\n".join(formatted)
