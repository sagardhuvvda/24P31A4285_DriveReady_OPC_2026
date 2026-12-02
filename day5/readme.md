# Day 5 – Memory and RAG

## 1. What Was Implemented
- **Short-term memory**: Separate conversation threads per customer (`InMemorySaver` with `thread_id`).
- **Long-term memory**: Persistent JSON storage (`data/customer_memory.json`) for non-sensitive preferences (`preferred_interior_style`, `room_type`, `budget_range`, `furniture_requirements`, `project_reference`, `material_preferences`).
- **RAG system**: Loads `.md`/`.txt` documents from `documents/`, splits them into chunks, indexes them in **ChromaDB**, supports `refresh_knowledge_base()`, and exposes `search_business_knowledge` as a tool.
- Source document citations in answers and safe fallback ("Our team will confirm") when information is missing.

## 2. Why It Is Needed for Our Business
Customers ask about materials, furniture options, and policies. RAG ensures answers come from approved documents (showing the source file) rather than guessing, while long-term memory remembers a customer's style and budget across visits.

## 3. Files Created or Modified
- `documents/sample_furniture_catalogue.md`, `sample_materials_guide.md`, `sample_faqs_and_policies.md` — Clearly labelled sample business documents.
- `Day5/day5_rag_memory.py` — Long-term memory helpers, text splitter, ChromaDB indexing, and `search_business_knowledge` tool.
- `Day5/day5_agent.py` — Agent using RAG search and short-term + long-term memory.
- `Day5/test_day5.py` — Automated tests for memory filtering, ChromaDB retrieval, and source citations.
- `Day5/README.md` — This documentation.

## 4. How the Code Works
1. `refresh_knowledge_base()` reads `documents/`, splits text into overlapping chunks, and stores them in `data/chroma_db`.
2. `search_business_knowledge` queries ChromaDB and returns matching chunks with `[Source: filename]`.
3. `save_customer_preferences()` filters out sensitive fields and saves only approved preferences.

## 5. How to Install Dependencies
```bash
pip install chromadb langchain langchain-groq langgraph python-dotenv
```

## 6. How to Run the Implementation
```bash
python -m Day5.day5_agent
```

## 7. How to Test It
```bash
python -m Day5.test_day5
```

## 8. Expected Output
- ChromaDB indexes all sample documents and retrieves `sample_materials_guide.md` for kitchen plywood queries.
- Sensitive fields are filtered out of long-term memory.
- All 3 unit tests pass.

## 9. Any Missing API Configuration
None. ChromaDB uses its built-in local embeddings, and Groq uses `GROQ_API_KEY` from `.env`.
