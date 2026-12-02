# Furniture & Interior Design AI Workforce (`24P31A4285_DriveReady_OPC_2026`)

An AI-powered business assistant and multi-agent team built step-by-step from **Day 1 to Day 8** for a Furniture and Interior Design business, powered by **Groq** (`openai/gpt-oss-20b`), **LangChain**, **ChromaDB**, and **LangGraph**.

---

## Project Structure

```
24P31A4285_DriveReady_OPC_2026/
├── Day1/                  # Groq API connection, system prompt, temperature & token usage
├── Day2/                  # Multi-turn conversation memory by ID & structured JSON extraction
├── Day3/                  # First LangChain/LangGraph agent, tools & tests.csv evaluation
├── Day4/                  # Pydantic validation, 5 business tools & Google Sheets / CSV storage
├── Day5/                  # Short-term & long-term memory + ChromaDB RAG knowledge search
├── Day6/                  # if/else router + LangGraph intent classifier & workflow
├── Day7/                  # Sales & Operations hand-offs, checkpoints & owner approval (interrupt)
├── Day8/                  # Supervisor multi-agent workforce with safety & approval guards
├── documents/             # Sample business documents for RAG (clearly labelled as samples)
├── data/                  # Local CSV enquiry storage, customer preferences & ChromaDB index
├── config.py              # Shared paths and settings
├── llm.py                 # Shared Groq LLM connection (loads GROQ_API_KEY from .env)
├── app.py                 # Interactive entry point for the Day 8 AI Workforce
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
└── README.md              # This overview
```

---

## Day-by-Day Modules

- **[Day 1](./Day1/README.md)** — Connects Python to Groq, introduces the Furniture & Interior Design system prompt, tests 5 customer questions, compares temperatures, and shows token usage and conversation history.
- **[Day 2](./Day2/README.md)** — Adds isolated conversation memory by `conversation_id` and extracts 12 structured JSON enquiry fields without guessing missing values.
- **[Day 3](./Day3/README.md)** — Separates `llm.py`, builds a LangChain LCEL chain and ReAct agent, compares prompts before/after, and evaluates 10 cases in `Day3/tests.csv`.
- **[Day 4](./Day4/README.md)** — Adds 5 `@tool` functions, Pydantic validation, deduplicated enquiry saving to Google Sheets (when configured) or `data/enquiries.csv`, and strict `"Price needs owner confirmation."` rules.
- **[Day 5](./Day5/README.md)** — Adds non-sensitive long-term preference memory and ChromaDB RAG (`search_business_knowledge`) with source document citations.
- **[Day 6](./Day6/README.md)** — Compares an `if/else` router against a LangGraph `StateGraph` workflow routing 6 intent categories to specialist nodes.
- **[Day 7](./Day7/README.md)** — Organizes shared modules (`config.py`, `requirements.txt`) and implements Sales-to-Operations hand-offs with LangGraph `interrupt()`/`Command(resume=...)` owner approval.
- **[Day 8](./Day8/README.md)** — Coordinates 4 specialist agents (Sales, Design, Research, Operations) under one Supervisor with fixed routing choices, step limits, and an unbypassable owner approval gate.

---

## Quick Start

1. **Activate the Python 3.12 virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure `.env`**:
   Copy `.env.example` to `.env` and set `GROQ_API_KEY`.
   *(Optional for Google Sheets in Day 4: set `GOOGLE_SHEETS_CREDENTIALS_FILE` and `GOOGLE_SHEET_NAME`.)*
4. **Run the full AI Workforce**:
   ```bash
   python app.py
   ```
