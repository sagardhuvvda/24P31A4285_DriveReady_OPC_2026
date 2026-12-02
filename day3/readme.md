# Day 3 – First AI Agent Using LangChain

## 1. What Was Implemented
- Separated the Groq model connection into the shared root module `llm.py`.
- Built a simple LangChain LCEL chain (`prompt | llm | StrOutputParser()`).
- Built a LangChain/LangGraph ReAct agent (`create_furniture_agent`) with 4 parts:
  1. **Model**: `ChatGroq` (`openai/gpt-oss-20b`) from `llm.py`
  2. **Instructions**: Business system prompt with wardrobe checklist and safety rules
  3. **Tools**: `get_wardrobe_options` and `get_living_room_options`
  4. **Memory**: `InMemorySaver` using `thread_id`
- Created `Day3/tests.csv` with 10 customer messages and expected checks.
- Added prompt before-vs-after comparison and automated pass-rate evaluation.

## Chatbot vs. AI Agent (Simple Explanation)
- **Normal Chatbot**: Takes a message and sends back one text reply. It cannot call tools or decide multi-step actions on its own.
- **AI Agent**: Understands the goal, decides whether it needs to call a tool (for example looking up wardrobe options), checks what information is missing, asks follow-up questions, and remembers earlier turns.

## 2. Why It Is Needed for Our Business
Customers rarely give all details in one message (for example, they say "I want a wardrobe" without giving size, doors, material, colour, storage needs, or budget). An agent can look up options, spot missing details, and ask follow-up questions automatically.

## 3. Files Created or Modified
- `llm.py` — Shared Groq model connection module.
- `Day3/day3_agent.py` — LCEL chain, ReAct agent, tools, prompt comparison, and CSV evaluator.
- `Day3/tests.csv` — 10 customer enquiry test cases.
- `Day3/test_day3.py` — Unit tests and pass-rate check.
- `Day3/README.md` — This documentation.

## 4. How the Code Works
1. `llm.py` reads `GROQ_API_KEY` from `.env` and returns a `ChatGroq` instance.
2. `create_furniture_agent()` binds tools and `InMemorySaver` to the model.
3. `evaluate_tests_csv()` runs all 10 rows in `Day3/tests.csv` and calculates the pass rate.

## 5. How to Install Dependencies
```bash
pip install langchain langchain-groq langgraph langchain-core python-dotenv
```

## 6. How to Run the Implementation
```bash
python Day3/day3_agent.py
```

## 7. How to Test It
```bash
python Day3/test_day3.py
```

## 8. Expected Output
- Prompt comparison showing how the improved prompt prevents price guessing and asks for missing wardrobe details.
- Multi-turn wardrobe conversation remembering customer details.
- Evaluation report on `tests.csv` with pass rate >= 80% (typically 100%).

## 9. Any Missing API Configuration
None if `GROQ_API_KEY` is set in `.env`.
