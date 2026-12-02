# Day 1 – How LLMs Work and First API Call

## 1. What Was Implemented
- Connected Python to the Groq LLM API (`openai/gpt-oss-20b`) using the `groq` SDK.
- Created a Furniture & Interior Design business system prompt with clear rules and sample business data.
- Tested 5 real customer questions about sofas, small bedrooms, 2BHK design, modular kitchens, and budgets.
- Demonstrated how `temperature` changes factual vs. creative answers.
- Displayed token usage (`prompt_tokens`, `completion_tokens`, `total_tokens`).
- Demonstrated why separate API calls do not remember earlier messages, and how sending `history` fixes that.

## 2. Why It Is Needed for Our Business
Customers ask many initial questions about furniture and home interiors. Having an AI assistant that replies politely, asks helpful follow-up questions, and never invents prices or delivery dates saves time for the business owner.

## 3. Files Created or Modified
- `Day1/day1_assistant.py` — Main assistant, system prompt, and Day 1 demonstrations.
- `Day1/test_day1.py` — Automated tests for missing API key, live Groq call, token usage, and memory.
- `Day1/README.md` — This documentation.

## 4. How the Code Works
1. `get_groq_client()` loads `GROQ_API_KEY` from `.env` and raises a clear error if it is missing.
2. `ask_assistant()` builds a `messages` list starting with `SYSTEM_PROMPT`, optional `history`, and the new user message, then calls `client.chat.completions.create(...)`.
3. It returns both the reply text and the token usage dictionary, with `try/except` handling for auth, rate limit, and connection errors.

## 5. How to Install Dependencies
```bash
pip install groq python-dotenv
```

## 6. How to Run the Implementation
Make sure `.env` in the root folder contains `GROQ_API_KEY=...`, then run:
```bash
python Day1/day1_assistant.py
```

## 7. How to Test It
```bash
python Day1/test_day1.py
```

## 8. Expected Output
- Answers to 5 customer questions along with token counts.
- Comparison between `temperature=0.1` (focused) and `temperature=0.8` (creative).
- Proof that a second call without `history` forgets the customer's name, while passing `history` remembers it.
- All 3 unit tests in `test_day1.py` passing.

## 9. Any Missing API Configuration
None if `GROQ_API_KEY` is set in `.env`. If missing, `get_groq_client()` will ask you to add `GROQ_API_KEY` to `.env`.
