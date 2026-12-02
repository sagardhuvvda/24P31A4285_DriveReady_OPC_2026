# Day 2 – Prompts, Memory and Python

## 1. What Was Implemented
- A structured 4-part system prompt (`ROLE`, `BEHAVIOUR & LIMITATIONS`, `SAMPLE CATALOGUE`, `EXAMPLE CONVERSATIONS`) using prompt templates.
- `ConversationManager` with separate memory per `conversation_id` and a sliding window (`MAX_TURNS = 8`).
- Structured JSON extraction (`extract_customer_info`) for all 12 required customer fields without guessing missing values.
- 10 realistic furniture & interior design test questions (`REALISTIC_TEST_QUESTIONS`).

## 2. Why It Is Needed for Our Business
Multiple customers message a business at the same time. Separating conversations by `conversation_id` prevents mixing up customer requirements, and extracting structured JSON turns messy chat messages into clean enquiry records.

## 3. Files Created or Modified
- `Day2/day2_assistant.py` — `ConversationManager`, prompt templates, sample catalogue, JSON extractor, and 10 test questions.
- `Day2/test_day2.py` — Automated tests for memory isolation, measurement follow-up, and JSON extraction.
- `Day2/README.md` — This documentation.

## 4. How the Code Works
1. `ConversationManager.chat(conversation_id, user_message)` keeps each customer's message list under `self.conversations[conversation_id]` and sends the last 8 messages on each turn.
2. `ConversationManager.extract_customer_info(conversation_id)` sends the conversation transcript to Groq with `response_format={"type": "json_object"}` and parses the JSON into a Python dictionary.

## 5. How to Install Dependencies
Uses the same dependencies as Day 1 (`groq`, `python-dotenv`).

## 6. How to Run the Implementation
```bash
python Day2/day2_assistant.py
```

## 7. How to Test It
```bash
python Day2/test_day2.py
```

## 8. Expected Output
- Multi-turn memory working for `cust_101` while `cust_102` stays isolated.
- Valid JSON output with `customer_name`, `room_dimensions`, `missing_details`, and `next_recommended_step`, with `null` for unprovided fields.
- All 4 unit tests passing.

## 9. Any Missing API Configuration
None if `GROQ_API_KEY` is configured in `.env`.
