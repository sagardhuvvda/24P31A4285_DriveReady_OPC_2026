# Day 4 – Tools, Structured Output and Google Sheets

## 1. What Was Implemented
- 5 Python tools in `Day4/day4_tools.py`:
  1. `search_catalogue`
  2. `get_product_details`
  3. `estimate_material_cost`
  4. `check_business_hours`
  5. `save_enquiry`
- Pydantic validation models (`RoomMeasurement`, `ProductInfo`, `MaterialEstimateInput`, `CustomerEnquiry`, `DraftQuotation`) enforcing positive measurements/quantities and allowed values.
- Enquiry storage that connects to Google Sheets when `GOOGLE_SHEETS_CREDENTIALS_FILE` and `GOOGLE_SHEET_NAME` are configured, and safely falls back to `data/enquiries.csv` when Google credentials are unavailable.
- Deterministic `Enquiry ID` generation so retrying the same enquiry never creates duplicate rows.
- Strict pricing rule: returns `"Price needs owner confirmation."` instead of inventing rates.

## 2. Why It Is Needed for Our Business
An assistant becomes truly useful when it can look up products, validate customer measurements, and save enquiries cleanly into a sheet or CSV without duplicates or made-up prices.

## 3. Files Created or Modified
- `Day4/day4_tools.py` — Pydantic schemas, 5 tools, Google Sheets + CSV storage.
- `Day4/day4_agent.py` — LangChain agent using the Day 4 tools.
- `Day4/test_day4.py` — Validation, deduplication, pricing rule, and agent tests.
- `Day4/README.md` — This documentation.

## 4. How the Code Works
1. Customer message arrives at `day4_agent.py`.
2. The agent selects the right `@tool` from `day4_tools.py`.
3. Pydantic validates required fields, positive numbers, and allowed categories.
4. `save_enquiry_record()` checks for duplicate `Enquiry ID`s and saves to Google Sheets (if configured) or `data/enquiries.csv`.

## 5. How to Install Dependencies
```bash
pip install pydantic langchain langchain-groq langgraph gspread python-dotenv
```

## 6. How to Run the Implementation
```bash
python -m Day4.day4_agent
```

## 7. How to Test It
```bash
python -m Day4.test_day4
```

## 8. Expected Output
- All 5 tests passing: negative quantities rejected, no invented prices, catalogue search works, duplicate enquiries skipped, and live agent tool call succeeds.

## 9. Any Missing API Configuration
- `GROQ_API_KEY` is configured in `.env`.
- Optional Google Sheets variables (`GOOGLE_SHEETS_CREDENTIALS_FILE`, `GOOGLE_SHEET_NAME`) are not configured yet, so local CSV (`data/enquiries.csv`) is used automatically as the working storage.
