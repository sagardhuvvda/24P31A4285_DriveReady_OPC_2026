# Day 7 – VS Code, Hand-offs and Owner Approval

## 1. What Was Implemented
- Added root `requirements.txt` and `config.py` for clean project organization.
- Built a two-agent hand-off workflow in `Day7/day7_handoff_approval.py`:
  - **Sales & Customer Support Agent**: collects details, searches catalogue/documents, saves enquiry, and prepares a draft quotation.
  - **Project Operations Agent**: prepares implementation and material plans **only after** owner approval.
- Added LangGraph `InMemorySaver` checkpoints and `interrupt()` / `Command(resume=...)` for human owner approval.
- Tested both **approve** and **reject** (with owner reason).

## 2. Why It Is Needed for Our Business
An AI assistant must never confirm orders, final quotations, site visits, or delivery dates on its own. Pausing for owner approval keeps the business owner in complete control.

## 3. Files Created or Modified
- `requirements.txt` — All Python dependencies.
- `config.py` — Shared project paths and model settings.
- `Day7/day7_handoff_approval.py` — Sales -> Owner Approval (`interrupt`) -> Operations / Rejection workflow.
- `Day7/test_day7.py` — Tests for both approval and rejection paths.
- `Day7/README.md` — This documentation.

## 4. How the Code Works
1. `sales_support_node` prepares the draft quotation and sets `approval_status = "Pending"`.
2. `owner_approval_node` calls `interrupt(approval_payload)` to pause execution and show the owner customer details, requested work, draft quotation, and approve/reject options.
3. Resuming with `Command(resume={"decision": "approve", ...})` routes to `project_operations_node`; resuming with `"reject"` routes to `rejection_response_node` without executing operations.

## 5. How to Install Dependencies
```bash
pip install -r requirements.txt
```

## 6. How to Run the Implementation
```bash
python -m Day7.day7_handoff_approval
```

## 7. How to Test It
```bash
python -m Day7.test_day7
```

## 8. Expected Output
- Workflow pauses at `owner_approval` with an `__interrupt__` payload.
- Approval runs `project_operations_node` and generates an implementation plan.
- Rejection skips operations, records the owner's reason, and returns a polite customer message.

## 9. Any Missing API Configuration
None if `GROQ_API_KEY` is set in `.env`.
