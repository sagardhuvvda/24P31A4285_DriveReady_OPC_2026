# Day 8 – AI Workforce with a Supervisor

## 1. What Was Implemented
- Shared `TeamState` connecting 4 specialist agents under one `Supervisor`:
  1. **Sales & Customer Support Agent**: collects requirements, checks missing details, saves enquiries.
  2. **Interior Design Support Agent**: creates a draft design brief (without claiming professional CAD drawings).
  3. **Product & Materials Research Agent**: searches catalogue and RAG documents and prepares a draft estimate (`Price needs owner confirmation.`).
  4. **Project Operations Agent**: plans implementation only after owner approval.
- Fixed, validated routing choices (`sales_agent`, `design_agent`, `research_agent`, `owner_approval`, `operations_agent`, `FINISH`).
- Hard safety guard preventing the supervisor from bypassing `owner_approval`.
- Maximum step limit (`max_steps = 8`) and end-to-end living room interior demonstration.

## 2. Why It Is Needed for Our Business
One supervisor coordinating focused specialists gives our business clean separation of duties, accurate document-backed answers, and guaranteed owner control before operations begin.

## 3. Files Created or Modified
- `Day8/day8_supervisor.py` — `TeamState`, 4 specialist nodes, `owner_approval_node`, `supervisor_node`, and safety guard.
- `Day8/test_day8.py` — Tool-scoping, approval-bypass, missing-info, and end-to-end tests.
- `Day8/README.md` — This documentation.

## 4. How the Code Works
1. `START` enters `supervisor_node`, which checks `completed_tasks`, `approval_status`, and `max_steps`.
2. `route_from_supervisor` validates the choice and blocks `operations_agent` unless `approval_status == "Approved"`.
3. Each specialist returns to `supervisor_node` until `FINISH` prepares the final customer update.

## 5. How to Install Dependencies
```bash
pip install -r requirements.txt
```

## 6. How to Run the Implementation
```bash
python -m Day8.day8_supervisor
```

## 7. How to Test It
```bash
python -m Day8.test_day8
```

## 8. Expected Output
- End-to-end living room project runs Sales -> Design -> Research -> Owner Approval (`interrupt`) -> Operations -> Final Customer Update.
- All 4 unit tests pass (tool scoping, approval bypass blocked, missing info handled, and full E2E flow).

## 9. Any Missing API Configuration
None if `GROQ_API_KEY` is set in `.env`.
