# Day 6 – Workflows, Planning and LangGraph

## 1. What Was Implemented
- A simple Python `if/else` router (`simple_if_else_router`) to show basic keyword routing.
- A **LangGraph** `StateGraph` workflow (`build_day6_graph`) with shared `WorkflowState`:
  - `customer_message`, `intent`, `customer_details`, `project_details`, `retrieved_info`, `draft_estimate`, `approval_status`, `final_reply`, and `steps_log`.
- Structured intent classifier for 6 categories:
  `Product question`, `Design enquiry`, `New project`, `Quotation request`, `Project update`, `Other`.
- Dedicated nodes (`product_info_node`, `design_enquiry_node`, `estimate_preparation_node`, `general_support_node`) connected via conditional edges and ending at `END`.

## 2. Why It Is Needed for Our Business
Different customer requests need different steps: a product question searches business documents, a design enquiry collects room details, and a quotation request prepares a draft estimate marked for owner approval.

## 3. Files Created or Modified
- `Day6/day6_workflow.py` — `if/else` router, LangGraph `WorkflowState`, classifier, nodes, and conditional routing.
- `Day6/test_day6.py` — Tests covering all routes including unclear messages.
- `Day6/README.md` — This documentation.

## 4. How the Code Works
1. `START` enters `classify_node`, which classifies the message into one of the 6 categories.
2. `route_by_intent()` directs execution to `product_info`, `design_enquiry`, `estimate_preparation`, or `general_support`.
3. Each node updates `WorkflowState`, logs the step in `steps_log`, and finishes at `END`.

## 5. How to Install Dependencies
Uses existing dependencies (`langgraph`, `langchain-groq`, `chromadb`, `pydantic`).

## 6. How to Run the Implementation
```bash
python -m Day6.day6_workflow
```

## 7. How to Test It
```bash
python -m Day6.test_day6
```

## 8. Expected Output
- Every route (`Product question`, `Design enquiry`, `Quotation request`, `Project update`, `Other`) executes its matching node and logs the workflow path.
- All 5 unit tests pass.

## 9. Any Missing API Configuration
None if `GROQ_API_KEY` is set in `.env`.
