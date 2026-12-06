# returns-agent

A customer-support agent that handles returns and exchanges for an e-commerce
store. The model decides *what* to do; plain code decides *whether it is
allowed* and *who it is for*.

## Design

| Tool | Notes |
|---|---|
| `list_recent_orders` | Customer ID comes from the authenticated session, never the model |
| `get_order` | Same authorization enforced inside the tool |
| `check_eligibility` | Return window applied in deterministic code, not by the LLM |
| `create_return` | Idempotent; the system asks the customer to confirm before it runs |
| `handoff_to_human` | Triggered by code (failures, turn limits, customer request) with structured facts, summary and transcript |

## Project layout

Code is grouped by what it is about. Each package depends only on the ones above it in this list, so there are no import loops.

```
src/returns_agent/
  common.py          shared pydantic base (camelCase JSON, snake_case Python)
  orders/            Order and Item models, OrderRepository (customer isolation)
  policy/            Policy model and check_eligibility (deterministic, no LLM)
  returns/           propose / confirm: ReturnsService, errors, Proposal and ReturnRecord
  conversation/      Session, Message, ToolCall: what happened in one conversation
  handoff/           triggers, request-for-a-person detection, record, store, handoff_to_human
  api/               FastAPI: app, schemas, error handlers, auth dependency
tests/               mirrors src/, fixtures in tests/fixtures
```

## Build order

1. Models, policy and fixtures (done)
2. `check_eligibility` in plain Python, with tests
3. FastAPI endpoints for the tools
4. `create_return` with idempotency and confirmation step
5. Connect the LLM
6. Evals: does the agent pick the right action?

## Development

```bash
uv sync
uv run pytest
uv run mypy
uv run ruff check
```
