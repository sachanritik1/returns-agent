# returns-agent

A customer-support agent that handles returns and exchanges for an e-commerce
store. The model decides *what* to do; plain code decides *whether it is
allowed* and *who it is for*.

## Design

The agent can only call three tools. There is deliberately no "confirm" tool.

| Tool | Notes |
|---|---|
| `list_recent_orders` | Customer ID comes from the session, never from the model |
| `get_order` | Same authorization enforced inside the repository |
| `propose_return` | Checks eligibility in plain code and stores a proposal. Does not create the return |

Confirmation is a button, not a tool: the customer's click calls `POST /returns/confirm`.
Handoff to a human is triggered by code, not by the model (customer asks for a person,
an unexpected error, repeated rejections of the same request, too many model calls in one turn).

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
  agent/             LanguageModel protocol, ScriptedModel, tools, the loop, eval scenarios and runner
tests/               mirrors src/, fixtures in tests/fixtures
```

## Key decisions

- **Rules in code, not in the prompt.** Return windows, ownership and confirmation are enforced by deterministic code, so a clever customer message cannot talk the model past them.
- **`customer_id` is never a tool argument.** It is injected from the session, and tool arguments reject unknown fields. A missing order and someone else's order give the same error, so nothing leaks.
- **Propose, then confirm.** The model can only propose. Confirm is idempotent (same customer, order, SKUs and action returns the same return) and runs under one lock, so a double click or two simultaneous requests create one return.
- **Handoff has priority rules.** Customer request beats unexpected failure beats repeated rejections. Handing off twice returns the same handoff.
- **Expected vs unexpected errors.** Not-eligible, unknown SKU and not-found go back to the model as normal tool results. Anything else hands off.

## Evals

```bash
uv run python -m returns_agent.agent.run_evals
```

Eight scenarios (normal return, expired window, missing order, someone else's order, asking for a human, changing their mind, prompt injection, three rejections). Each checks the outcome, the tools called, the error and the handoff reason, and prints PASS or FAIL.

The model in the evals is a `ScriptedModel`, so they test the guardrails around the model, not how well a real model picks actions.

## Trade-offs and what I would do next

- **Real model.** The loop talks to a `LanguageModel` protocol. Plugging in a real LLM and running the same scenarios against it, with several runs per scenario, is the next step.
- **In-memory storage.** Sessions, proposals and handoffs live in memory and one process lock protects confirm. With a database I would lock the row or use a unique constraint on the idempotency key.
- **No cancel.** After "never mind" a proposal stays pending until it expires. I would add `POST /returns/cancel`.
- **Handoff detection by regex.** Cheap and predictable, but it misses unusual phrasings. A classifier would be the upgrade.
- **Not done:** exchanges for different items, clearance and opened-item rules, quantities in an order.

## Running with a real model (OpenRouter)

```bash
cp .env.example .env        # then fill in OPENROUTER_API_KEY and OPENROUTER_MODEL
uv run --env-file .env python -m returns_agent.agent.run_evals --real --runs 3
```

With `--real` the log shows every tool call and the reason for any handoff; add `--verbose` to see the full request and response JSON of each model call (the API key is never logged). Add `--save` to append every run to `eval_runs/<timestamp>.jsonl` (git-ignored): one JSON line per run with the model, pass/fail, problems, transcript and tool calls, so you can compare models and prompts over time. `--real` ignores the scripted replies and lets the real model choose the tools. Use `--runs N` to repeat each scenario (the model is not deterministic) and `--only text` to run one scenario and save cost. The adapter in `agent/openrouter.py` uses only the standard library. If the model API fails, the agent hands off to a human (`UNEXPECTED_FAILURE`).

`.env` is git-ignored. Settings are read in `returns_agent/config.py`, and the API key is hidden from `repr` so it cannot leak into logs.

## Learning path: LangChain and LangGraph

`challenges/` holds 14 test-driven challenges that migrate this agent to LangChain v1 and
LangGraph v1 (chat models, tools with runtime context, structured output, graphs, guardrails as
nodes, checkpoints, interrupts for the Confirm button, streaming, `create_agent` middleware, RAG,
multi-agent, evals, production hardening) and finish with a capstone chat API. Start at
[challenges/README.md](challenges/README.md). Interview preparation is in
[challenges/INTERVIEW.md](challenges/INTERVIEW.md).

```bash
uv run pytest challenges/01_chat_models -v     # one challenge
uv run python challenges/progress.py           # where am I?
```

## Development

```bash
uv sync
uv run pytest
uv run mypy
uv run ruff check
```
