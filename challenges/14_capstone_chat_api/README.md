# 14 · Capstone: the production chat API

**Stub:** `src/returns_agent/lc/app.py` · **Tests:** `uv run pytest challenges/14_capstone_chat_api -v` · **Needs:** 05, 06, 07

## Why this matters here

Everything comes together behind HTTP: the guarded graph with the Confirm interrupt,
persistent threads, handoffs, and the security issue that agent APIs often get wrong:
**thread ownership**. A thread id in a URL is an object reference, and if anyone who guesses
it can read or resume it, you have an IDOR vulnerability, however careful your tools are.

## Learn first

- Everything from 05–07. Re-read your NOTES.md.
- How `api/app.py` handles auth (`get_customer_id`) and errors (`register_error_handlers`).
- Concurrency: what happens if two requests for the same thread run the graph at the same time?

## Your task

1. `build_production_graph`: compose your guarded graph (05) with the confirm node (07).
   Refactor so both share the node code. Accept `owner_id` in the input state.
2. `create_chat_app` with three endpoints. Read the docstring for the status codes.
3. Run it for real: `uv run --env-file .env python -m returns_agent.lc.app` and use
   http://127.0.0.1:8000/docs to return the lamp from ORD-2001 as CUS-221.

## Done when

All tests pass, you have done a real conversation through `/docs`, and you can draw the
whole architecture on a whiteboard from memory.

<details><summary>Hints</summary>

- Check ownership **before** invoking the graph: `graph.get_state(config).values.get("owner_id")`.
- Status: a `handoff_id` in state means handed_off, a pending interrupt means
  awaiting_confirmation, anything else is a reply.
- A `threading.Lock` per session id is enough for one process. Say in your NOTES.md what
  you would do with several processes.
</details>

## Stretch goals

- Add the streaming endpoint from challenge 08 to this app.
- Replace the in-memory `HandoffRepository` and the SQLite checkpointer with Postgres. Write
  a docker-compose file.
- Deploy with the LangGraph CLI (`langgraph.json`, `langgraph dev`) and compare what LangGraph
  Platform gives you (task queue, double-texting strategies, cron jobs, the Studio UI) with
  your FastAPI app.
- Expose your tools as an MCP server (`langchain-mcp-adapters`, or the `mcp` SDK). Which
  guarantees disappear when another agent calls `propose_return` through MCP, and how do you
  keep them?
- Write a one-page design doc: "Returns agent v2". Architecture, data flow, failure modes,
  evals, rollout plan. This is your interview centrepiece.

## Interview questions

<details><summary>1. Design a customer-support agent for an e-commerce company with 1M users.</summary>

Start from the requirements: intents (returns, order status, policy), irreversible actions,
SLAs, compliance. Then the architecture: an API gateway with auth; a stateless agent service
running a graph (router → specialists, deterministic guards, a human approval step for
irreversible actions); tools that call domain services which enforce authorization and
business rules; a Postgres checkpointer keyed by conversation and owned by the user; a queue
or per-thread lock against concurrent runs; RAG over policy documents with a versioned
index; handoff to a human queue with full context. Cross-cutting: tracing (LangSmith or
OpenTelemetry), offline evals in CI and online sampling, cost and rate limits per user,
model fallbacks, PII redaction, prompt and model versioning with gradual rollout (shadow,
canary, A/B on resolution rate). Close with the failure modes and what you'd measure.
</details>

<details><summary>2. What's an IDOR in an agent API, and how do you prevent it?</summary>

Insecure Direct Object Reference: the API trusts an id from the request (a thread id,
proposal id or order id) without checking that it belongs to the caller. In agent APIs,
thread ids are a common one: whoever has the id can read the conversation (PII) or resume a
pending approval. Prevent it by storing the owner with the thread, checking it on every
endpoint before doing anything, answering 404 rather than 403 so existence isn't leaked,
using unguessable ids, and testing it explicitly (as `test_another_customer_cannot_touch_the_session` does).
</details>

<details><summary>3. Two messages for the same conversation arrive at once. What happens, and what should?</summary>

Without protection both runs read the same checkpoint and write diverging ones. You get a
forked history, duplicated tool calls, or a lost message. Options: serialise per thread
(a lock or a per-thread queue), reject the second message (409), interrupt the first and
start again with both messages, or queue the second until the first finishes. LangGraph
Platform calls this "double texting" and offers reject, enqueue, interrupt and rollback.
Choose per product. For returns, enqueue or reject is the safe choice.
</details>

<details><summary>4. How would you roll out a new prompt or model safely?</summary>

Version prompts and models in config, not code. Run the offline eval suite and compare with
the current version (quality, cost, latency). Shadow-run on a sample of real traffic without
showing results. Then canary to a small percentage with online metrics: handoff rate,
resolution rate, tool error rate, judge scores, complaints. Roll back automatically on
regressions. Keep every run tagged with the versions so traces can be compared.
</details>
