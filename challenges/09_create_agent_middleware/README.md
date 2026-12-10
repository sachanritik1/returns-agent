# 09 · create_agent and middleware

**Stub:** `src/returns_agent/lc/agent_v1.py` · **Tests:** `uv run pytest challenges/09_create_agent_middleware -v` · **Needs:** 02

## Why this matters here

LangChain v1's `create_agent` is the standard agent: a LangGraph graph (model node + tools
node) that you customise with **middleware** instead of writing nodes. You rebuild the
guardrails of challenge 05 that way and see which version is clearer. Expect "would you use
the prebuilt agent or build your own graph?" in interviews.

## Learn first

- Docs → LangChain → **Agents**, **Middleware** (built-in and custom), **Guardrails**,
  **Human-in-the-loop**.
- Hooks: `before_agent`, `before_model`, `after_model`, `after_agent` (node-style, return
  state updates, may `jump_to` "model", "tools" or "end"), and `wrap_model_call` /
  `wrap_tool_call` (around the call, like a decorator, so they can retry, replace or catch).
- Built-ins worth knowing: `PIIMiddleware`, `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`,
  `SummarizationMiddleware`, `HumanInTheLoopMiddleware`, `ModelFallbackMiddleware`, `LLMToolSelectorMiddleware`.
- A middleware can add keys to the agent state with `state_schema`.
- Source worth reading: `langchain/agents/factory.py` (how middleware becomes graph nodes).
  Print `agent.get_graph().draw_mermaid()`.

## Your task

`HandoffGuard` and `build_agent`. The middleware list order matters: find out why.

## Done when

All tests pass, and your NOTES.md has a short comparison of this file with `guarded.py`:
lines of code, readability, what you could not express, what you got for free.

<details><summary>Hints</summary>

- `@hook_config(can_jump_to=["end"])` on `before_model`, then return `{"jump_to": "end", ...}`.
- `wrap_tool_call(self, request, handler)`: `request.tool_call` has the name and id. Call
  `handler(request)` inside try/except.
- After the tools run, the agent goes back to the model, so `before_model` runs again.
  That is where a handoff flag set by `wrap_tool_call` can stop the run.
- `PIIMiddleware("email", strategy="redact", apply_to_input=True)` and `"credit_card"`.
</details>

## Stretch goals

- Count rejections per request in `after_model` or `wrap_tool_call`, like challenge 05.
- Add `HumanInTheLoopMiddleware(interrupt_on={"propose_return": True})` on a branch and drive
  it with `Command(resume={"decisions": [{"type": "approve"}]})`.
- Use `ModelFallbackMiddleware` and compare with `resilient_model` in challenge 13.
- Use `LLMToolSelectorMiddleware` with 30 dummy tools. When is tool selection worth an extra call?

## Interview questions

<details><summary>1. Prebuilt agent (create_agent) or custom LangGraph graph?</summary>

Start with `create_agent` when the flow is "model decides, tools act, repeat", which covers
most agents. Middleware covers cross-cutting concerns (limits, PII, summarisation, approvals,
fallbacks) cheaply, and you get a standard, well-tested loop. Move to a custom graph when
the control flow itself is the product: deterministic steps that must happen in order,
several specialised stages, approvals in the middle of business processes, parallel
branches, or when the guardrails need explicit nodes that auditors can read. Many systems
mix both: custom graphs whose nodes are prebuilt agents.
</details>

<details><summary>2. What's the difference between before_model and wrap_model_call?</summary>

`before_model` runs as its own step before the model node: it sees state, can update it, and
can jump elsewhere, but it cannot see or change the model call itself. `wrap_model_call`
surrounds the actual call: it can change the request (messages, tools, model), call the
handler zero or more times (retry, fallback, cache), and inspect or replace the response.
Use hooks for state and routing decisions, wrappers for call-level behaviour.
</details>

<details><summary>3. Should the model see the text of an unexpected exception?</summary>

No. It can contain hostnames, SQL, secrets or stack traces, and the model may repeat it to
the user. It also invites the model to "work around" an outage. Log the details server-side,
give the model a generic message (or none), and hand off.
</details>

<details><summary>4. PII redaction before the model: what are the trade-offs?</summary>

It reduces leakage to providers, logs and traces, and helps compliance (GDPR, PCI). The
costs: regexes miss PII or over-redact, the model loses information it may need (an email to
look up an account), and redaction must also cover tool results and outputs, not only input.
Alternatives: tokenise (replace with reversible placeholders the tools can resolve), use a
provider with zero-retention guarantees, or a self-hosted model for sensitive flows.
</details>
