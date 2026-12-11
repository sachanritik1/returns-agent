# 05 · Guardrails as a graph: custom state, reducers and routing

**Stub:** `src/returns_agent/lc/graph/guarded.py` · **Tests:** `uv run pytest challenges/05_guardrails_as_graph -v` · **Needs:** 04

## Why this matters here

This is the heart of the migration. Everything that makes your agent safe lives in
`agent/loop.py` and `handoff/`: hand off when the customer asks for a person, on an
unexpected failure, after three rejections of the same request, or after too many model
calls, with priorities and exactly one handoff record. Now those rules become **nodes and
routing** in the graph, with the counters in state.

## Learn first

- Docs → LangGraph → Graph API: **State** (TypedDict, `Annotated` reducers, multiple schemas),
  **Command** (update state and choose the next node in one return value), and conditional edges.
- Why a custom reducer for `rejections`: counts must accumulate across turns and across
  parallel tool calls, and reducers must be **pure** (no mutation, the same output for the same input).
- `add_node(name, fn, destinations=(...))` when a node routes with `Command`: why does the
  graph need to know the possible destinations?
- `Runtime[AgentContext]` as a node parameter gives you `runtime.context`.

## Your task

`merge_counts`, `to_handoff_record` and `build_guarded_graph` (nodes `guard_input`, `agent`,
`tools`, `check_rejections`, `handoff`). The docstring has the exact rules. You may reuse the
existing pure functions: `wants_human`, `rejection_key`, `MAX_REJECTIONS`, `EXPECTED_ERRORS`.

## Done when

All tests pass. Then draw the graph (`draw_mermaid()`) and check it against the priority
rules in `handoff/triggers.py`.

<details><summary>Hints</summary>

- Two ways to route: conditional edges (a function reads state and returns a node name) or
  `Command(goto=...)` returned by the node. If a node has a static edge **and** returns
  `Command(goto=...)`, both targets run. That's how you get two handoffs.
- To catch unexpected tool errors, call your ToolNode inside your own node function:
  `tool_node.invoke(state, config)`, with `config: RunnableConfig` as a node parameter so the
  run context reaches the tools.
- `check_rejections` needs the arguments of each failed `propose_return`: match
  `ToolMessage.tool_call_id` with the ids in the last AIMessage's `tool_calls`.
- The per-turn model call counter must be reset each turn (where does a turn start?).
</details>

## Stretch goals

- Use a `RetryPolicy` on the agent node for transient errors before handing off.
- Use input/output schemas (`StateGraph(State, input_schema=..., output_schema=...)`) so
  callers can only send messages, never `handoff_id`.
- Add a `ConversationClosed` check in the API instead of in the graph. Which is better?

## Interview questions

<details><summary>1. Where should guardrails live in an LLM agent?</summary>

In layers, with the important ones in deterministic code. Input guards (PII, injection
heuristics, explicit requests for a human) run before the model. Tool-level authorization
and business rules (eligibility, ownership) run inside the tools or the domain layer. Output
and action guards (proposals that need confirmation, limits) run after the model. Budget and
loop guards run in the orchestration layer. The prompt can *ask* the model to behave, but it
cannot *enforce* anything. A graph makes each guard an explicit, testable node.
</details>

<details><summary>2. Command vs conditional edges: when do you use which?</summary>

Conditional edges keep routing separate from work: the node updates state and a pure
function picks the next node. They are easy to test and visible in the static graph.
`Command` lets a node update state *and* route in one step, which is natural when the decision
is a by-product of the work (we caught an exception, so go to handoff). It is also required
for handing off between agents and from inside tools or subgraphs (`graph=Command.PARENT`).
Declare `destinations` so the graph can still be drawn and validated.
</details>

<details><summary>3. Your state has a counter updated by two parallel branches. What happens?</summary>

Without a reducer, LangGraph raises `InvalidUpdateError`, because two writes to one key in
the same superstep are ambiguous. With a reducer (like `merge_counts` or `operator.add`)
both updates are combined. Design state so that parallel writes are either disjoint keys
or reducible.
</details>

<details><summary>4. How do you test the routing of an agent without an LLM?</summary>

Script the model: a fake chat model returns prepared AIMessages (tool calls or text), like
`ScriptedChatModel`. Then assert on the path and the side effects: which tools ran, whether
the model was called at all, which handoff reason was recorded. Real-model evals measure
*judgement*. Scripted tests prove the *guarantees hold whatever the model says*.
</details>
