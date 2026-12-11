# 02 · Tools and runtime context

**Stub:** `src/returns_agent/lc/tools.py` · **Tests:** `uv run pytest challenges/02_tools -v` · **Needs:** nothing

## Why this matters here

Your most important design decision was: *`customer_id` is never a tool argument*. In
`agent/tools.py` you enforced it by passing the session into each tool. In LangChain the
same idea is **runtime context**: per-run data that tools can read but the model cannot see
or set. Get this right and a prompt injection cannot make the agent act for another customer.

## Learn first

- Docs → LangChain → **Tools**, and LangChain → **Runtime** / **Context engineering**.
- `@tool`: the function name, type hints and docstring become the schema the model sees.
  Inspect `my_tool.tool_call_schema.model_json_schema()` (what the model sees) and
  `my_tool.args_schema` (what is validated).
- `ToolRuntime`: a parameter type that LangChain fills in and hides from the model. It gives
  you `runtime.context`, `runtime.state`, `runtime.store`, `runtime.tool_call_id` and
  `runtime.stream_writer`.
- **Context vs state**: context is fixed for a run (who the user is, config). State changes
  as the graph runs (messages, pending proposal). The user id goes in context.
- A tool can return `Command(update={...})` to write to graph state. It must then also
  include the `ToolMessage` that answers the call itself.
- `ToolNode` (from `langgraph.prebuilt`) runs the tool calls of the last AIMessage, in
  parallel, and turns errors into messages according to `handle_tool_errors`.
- Source worth reading: `langgraph/prebuilt/tool_node.py` (search for `handle_tool_errors`,
  `ToolInvocationError`, and `_inject`).

## Your task

`build_tools(repo, service)` with three tools, and `build_tool_node(tools)`. The docstrings
in the stub list every rule. The tests run your tools through your ToolNode inside a
one-node graph, with `context=AgentContext(customer_id=...)`.

## Done when

All tests pass, and you can explain what happens when the model sends
`{"order_id": "ORD-2001", "customer_id": "CUS-221"}` as CUS-305.

<details><summary>Hints</summary>

- `def get_order(order_id: str, runtime: ToolRuntime[AgentContext]) -> dict[str, Any]`:
  `ToolRuntime` is imported from `langchain.tools`.
- Constraints on parameters: `skus: Annotated[list[str], Field(min_length=1)]`.
- `Action` from `returns/models.py` is a `Literal`, so it becomes an enum in the schema.
- `ToolNode(tools, handle_tool_errors=(...exception types...))`: what does ToolNode raise
  when the model's arguments fail validation? It subclasses `ToolException`.
- The default error text that ToolNode sends to the model looks like
  `Error: OrderNotFoundError('Order not found')\n Please fix your mistakes.` That is fine here,
  but think about what it would leak for an unexpected error (challenge 09).
</details>

## Stretch goals

- Write `get_order` once with `StructuredTool.from_function(..., args_schema=GetOrderArgs)`
  and reuse your existing pydantic models. Where does the injected runtime go then?
- Read how `ToolNode` runs several tool calls (threads? asyncio?). What does that mean for a
  tool with side effects?
- Add `response_format="content_and_artifact"` to `list_recent_orders`: a short summary for
  the model, the full data as an artifact for your UI.

## Interview questions

<details><summary>1. How do you stop an agent from accessing another user's data?</summary>

Never let the model choose the identity. The authenticated user id comes from the session
and is injected into tools at run time (LangChain's `ToolRuntime.context`, or `InjectedState`
or `InjectedToolArg`). It is absent from the schema, and anything the model sends under that
name is ignored. Authorization is enforced in the data layer (`repo.get_order(customer_id, ...)`),
and "not yours" looks exactly like "does not exist", so nothing about other users' data
leaks. A prompt can then only ever act as the user who is already logged in.
</details>

<details><summary>2. Which errors should a tool return to the model, and which should crash?</summary>

Return the expected, recoverable ones: invalid arguments, not found, not eligible. The model
can fix its call or explain the problem to the user. Let unexpected ones (bugs, outages)
propagate, so they reach your handoff, alerting and tracing logic instead of being
"explained away" by the model. Returning everything to the model hides incidents. Crashing on
everything gives a terrible experience for ordinary "no" answers. Keep an explicit allow-list
of expected errors, as `EXPECTED_ERRORS` does.
</details>

<details><summary>3. What makes a good tool description?</summary>

Write it for the model, not for developers. Say when to use the tool and when not to, what
it returns, and its side effects or preconditions ("only PROPOSES, the customer must press
Confirm"). Use precise argument names and types, and enums instead of free strings. Fewer,
well-separated tools beat many overlapping ones. Descriptions are prompt engineering, and you
should evaluate changes to them like any other prompt change.
</details>

<details><summary>4. A tool needs to change graph state. How?</summary>

Return `Command(update={...})`, including the `ToolMessage` for the call (built with the
injected `tool_call_id`). The alternative is to return data and have a later node copy it
into state. That is more explicit but spreads one action over two places. Never mutate state
objects in place inside a tool: updates go through reducers and checkpoints.
</details>
