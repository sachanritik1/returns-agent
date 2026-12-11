# 04 · Your first graph: the ReAct loop by hand

**Stub:** `src/returns_agent/lc/graph/react.py` · **Tests:** `uv run pytest challenges/04_first_graph -v` · **Needs:** 02

## Why this matters here

`Agent.handle_message` in `agent/loop.py` is a `for` loop: call the model, run a tool, repeat
until it answers. LangGraph makes that loop explicit as nodes and edges, and the framework
then handles persistence, streaming, interrupts and tracing for every step. You build it by
hand first, so the prebuilt agent in challenge 09 is no longer magic.

## Learn first

- Docs → LangGraph → **Overview** and **Graph API** (state, nodes, edges, conditional edges,
  `START`/`END`, compile).
- `MessagesState`: a state with `messages: Annotated[list[AnyMessage], add_messages]`.
  What does the `add_messages` reducer do with a message whose id is already in the list?
- Execution model: nodes run in **supersteps**. A node returns a partial update, reducers
  merge it into state, and edges decide what runs next. Read about "Pregel" in the docs.
- `context_schema=` on `StateGraph` and `graph.invoke(..., context=...)`.
- `recursion_limit` in the config, and `GraphRecursionError`.
- `graph.get_graph().draw_mermaid()` gives you a diagram of your graph for free.

## Your task

`build_react_graph(model, tools, system_prompt, checkpointer=None)` with nodes `agent` and
`tools`, as the stub describes. Use `build_tool_node` from challenge 02 for the tools node.
Accept `checkpointer` and pass it to `compile`. Challenge 06 needs it.

## Done when

All tests pass, and you have pasted the Mermaid diagram of your graph into your NOTES.md.

<details><summary>Hints</summary>

- `model.bind_tools(tools)` once, outside the node function.
- The agent node returns `{"messages": [response]}`. The reducer appends it.
- `graph.add_conditional_edges("agent", route_fn, ["tools", END])`.
- Note what changed compared with the old loop: a single AIMessage with two tool calls now
  runs both tools (in parallel).
</details>

## Stretch goals

- Replace your routing function with `langgraph.prebuilt.tools_condition`. Read its source.
- Write the same graph with the Functional API (`@entrypoint` / `@task`). Which do you prefer, and why?
- Make the model call async (`ainvoke` in an `async def` node) and run with `graph.ainvoke`.

## Interview questions

<details><summary>1. Why model an agent as a graph instead of a while-loop?</summary>

The loop is easy to write but hard to extend: persistence between steps, resuming after a
crash, pausing for human approval, streaming intermediate steps, branching into specialised
sub-flows, and tracing each step all need hooks into the loop. A graph makes every step an
addressable node with typed state, so the runtime can checkpoint after each superstep,
interrupt, replay and stream. For a tiny agent the loop is fine. Once you need any of those
features, the graph pays off.
</details>

<details><summary>2. What is a reducer, and what does add_messages do?</summary>

A reducer is the function that merges a node's update for one state key into the current
value: `new = reducer(old, update)`. Without one, the update overwrites. `add_messages`
appends new messages, replaces a message that has the same id (so you can edit), handles
`RemoveMessage`, and converts dicts or tuples to message objects. Reducers are what make
parallel nodes safe: two branches can both add messages in the same superstep.
</details>

<details><summary>3. How do you stop an agent from looping forever?</summary>

Use several layers: the graph's `recursion_limit` (a hard cap on supersteps, raises
`GraphRecursionError`), a per-turn budget of model calls in state (challenge 05), token or
cost budgets (challenge 13), wall-clock timeouts, and detection of repeated identical tool
calls. Then decide what happens at the limit. Crashing is bad UX: hand off or answer
gracefully.
</details>

<details><summary>4. Where should the system prompt live: in state or added at call time?</summary>

Usually at call time, in the node. Then you can change the prompt without migrating stored
conversations, the prompt is not duplicated in every checkpoint, and it cannot be edited
through state updates. Store it in state only if it really changes per conversation (and
version it).
</details>
