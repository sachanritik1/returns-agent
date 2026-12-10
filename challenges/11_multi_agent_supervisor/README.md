# 11 · Multi-agent: a supervisor and specialists

**Stub:** `src/returns_agent/lc/graph/supervisor.py` · **Tests:** `uv run pytest challenges/11_multi_agent_supervisor -v` · **Needs:** 06, 10

## Why this matters here

Your returns agent should not answer policy trivia from memory, and the policy expert
should not be able to call `propose_return`. A supervisor routes each customer message to
the right specialist: the returns agent (tools), the policy expert (RAG), or a human. Each
specialist has a small prompt and only the tools it needs, so it is easier to test,
cheaper, and safer.

## Learn first

- Docs → LangChain → **Multi-agent** (supervisor, handoffs, tool-calling patterns) and
  LangGraph → **Subgraphs**.
- A compiled graph can be added directly as a node. Keys that parent and child share
  (like `messages`) flow both ways, and the run context is passed down.
- A router is just structured output: `model.with_structured_output(Route)`, then `Command(goto=...)`.
- Other patterns: "agents as tools" (the supervisor calls specialists like tools), swarms
  (agents hand off to each other with `Command(graph=Command.PARENT, goto=...)`).

## Your task

`build_supervisor_graph`. The tests give you a scripted router model, your react graph as
the returns specialist, and a fake policy chain.

## Done when

All tests pass, and your NOTES.md answers: would you actually ship this supervisor, or one
agent with four tools? Argue with numbers (calls per turn, latency, failure modes).

<details><summary>Hints</summary>

- Show the router only the recent human and AI text messages, not tool calls. That is cheaper
  and avoids confusing it.
- `graph.add_node("returns_agent", returns_agent_graph)`.
- Reuse `to_handoff_record` from challenge 05 for the human node.
</details>

## Stretch goals

- Rewrite it as "agents as tools": the supervisor is a `create_agent` whose tools call the
  specialists. Compare the traces.
- Let the policy expert hand back to the returns agent when the question is about a
  specific order (`Command(goto="returns_agent")`).
- Stream with `subgraphs=True` and label tokens by specialist in the UI.

## Interview questions

<details><summary>1. When is multi-agent better than one agent with many tools?</summary>

When the tasks need different instructions, tools or permissions (least privilege), when
one prompt with all the rules starts to conflict with itself, when tool selection degrades
because there are too many tools, or when different teams own different specialists. The
costs: more model calls and latency, routing errors that cascade, harder debugging, and
context lost between agents. Start with one agent. Split when evals show confusion between
tasks, or when security needs isolation.
</details>

<details><summary>2. Supervisor vs swarm vs agents-as-tools?</summary>

*Supervisor*: a central router decides who acts next. It is predictable and easy to audit,
but adds a hop each turn. *Swarm or handoffs*: agents transfer control to each other
directly. There are fewer hops and the conversation feels natural, but control flow is
harder to reason about. *Agents as tools*: one orchestrating agent calls the others like
functions and keeps control of the conversation. Specialists stay stateless and the
orchestrator stays in charge.
</details>

<details><summary>3. The router misroutes 5% of messages. How do you find and fix that?</summary>

Log every route decision with its reason and outcome. Build a labelled routing eval set
(including ambiguous and multi-intent messages) and measure a confusion matrix per
destination. Fix with better route descriptions, few-shot examples, a fallback route for
low confidence, or letting specialists hand back when a message is out of scope. Make the
failure mode safe: here an unknown or failed route goes to a human.
</details>
