# Learn LangChain and LangGraph by migrating this agent

You built a returns agent by hand: your own loop, your own tool registry, your own model
adapter, your own evals. That is the best possible starting point, because now every
framework feature has something to replace, and you will know exactly what it does for you
and what it costs.

These 14 challenges migrate the agent to **LangChain v1** and **LangGraph v1** step by step.
Each one is a failing test suite plus a stub module with the signatures and a spec. You
make the tests pass. No API key and no network are needed: the tests use a scripted fake
model (`_support/fakes.py`), so they are fast and deterministic.

The rule that makes this more than a tutorial: **the guarantees in the main README must
survive the migration.** Rules live in code, not in the prompt. `customer_id` never comes from
the model. The model proposes and only a button confirms. Unexpected failures go to a human.
Several tests exist only to catch a framework feature that quietly breaks one of these.

## Setup

```bash
uv sync
uv run pytest challenges/01_chat_models -v     # red: that's the starting line
```

The new dependencies (langchain, langchain-openai, langgraph, langgraph-checkpoint-sqlite,
langchain-text-splitters, langsmith, numpy) are already in `pyproject.toml`.

## How to work

1. Read the challenge README. Do the "Learn first" reading **before** you open the stub.
2. Open the stub in `src/returns_agent/lc/` and read the docstrings: they are the spec.
3. Run that challenge's tests, make them pass one by one. **Do not edit the tests**. If you
   think one is wrong, write down why. That makes a good interview story too.
4. Answer the interview questions at the bottom of the README **out loud or in writing**,
   before you open the answers. Put your answers in `challenges/NN_.../NOTES.md`.
5. Do at least one stretch goal per track. Commit after each challenge.

Check where you are at any time:

```bash
uv run python challenges/progress.py
```

Optional, but worth it once a challenge is green: run your code against a real model.
`cp .env.example .env`, fill in your OpenRouter key and a model that supports tools, and use
`make_chat_model(load_settings())` from challenge 01 instead of the fake.

## The roadmap

| # | Challenge | You learn | Interview topics |
|---|---|---|---|
| **Track A · LangChain core** ||||
| 01 | [Chat models & messages](01_chat_models/README.md) | `BaseChatModel`, message types, tool-call ids, content blocks, `bind_tools`, the adapter pattern | What is in an AIMessage? How does tool calling work on the wire? |
| 02 | [Tools & runtime context](02_tools/README.md) | `@tool`, schemas, `ToolRuntime`, context vs state, tools returning `Command`, `ToolNode` error handling | How do you stop the LLM from acting as another user? |
| 03 | [LCEL & structured output](03_lcel_structured_output/README.md) | prompt templates, the Runnable protocol, `with_structured_output`, `with_retry`, `with_fallbacks`, `batch` | Structured output vs JSON mode; making LLM calls reliable |
| **Track B · LangGraph** ||||
| 04 | [Your first graph](04_first_graph/README.md) | `StateGraph`, nodes, edges, conditional edges, `MessagesState`, recursion limit, parallel tool calls | Why a graph and not a while-loop? What is a superstep? |
| 05 | [Guardrails as a graph](05_guardrails_as_graph/README.md) | custom state, reducers, `Command(goto, update)`, routing priorities, failure handling | Reducers; where do guardrails live in an agent? |
| 06 | [Persistence & memory](06_persistence_and_memory/README.md) | checkpointers, threads, `get_state_history`, time travel and forks, `trim_messages`, the Store | Short- vs long-term memory; scaling checkpointers |
| 07 | [Human-in-the-loop](07_human_in_the_loop/README.md) | `interrupt()`, `Command(resume=...)`, why the interrupted node re-runs, idempotency | Approval flows; "what runs twice when you resume?" |
| 08 | [Streaming](08_streaming/README.md) | stream modes `messages` / `updates` / `custom`, `stream_writer`, Server-Sent Events with FastAPI | Token streaming end to end; SSE vs WebSockets |
| **Track C · Agents in production** ||||
| 09 | [create_agent & middleware](09_create_agent_middleware/README.md) | `create_agent`, middleware hooks, `jump_to`, PII redaction, call limits, the prebuilt vs custom graph trade-off | When would you NOT use the prebuilt agent? |
| 10 | [RAG over the policy](10_rag_policy/README.md) | loaders, header-aware splitting, embeddings, vector stores, score thresholds, citations, hit rate | Chunking strategy; hallucinated citations; evaluating retrieval |
| 11 | [Multi-agent supervisor](11_multi_agent_supervisor/README.md) | router with structured output, subgraphs, shared state, fail-safe routing | Supervisor vs swarm vs one agent with many tools |
| 12 | [Observability & evals](12_observability_and_evals/README.md) | callbacks, run metadata, LangSmith tracing, trajectory evals, LLM-as-judge, porting your eval suite | How do you evaluate an agent? Offline vs online evals |
| 13 | [Production hardening](13_production_hardening/README.md) | transient-only retries, model fallbacks, rate limiting, token budgets, caching, async fan-out | Cost and latency control; which errors do you retry? |
| 14 | [Capstone: the chat API](14_capstone_chat_api/README.md) | everything together behind FastAPI: persistence, HITL over HTTP, per-session locks, thread ownership | System design: "design a support agent for 1M users" |

Order: go top to bottom. If you want to jump around, these are the real dependencies
(a test that errors with `NotImplementedError: Challenge 02` in a fixture is telling you to
finish 02 first):

- 01, 02, 03, 10: none
- 04 needs 02 · 05 and 06 need 04 · 07 needs 04 and 06 · 08 needs 07
- 09 needs 02 · 11 needs 06 and 10 · 12 needs 05 · 13 needs 02 · 14 needs 05, 06 and 07

Budget about 2 to 4 hours per challenge. The capstone takes a weekend.

## Where things are

```
challenges/
  README.md            this file
  INTERVIEW.md         question bank, system-design prompts, and how to present this project
  progress.py          per-challenge pass/fail table
  conftest.py          shared fixtures: repo, policy, service, handoffs, a movable clock
  _support/fakes.py    ScriptedChatModel and KeywordEmbeddings (read it: "how do you test LLM code?")
  NN_name/             README.md (the challenge) + test_NN_name.py (the spec you make pass)
src/returns_agent/lc/  the stubs you fill in; the old agent in returns_agent/agent stays untouched
src/returns_agent/policy/returns_policy.md   the policy document for RAG (challenge 10)
```

`uv run pytest` still runs only the original `tests/` suite, so your main suite stays green
while challenges are in progress. Run challenges explicitly with `uv run pytest challenges`.

## Reading

- Official docs: https://docs.langchain.com (Python → LangChain, Python → LangGraph, LangSmith).
  The v1 docs reorganised everything; older tutorials use APIs that are now deprecated
  (`create_react_agent`, `AgentExecutor`, `ConversationBufferMemory`, `LLMChain`). If a blog post
  uses those, it predates v1: know them for interviews, don't write new code with them.
- The source is in `.venv/lib/python3.12/site-packages/`. Reading `langgraph/prebuilt/tool_node.py`
  and `langchain/agents/factory.py` teaches more than most tutorials. Each README points at
  the files worth reading.
