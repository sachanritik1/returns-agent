# 06 · Persistence, time travel and memory

**Stub:** `src/returns_agent/lc/graph/memory.py` · **Tests:** `uv run pytest challenges/06_persistence_and_memory -v` · **Needs:** 04

## Why this matters here

The old `Session` lives in a Python object, so a restart loses every conversation. A
LangGraph **checkpointer** saves the state after every superstep, keyed by thread id. That
gives you multi-turn conversations, crash recovery, the pause/resume of challenge 07, and
"time travel" to inspect or fork any past state. You will also tell apart the two kinds of
memory interviewers ask about.

## Learn first

- Docs → LangGraph → **Persistence** (threads, checkpoints, `get_state`, `get_state_history`,
  `update_state`, replay vs fork), **Time travel**, and **Memory**/**Store**.
- Checkpointer implementations: `InMemorySaver` (tests), `SqliteSaver` (single process),
  `PostgresSaver` (production). They all share the same interface.
- **Short-term memory** is the conversation in this thread (checkpointed state) and must be
  trimmed or summarised to fit the context window. **Long-term memory** is facts across
  threads, in a `BaseStore` with namespaces and optional semantic search.
- `langchain_core.messages.trim_messages` and `count_tokens_approximately`.

## Your task

All functions in the stub. The tests use your `build_react_graph` with a checkpointer.

## Done when

All tests pass, and you can explain from `get_state_history` output how many checkpoints
one turn with one tool call creates, and why.

<details><summary>Hints</summary>

- `sqlite3.connect(path, check_same_thread=False)`, then `SqliteSaver(conn)`.
- `StateSnapshot` has `.values`, `.next`, `.config`, `.metadata`, `.interrupts`. A finished
  turn has `next == ()`.
- To fork, invoke with the snapshot's `config` (it contains a `checkpoint_id`).
- `trim_messages(..., strategy="last", start_on="human", include_system=True, token_counter=count_tokens_approximately)`.
- Namespaces are tuples: `("customers", customer_id, "preferences")`.
</details>

## Stretch goals

- Use `trim_for_model` inside the agent node of your graph, so long conversations never blow
  the context window. Where exactly should it run, and what must you never trim?
- Add a summarisation step: when the history is long, replace old messages with a summary
  (`RemoveMessage` + a `SystemMessage`). Compare with `SummarizationMiddleware` in challenge 09.
- Give the agent a tool that writes to the Store (`runtime.store`), for example
  "the customer prefers exchanges", and read it in the system prompt.
- Run Postgres in Docker and switch to `PostgresSaver`. What do you need to call once at startup?

## Interview questions

<details><summary>1. Short-term vs long-term memory in agents?</summary>

Short-term memory is the state of one conversation (thread): messages and working variables,
persisted by the checkpointer, and bounded by the context window, so you trim, summarise or
select. Long-term memory outlives threads: user preferences, past cases, learned facts,
stored in a database or vector store (LangGraph's `Store`), namespaced per user, read back
selectively (search) and written deliberately (by a tool, or in the background after a
conversation). Mixing them up leads to huge prompts or to agents that forget.
</details>

<details><summary>2. What exactly is a checkpoint, and when is one written?</summary>

A snapshot of the graph state after a superstep, with metadata (step, source, writes) and the
list of next nodes, keyed by `thread_id` and `checkpoint_id`, with a parent pointer. One is
written when the input arrives and after each superstep, and pending writes are saved for
nodes that completed while others in the same superstep failed. That is what enables
resuming after a crash (durable execution), interrupts, and time travel.
</details>

<details><summary>3. How would you scale checkpointing for a high-traffic agent?</summary>

Use a production saver (Postgres, or Redis for speed) with connection pooling. Keep state
small (store large artifacts elsewhere and keep references). Prune old checkpoints with a TTL
or keep only the latest per thread. Choose the durability mode (sync, async or exit) by how
much you can lose. Shard by thread id. Make sure one thread is never run by two workers at
once (a per-thread lock or queue), because two concurrent runs on one thread fork its history.
</details>

<details><summary>4. A customer says "the bot said X yesterday". How do you debug it?</summary>

Load the thread's checkpoint history (or the trace in LangSmith). Find the step where the
model produced X and look at exactly what it saw: the messages, the tool results, the
prompt version. Fork from the checkpoint before that step to reproduce it with a fixed
prompt or model, and turn it into an eval case so it cannot regress.
</details>
