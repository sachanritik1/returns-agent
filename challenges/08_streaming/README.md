# 08 · Streaming to the browser

**Stub:** `src/returns_agent/lc/streaming.py` (and back to `tools.py`) · **Tests:** `uv run pytest challenges/08_streaming -v` · **Needs:** 07

## Why this matters here

A turn with two tool calls and a long answer can take 10 seconds. Users accept that if they
see progress: "Looking up order ORD-2001…", then the answer appearing word by word. LangGraph
can stream several kinds of events from one run. You turn them into a small, stable event
protocol for your UI and send it over Server-Sent Events.

## Learn first

- Docs → LangGraph → **Streaming**: stream modes `values`, `updates`, `messages`, `custom`,
  `debug`; several modes at once give `(mode, chunk)` pairs; `subgraphs=True`.
- `messages` mode yields `(message_chunk, metadata)` for every LLM token, from any node.
  `metadata["langgraph_node"]` tells you which node produced it.
- `custom` mode carries whatever you write with `runtime.stream_writer(...)` or
  `get_stream_writer()` inside nodes and tools.
- An interrupt shows up in `updates` mode under the `__interrupt__` key.
- SSE: `text/event-stream`, blocks of `event: ...\ndata: ...\n\n`. FastAPI's `StreamingResponse`.

## Your task

1. Make `get_order` (challenge 02) report progress with `runtime.stream_writer`.
2. `stream_turn`, `sse_format` and `create_stream_app`.

## Done when

All tests pass. Then, with a real model and `uvicorn`, watch the stream with
`curl -N -X POST localhost:8000/chat/stream -H 'X-Customer-Id: CUS-221' -H 'Content-Type: application/json' -d '{"session_id":"s1","message":"where is ORD-2001?"}'`.

<details><summary>Hints</summary>

- `graph.stream(input, config, context=..., stream_mode=["messages", "updates", "custom"])`.
- In `updates`, the ToolNode's update can be a list (when a tool returned a `Command`).
- Tool-call chunks have empty text: skip them for `token` events.
- Your app event protocol should not depend on LangGraph types: the frontend must not
  break when you upgrade the library.
</details>

## Stretch goals

- An async version with `graph.astream` and an `async def` endpoint. What blocks the event
  loop in the sync version?
- Handle the client disconnecting halfway. Does the graph keep running? Should it?
- Stream `subgraphs=True` events from the supervisor in challenge 11.

## Interview questions

<details><summary>1. How do you stream LLM tokens from a backend to a browser?</summary>

The model API streams chunks over SSE, LangChain yields them as `AIMessageChunk`s, and your
server forwards them (filtered and mapped to your own event types) over SSE or a WebSocket
to the browser, which appends them as they arrive. Also send structured events for tool
progress, errors and the end of the stream, plus a final consolidated message, so the
client can reconcile. Mind proxies that buffer (disable buffering, send heartbeats),
timeouts, and backpressure.
</details>

<details><summary>2. SSE or WebSockets?</summary>

SSE is one-way (server to client) over plain HTTP. It is simple and proxy-friendly, has
automatic reconnection, and fits "request in, stream of events out", which is most chat UIs.
WebSockets are bidirectional and fit real-time collaboration, voice, or cancelling and
steering mid-stream on the same connection. Many teams use SSE for the response plus normal
POSTs for user actions.
</details>

<details><summary>3. What is the difference between the `updates`, `values` and `messages` stream modes?</summary>

`values` emits the full state after each superstep (simple, heavy). `updates` emits only
what each node returned (good for tool progress and interrupts). `messages` emits LLM
tokens as they are generated, with metadata about the node (good for typing effects).
`custom` emits your own events from inside nodes and tools.
</details>
