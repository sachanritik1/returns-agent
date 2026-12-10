# 01 · Chat models and messages

**Stub:** `src/returns_agent/lc/messages.py` · **Tests:** `uv run pytest challenges/01_chat_models -v` · **Needs:** nothing

## Why this matters here

`agent/openrouter.py` builds OpenAI-format dicts by hand, posts them with `urllib`, and
parses the answer with pydantic. That is exactly what a LangChain chat model does, for every
provider. You will swap it in **behind your existing `LanguageModel` protocol**, so the loop
in `agent/loop.py` does not change at all. This is the adapter pattern (also called a
strangler-fig migration): the safest way to bring a framework into a working system.

## Learn first

- Docs → LangChain → **Models** and **Messages**.
- Message classes: `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`. Find out what
  `AIMessage.tool_calls`, `AIMessage.usage_metadata`, `AIMessage.response_metadata`,
  `ToolMessage.tool_call_id` and `ToolMessage.status` are for.
- Content can be a string **or a list of content blocks** (text, images, reasoning, tool use).
  `message.text` flattens that for you. Providers differ here; your code should not care.
- `invoke`, `stream`, `batch` (and `ainvoke`...): every chat model is a Runnable.
- `bind_tools(...)` returns a new Runnable whose calls include the tool schemas. It does not
  change the model, and it is not how tools get executed: the model only *asks*.
- `ChatOpenAI` works with any OpenAI-compatible API (OpenRouter, vLLM, Together, Groq, LiteLLM...)
  through `base_url`. There is also `init_chat_model("provider:model")`.
- Source worth reading: `langchain_core/messages/ai.py` and `langchain_core/messages/tool.py`.

## Your task

1. `to_langchain_messages`: the same job as `build_messages` in `openrouter.py`, with
   LangChain classes. Each stored `ToolCall` becomes an `AIMessage` with a tool call followed
   by the `ToolMessage` that answers it, linked by the same id.
2. `to_model_reply`: an `AIMessage` back into your `ModelReply`.
3. `LangChainModel`: bind the tools once in `__init__`, then convert, invoke and convert back
   in `reply`. Test `test_langchain_model_drives_the_existing_agent_loop` runs your old
   `Agent` with it.
4. `make_chat_model`: a `ChatOpenAI` pointed at OpenRouter. The key goes in as a `SecretStr`.

## Done when

All tests pass, and you can explain why the AIMessage carrying a tool call must come
**before** its ToolMessage, with matching ids (try breaking it against a real API and read
the error).

<details><summary>Hints</summary>

- Tool call dicts look like `{"name": ..., "args": {...}, "id": ...}`: `args` is a dict here,
  not a JSON string as on the wire. LangChain converts for you.
- `ToolMessage(content=..., tool_call_id=..., status="error")`.
- `ChatOpenAI(model=..., api_key=SecretStr(...), base_url=..., temperature=0, timeout=..., max_retries=2)`.
- The registry's `tool_definition(spec)` already produces OpenAI tool dicts, and `bind_tools`
  accepts those as well as `@tool` functions and pydantic classes.
</details>

## Stretch goals

- Run `uv run --env-file .env python -m returns_agent.agent.run_evals --real` with the
  OpenRouter adapter replaced by `LangChainModel(make_chat_model(settings), registry)`. Do the
  results match? (Edit `real_model` in `run_evals.py` on a branch.)
- Stream a reply: `for chunk in model.stream(messages)`. What is an `AIMessageChunk`, and what
  does `chunk1 + chunk2` do? Why do tool call arguments arrive as `tool_call_chunks`?
- Swap providers with `init_chat_model`. What changed in `response_metadata`?

## Interview questions

<details><summary>1. Walk me through what happens on the wire when an LLM "calls a tool".</summary>

The client sends the conversation plus JSON schemas of the tools. The model does not run
anything: it returns a message whose content is (or includes) a structured request
`{name, arguments, id}`. *Your code* validates the arguments, runs the function, and sends the
result back as a `tool` message carrying the same id. Then it calls the model again so it can
use the result. The loop repeats until the model answers with plain text. The id pairs each
result with its request, which matters when the model asks for several tools at once.
Providers reject a tool result that has no matching request.
</details>

<details><summary>2. Why put a framework behind your own interface instead of using it everywhere?</summary>

It keeps the blast radius small: the loop, tests and guardrails did not change, so you can
compare old and new with the same evals and roll back. It also keeps the domain independent
of a fast-moving library (LangChain had a major API reset in v1). The cost is a bit of
glue code, and you lose framework features that need to see the whole loop (tracing,
streaming), which is why the next challenges move the loop itself.
</details>

<details><summary>3. What's the difference between `content`, `text`, `tool_calls` and `additional_kwargs` on an AIMessage?</summary>

`content` is the raw payload: a string or a list of typed blocks (text, image, reasoning,
tool_use...). `text` is a convenience that joins the text blocks. `tool_calls` is LangChain's
provider-independent parsed list of tool requests. `additional_kwargs` holds raw
provider-specific extras (older code read `function_call` from there). `usage_metadata` gives
token counts in a standard shape, and `response_metadata` gives provider details such as the
finish reason and model name.
</details>

<details><summary>4. Temperature 0: is the model now deterministic?</summary>

No. It reduces sampling randomness, but batching on the provider's side, floating-point
nondeterminism and silent model updates still change outputs. That is why the original
README runs real-model evals several times (`--runs 3`) and reports pass rates. Determinism
belongs in code (eligibility, authorization), not in the model.
</details>
