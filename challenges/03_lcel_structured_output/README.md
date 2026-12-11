# 03 · LCEL, structured output, retries and fallbacks

**Stub:** `src/returns_agent/lc/intent.py` · **Tests:** `uv run pytest challenges/03_lcel_structured_output -v` · **Needs:** nothing

## Why this matters here

Your README lists a known weakness: *"Handoff detection by regex. Cheap and predictable, but
it misses unusual phrasings. A classifier would be the upgrade."* The regex also matches
"I **don't** want a human". Here you build that classifier with an LLM, then make it
production-grade: retry once, fall back to the regex if the model is down, and act only on
confident answers.

## Learn first

- Docs → LangChain → **Structured output**, and the Runnable interface (search the docs for
  "Runnable" and "LCEL").
- `ChatPromptTemplate.from_messages([...])` with `{variables}`. Few-shot examples in the system
  message, or as message pairs.
- The `|` operator builds a `RunnableSequence`. Every Runnable has `invoke`, `batch`, `stream`
  and their async versions, plus `with_retry`, `with_fallbacks` and `with_config`. That
  uniformity is the main point of LCEL.
- `model.with_structured_output(PydanticModel)`: how does it work under the hood for a model
  with tool calling? (Hint: look at what `ScriptedChatModel.bound_tool_names` contains.)
  What are the `method=` options ("function_calling", "json_mode", "json_schema")?
- `RunnableLambda` turns any function into a Runnable.

## Your task

`build_intent_prompt`, `build_intent_classifier`, `regex_intent` and `build_handoff_detector`.
Compose Runnables; don't write try/except around `invoke`.

## Done when

All tests pass, and `build_handoff_detector(model).batch([...])` works without you writing
any batching code.

<details><summary>Hints</summary>

- `prompt | model.with_structured_output(HandoffIntent)`.
- `.with_retry(stop_after_attempt=2, wait_exponential_jitter=False)`: in tests you don't want sleeps.
- `.with_fallbacks([RunnableLambda(regex_intent)])`. Fallbacks receive the same input as the
  runnable that failed, so the regex gets `{"message": ...}`.
- Put the threshold check in a final `RunnableLambda`.
</details>

## Stretch goals

- Wire the detector into `handoff/triggers.py` behind a flag, keeping the regex as the
  default. Run the evals both ways with a real model. Which costs more, and by how much?
- Make the classifier cheaper: try a small model, and cache identical messages (challenge 13).
- Use `include_raw=True` in `with_structured_output` and handle a parsing failure explicitly.

## Interview questions

<details><summary>1. Structured output: tool calling vs JSON mode vs JSON schema mode?</summary>

*Tool calling* defines a fake tool whose arguments are your schema and forces the model to
call it. It is widely supported and the arguments are usually valid, but not guaranteed.
*JSON mode* only guarantees syntactically valid JSON, not your schema. *JSON schema / strict
mode* (where the provider supports it) uses constrained decoding, so the output always
matches the schema. In all cases, validate with pydantic anyway and decide what happens on
failure: retry, fall back, or ask a human.
</details>

<details><summary>2. Why compose with LCEL instead of plain Python functions?</summary>

You get a uniform interface: every piece supports sync and async invoke, batch with
concurrency limits, streaming, retries, fallbacks and configuration, and every step shows up
in tracing with no extra code. The cost is indirection and harder debugging. For complex
control flow (loops, branching with state) use LangGraph rather than very long chains.
</details>

<details><summary>3. When should a retry be followed by a fallback, and what should the fallback be?</summary>

Retry when the error is transient: timeouts, 429s, 5xx. Fall back when the dependency is
really unavailable, to something cheaper and more predictable that preserves safety: a
smaller model, cached answers, deterministic rules, or a human. Here the fallback is the old
regex, which errs towards handing off. Make sure the fallback fails *safe* for your domain.
</details>

<details><summary>4. The model returns confidence 0.9. Can you trust it?</summary>

Not as a calibrated probability. A self-reported confidence is just more generated text.
It is useful as a relative signal, but you should calibrate the threshold on a labelled set
of real messages (precision/recall per threshold) and monitor it. Alternatives: log-probs of
the label tokens where available, agreement between several samples, or a small fine-tuned
classifier.
</details>
