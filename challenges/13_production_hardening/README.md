# 13 · Production hardening

**Stub:** `src/returns_agent/lc/hardening.py` · **Tests:** `uv run pytest challenges/13_production_hardening -v` · **Needs:** 02

## Why this matters here

LLM APIs time out, rate-limit and have outages, and each call costs money. Before real
customers use this agent you need retries that only retry what can succeed, a fallback
model, client-side rate limiting, a token budget that stops runaway costs, caching for
repeated questions, and safe concurrency for batch jobs. Interviewers ask about each of these.

## Learn first

- `Runnable.with_retry(retry_if_exception_type=..., stop_after_attempt=...)` and
  `with_fallbacks([...])`.
- The openai SDK's exception classes (`openai.RateLimitError`, `APITimeoutError`,
  `APIConnectionError`, `InternalServerError`, `BadRequestError`...). Which are transient?
- `InMemoryRateLimiter` and the `rate_limiter=` parameter of chat models.
- Caches: `InMemoryCache` (core), `SQLiteCache` and Redis caches (langchain-community), `set_llm_cache` (global) vs `cache=` per model.
  What is the cache key?
- Callback handlers can raise only if `raise_error = True`.
- `abatch` with `max_concurrency`.

## Your task

Everything in the stub.

## Done when

All tests pass, and you can explain why `primary.with_fallbacks([backup]).bind_tools(tools)`
does not work.

<details><summary>Hints</summary>

- Bind tools to each model first, wrap each with retries, then add fallbacks.
- `InMemoryRateLimiter(requests_per_second=..., check_every_n_seconds=0.01, max_bucket_size=1)`.
- `model.model_copy(update={"cache": InMemoryCache()})`.
- Check the budget in `on_chat_model_start`, count it in `on_llm_end`.
</details>

## Stretch goals

- Put `resilient_model` inside your guarded graph. Does the handoff on model failure still
  work, and after how many seconds?
- Cache by meaning: a semantic cache using your RAG embeddings (similar questions hit the
  same answer). What can go wrong in customer support? (Hint: "refund ORD-2001" vs "refund ORD-2002".)
- Budget per customer per day instead of per run. Where would that state live?
- Use the provider's prompt caching (OpenAI and Anthropic support it): structure the prompt
  so the system prompt and tools are a stable prefix.

## Interview questions

<details><summary>1. Which LLM API errors do you retry, and how?</summary>

Retry transient ones: timeouts, connection resets, 429 (respecting `Retry-After`), 500/502/503/529.
Use exponential backoff with jitter and a small cap, and keep retries idempotent. Don't retry
400s (bad schema, context too long), 401/403 or content-policy refusals: they fail the same
way again and cost money and latency. Put retries at one layer only (SDK or framework, not
both, or you get 3 × 3 = 9 attempts), and set an overall deadline.
</details>

<details><summary>2. How do you control LLM costs in production?</summary>

Measure first: tokens and cost per request, per feature and per customer, from usage metadata.
Then: route easy tasks to small models, cap context (trimming, summarisation, RAG instead of
stuffing), use provider prompt caching for stable prefixes, cache whole answers where it is
safe, limit agent steps and tokens per run and per user, batch offline work (batch APIs are
cheaper), and set alerts on spend anomalies.
</details>

<details><summary>3. What does a fallback model change for your evals?</summary>

Everything the primary was evaluated on must hold for the fallback too: tool-calling quality,
structured output, refusal behaviour, prompt compatibility. Otherwise an outage silently
lowers quality. Run the eval suite against each fallback, monitor how often fallbacks
fire, and make sure the fallback has the same tools bound and the same guardrails around it.
</details>

<details><summary>4. Why is response caching risky for an agent?</summary>

Agent answers depend on hidden context: who the user is, their orders, the current time,
tool results. Two identical prompts can need different answers. Cache only pure functions of
the input (classification, policy FAQ answers keyed by policy version), include everything
that affects the answer in the key, and never cache across users unless the content is
public.
</details>
