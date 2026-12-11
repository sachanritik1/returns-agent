"""Challenge 13: production hardening. Run: uv run pytest challenges/13_production_hardening -v"""

import asyncio
import time
from typing import Any

import pytest
from _support.fakes import ScriptedChatModel, text
from langchain_core.messages import HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableLambda

from returns_agent.lc.hardening import (
    TokenBudgetExceeded,
    TokenBudgetHandler,
    answer_all,
    cached,
    make_rate_limiter,
    resilient_model,
    with_transient_retry,
)
from returns_agent.lc.tools import build_tools

# --- retries: only for errors that can go away ---------------------------------------


def test_transient_errors_are_retried() -> None:
    model = ScriptedChatModel(script=[TimeoutError("slow"), ConnectionError("reset"), text("ok")])

    assert with_transient_retry(model, attempts=3).invoke("hi").content == "ok"
    assert len(model.calls) == 3


def test_permanent_errors_are_not_retried() -> None:
    model = ScriptedChatModel(script=[ValueError("bad request: invalid schema"), text("never")])

    with pytest.raises(ValueError):
        with_transient_retry(model, attempts=3).invoke("hi")
    assert len(model.calls) == 1, "retrying a 400 just fails again, slower and for more money"


# --- fallbacks -------------------------------------------------------------------------


def test_fallback_model_answers_when_the_primary_is_down(repo, service) -> None:  # type: ignore[no-untyped-def]
    primary = ScriptedChatModel(script=[TimeoutError("down")] * 3)
    backup = ScriptedChatModel(script=[text("Backup here.")])

    model = resilient_model(primary, [backup], build_tools(repo, service))

    assert model.invoke([HumanMessage("hi")]).content == "Backup here."
    assert len(primary.calls) == 3, "retry the primary for transient errors before falling back"


def test_every_model_in_the_chain_gets_the_tools(repo, service) -> None:  # type: ignore[no-untyped-def]
    primary, backup = ScriptedChatModel(script=[]), ScriptedChatModel(script=[])

    resilient_model(primary, [backup], build_tools(repo, service))

    expected = ["get_order", "list_recent_orders", "propose_return"]
    assert sorted(primary.bound_tool_names) == expected
    assert sorted(backup.bound_tool_names) == expected, "bind tools to each model, then add the fallbacks"


# --- rate limiting -------------------------------------------------------------------------


def test_rate_limiter_spaces_out_model_calls() -> None:
    limiter = make_rate_limiter(requests_per_second=20)
    assert isinstance(limiter, InMemoryRateLimiter)
    model = ScriptedChatModel(script=[text("a"), text("b"), text("c")], rate_limiter=limiter)

    start = time.monotonic()
    for _ in range(3):
        model.invoke("hi")

    assert time.monotonic() - start >= 0.09, "3 calls at 20/s take at least ~0.1 s"


# --- cost control ---------------------------------------------------------------------------


def test_token_budget_stops_further_model_calls() -> None:
    model = ScriptedChatModel(
        script=[text("a", input_tokens=60, output_tokens=20), text("b", input_tokens=40, output_tokens=10), text("c")]
    )
    budget = TokenBudgetHandler(max_tokens=100)
    config: Any = {"callbacks": [budget]}

    model.invoke("1", config=config)  # 80 used
    model.invoke("2", config=config)  # starts at 80 (< 100), ends at 130
    with pytest.raises(TokenBudgetExceeded):
        model.invoke("3", config=config)  # already over: refuse before spending more
    assert budget.used == 130
    assert len(model.calls) == 2


def test_identical_prompts_are_served_from_the_cache() -> None:
    model = cached(ScriptedChatModel(script=[text("Our policy is 30 days."), text("something else")]))

    first = model.invoke("What is the return window for home items?")
    second = model.invoke("What is the return window for home items?")

    assert first.content == second.content == "Our policy is 30 days."
    assert len(model.calls) == 1  # type: ignore[attr-defined]


# --- async fan-out ------------------------------------------------------------------------------


def test_answer_all_runs_concurrently_but_within_the_limit() -> None:
    running = 0
    peak = 0

    async def slow_echo(x: int) -> int:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        running -= 1
        return x * 2

    results = asyncio.run(answer_all(RunnableLambda(slow_echo), list(range(10)), max_concurrency=3))

    assert results == [x * 2 for x in range(10)], "results come back in input order"
    assert 1 < peak <= 3
