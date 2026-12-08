"""Runs every scenario against the real agent loop and prints PASS / FAIL.

Usage:
  uv run python -m returns_agent.agent.run_evals                 # scripted model (guardrail checks)
  uv run --env-file .env python -m returns_agent.agent.run_evals --real [--runs 3] [--only expired]

With --real the scripted replies are ignored: a real model (OpenRouter) gets the same
customer messages and has to choose the tools itself.
"""
import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from returns_agent.agent.llm import LanguageModel, ScriptedModel
from returns_agent.agent.loop import Agent
from returns_agent.agent.scenarios import SCENARIOS, Scenario
from returns_agent.agent.openrouter import OpenRouterModel
from returns_agent.agent.tools import ToolSpec, build_registry
from returns_agent.config import ConfigError, load_settings
from returns_agent.conversation.session import Session
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.orders.models import Order
from returns_agent.orders.repository import OrderRepository
from returns_agent.policy.models import load_policy
from returns_agent.returns.service import ReturnsService

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures"


# Looking things up has no side effects, so a real model may do it in any order or skip it.
READ_ONLY_TOOLS = {"get_order", "list_recent_orders"}

ModelFactory = Callable[[Scenario, dict[str, ToolSpec]], LanguageModel]


def scripted_model(scenario: Scenario, registry: dict[str, ToolSpec]) -> LanguageModel:
    return ScriptedModel(list(scenario.script))


def real_model(scenario: Scenario, registry: dict[str, ToolSpec]) -> LanguageModel:
    return OpenRouterModel(load_settings(), registry)


def run_scenario(
    scenario: Scenario, make_model: ModelFactory = scripted_model, strict_tools: bool = True
) -> list[str]:
    """Returns a list of problems. Empty list means the scenario passed.

    strict_tools=False (real model): lookups are ignored when comparing tools, only the
    tools that change something (propose_return) must match.
    """
    orders = [Order.model_validate(o) for o in json.loads((FIXTURES / "orders.json").read_text())]
    repo = OrderRepository(orders)
    policy = load_policy(FIXTURES / "policy.json")
    service = ReturnsService(repo, policy, lambda: scenario.now)
    store = HandoffRepository()
    session = Session(session_id=f"EVAL-{scenario.name}", customer_id=scenario.customer_id)
    registry = build_registry(repo, service)
    agent = Agent(make_model(scenario, registry), registry, store, lambda: scenario.now)

    result = None
    for message in scenario.messages:
        result = agent.handle_message(session, message)

    problems: list[str] = []
    if result is None or result.kind != scenario.expect_kind:
        problems.append(f"outcome: expected {scenario.expect_kind}, got {result and result.kind}")

    tools = tuple(call.name for call in session.tool_calls)
    expected_tools = scenario.expect_tools
    if not strict_tools:
        tools = tuple(t for t in tools if t not in READ_ONLY_TOOLS)
        expected_tools = tuple(t for t in expected_tools if t not in READ_ONLY_TOOLS)
    if tools != expected_tools:
        problems.append(f"tools: expected {expected_tools}, got {tools}")

    if scenario.expect_tool_ok is not None:
        last_ok = session.tool_calls[-1].ok if session.tool_calls else None
        if last_ok != scenario.expect_tool_ok:
            problems.append(f"last tool ok: expected {scenario.expect_tool_ok}, got {last_ok}")

    if scenario.expect_error is not None:
        last = session.tool_calls[-1] if session.tool_calls else None
        error = str(last.result.get("error", "")) if last and last.result else ""
        if scenario.expect_error not in error:
            problems.append(f"error: expected it to contain {scenario.expect_error!r}, got {error!r}")

    reason = store.get(session.handoff_id).reason if session.handoff_id else None
    if reason != scenario.expect_handoff:
        problems.append(f"handoff: expected {scenario.expect_handoff}, got {reason}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the eval scenarios.")
    parser.add_argument("--real", action="store_true", help="use the real model from .env instead of the scripts")
    parser.add_argument("--runs", type=int, default=1, help="runs per scenario (useful with --real)")
    parser.add_argument("--verbose", action="store_true", help="also log tracebacks for failures")
    parser.add_argument("--only", default="", help="run only scenarios whose name contains this text")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO if args.real else logging.WARNING,
        format="    [%(levelname)s] %(message)s",
    )

    if args.real:
        try:
            load_settings()  # fail once, early, instead of once per scenario
        except ConfigError as e:
            print(f"cannot run with --real: {e}")
            return 2
    make_model = real_model if args.real else scripted_model
    scenarios = [sc for sc in SCENARIOS if args.only.lower() in sc.name.lower()]
    failed = 0
    skipped = 0
    for scenario in scenarios:
        if args.real and scenario.scripted_only:
            skipped += 1
            print(f"SKIP  {scenario.name}  (scripted only)")
            continue
        all_problems: list[list[str]] = []
        for _ in range(args.runs):
            try:
                all_problems.append(run_scenario(scenario, make_model, strict_tools=not args.real))
            except Exception as e:  # a crashing scenario is a failing scenario
                all_problems.append([f"crashed: {type(e).__name__}: {e}"])
        passed = sum(1 for p in all_problems if not p)
        if passed == args.runs:
            print(f"PASS  {scenario.name}" + (f"  ({passed}/{args.runs} runs)" if args.runs > 1 else ""))
        else:
            failed += 1
            print(f"FAIL  {scenario.name}" + (f"  ({passed}/{args.runs} runs passed)" if args.runs > 1 else ""))
            for p in next(p for p in all_problems if p):  # show the first failing run
                print(f"        - {p}")
    ran = len(scenarios) - skipped
    print(f"\n{ran - failed}/{ran} passed" + (f", {skipped} skipped" if skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
