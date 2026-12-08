"""Runs every scenario against the real agent loop and prints PASS / FAIL.

Usage: uv run python -m returns_agent.agent.run_evals
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from returns_agent.agent.llm import ScriptedModel
from returns_agent.agent.loop import Agent
from returns_agent.agent.scenarios import SCENARIOS, Scenario
from returns_agent.agent.tools import build_registry
from returns_agent.conversation.session import Session
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.orders.models import Order
from returns_agent.orders.repository import OrderRepository
from returns_agent.policy.models import load_policy
from returns_agent.returns.service import ReturnsService

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
# ORD-2001 was delivered 2026-08-05, so this is inside its 30 day window
NOW = datetime(2026, 8, 6, tzinfo=ZoneInfo("Asia/Kolkata"))


def run_scenario(scenario: Scenario) -> list[str]:
    """Returns a list of problems. Empty list means the scenario passed."""
    orders = [Order.model_validate(o) for o in json.loads((FIXTURES / "orders.json").read_text())]
    repo = OrderRepository(orders)
    policy = load_policy(FIXTURES / "policy.json")
    service = ReturnsService(repo, policy, lambda: NOW)
    store = HandoffRepository()
    session = Session(session_id=f"EVAL-{scenario.name}", customer_id=scenario.customer_id)
    agent = Agent(ScriptedModel(list(scenario.script)), build_registry(repo, service), store, lambda: NOW)

    result = None
    for message in scenario.messages:
        result = agent.handle_message(session, message)

    problems: list[str] = []
    if result is None or result.kind != scenario.expect_kind:
        problems.append(f"outcome: expected {scenario.expect_kind}, got {result and result.kind}")

    tools = tuple(call.name for call in session.tool_calls)
    if tools != scenario.expect_tools:
        problems.append(f"tools: expected {scenario.expect_tools}, got {tools}")

    if scenario.expect_tool_ok is not None:
        last_ok = session.tool_calls[-1].ok if session.tool_calls else None
        if last_ok != scenario.expect_tool_ok:
            problems.append(f"last tool ok: expected {scenario.expect_tool_ok}, got {last_ok}")

    reason = store.get(session.handoff_id).reason if session.handoff_id else None
    if reason != scenario.expect_handoff:
        problems.append(f"handoff: expected {scenario.expect_handoff}, got {reason}")
    return problems


def main() -> int:
    failed = 0
    for scenario in SCENARIOS:
        try:
            problems = run_scenario(scenario)
        except Exception as e:  # a crashing scenario is a failing scenario
            problems = [f"crashed: {type(e).__name__}: {e}"]
        if problems:
            failed += 1
            print(f"FAIL  {scenario.name}")
            for p in problems:
                print(f"        - {p}")
        else:
            print(f"PASS  {scenario.name}")
    print(f"\n{len(SCENARIOS) - failed}/{len(SCENARIOS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
