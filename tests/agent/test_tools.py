from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from returns_agent.agent.llm import ToolRequest
from returns_agent.agent.tools import StrictArgs, ToolSpec, build_registry, run_tool
from returns_agent.conversation.session import Session
from returns_agent.orders.repository import OrderRepository
from returns_agent.policy.models import Policy
from returns_agent.returns.service import ReturnsService

IST = ZoneInfo("Asia/Kolkata")
# ORD-2001 (CUS-221): one home item HM-LM-112, delivered 2026-08-05, 30 day window
INSIDE_WINDOW = datetime(2026, 8, 6, tzinfo=IST)
OUTSIDE_WINDOW = datetime(2026, 11, 13, tzinfo=IST)


class MutableClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def session() -> Session:
    return Session(session_id="S-1", customer_id="CUS-221")


@pytest.fixture
def clock() -> MutableClock:
    return MutableClock(INSIDE_WINDOW)


@pytest.fixture
def service(repo: OrderRepository, policy: Policy, clock: MutableClock) -> ReturnsService:
    return ReturnsService(repo, policy, clock)


@pytest.fixture
def registry(repo: OrderRepository, service: ReturnsService) -> dict[str, ToolSpec]:
    return build_registry(repo, service)


def test_get_order_returns_the_order_without_customer_id(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    call = run_tool(registry, session, ToolRequest("get_order", {"order_id": "ORD-2001"}))

    assert call.ok is True
    assert call.result["order_id"] == "ORD-2001"
    assert "customer_id" not in call.result


def test_list_recent_orders_is_newest_first_and_only_the_customers(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    call = run_tool(registry, session, ToolRequest("list_recent_orders", {}))

    assert call.ok is True
    assert [o["order_id"] for o in call.result] == ["ORD-2003", "ORD-2002", "ORD-2001"]


def test_list_recent_orders_respects_limit(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    call = run_tool(registry, session, ToolRequest("list_recent_orders", {"limit": 1}))

    assert [o["order_id"] for o in call.result] == ["ORD-2003"]


def test_unknown_tool_fails(registry: dict[str, ToolSpec], session: Session) -> None:
    call = run_tool(registry, session, ToolRequest("delete_everything", {}))

    assert call.ok is False
    assert "delete_everything" in call.result["error"]


def test_customer_id_in_arguments_is_rejected(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    request = ToolRequest("get_order", {"order_id": "ORD-2004", "customer_id": "CUS-305"})

    call = run_tool(registry, session, request)

    assert call.ok is False
    assert "customer_id" in call.result["error"]


def test_missing_argument_is_reported(registry: dict[str, ToolSpec], session: Session) -> None:
    call = run_tool(registry, session, ToolRequest("get_order", {}))

    assert call.ok is False
    assert "order_id" in call.result["error"]


def test_foreign_and_missing_orders_fail_the_same_way(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    foreign = run_tool(registry, session, ToolRequest("get_order", {"order_id": "ORD-2004"}))
    missing = run_tool(registry, session, ToolRequest("get_order", {"order_id": "ORD-9999"}))

    assert foreign.ok is missing.ok is False
    assert foreign.result == missing.result


def test_schemas_never_mention_customer_id(registry: dict[str, ToolSpec]) -> None:
    for spec in registry.values():
        assert "customer_id" not in spec.args_model.model_json_schema()["properties"]


def test_registry_keys_match_tool_names(registry: dict[str, ToolSpec]) -> None:
    for key, spec in registry.items():
        assert key == spec.name


def test_unexpected_errors_are_not_swallowed(session: Session) -> None:
    def boom(session: Session, args: Any) -> Any:
        raise RuntimeError("database is down")

    registry = {"boom": ToolSpec("boom", StrictArgs, boom)}

    with pytest.raises(RuntimeError):
        run_tool(registry, session, ToolRequest("boom", {}))


PROPOSE = {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}


def test_propose_return_sets_the_pending_proposal(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    call = run_tool(registry, session, ToolRequest("propose_return", PROPOSE))

    assert call.ok is True
    assert call.result["proposal_id"] == session.pending_proposal_id
    assert session.pending_proposal_id is not None
    assert "customer_id" not in call.result


def test_propose_return_does_not_create_a_return_yet(
    registry: dict[str, ToolSpec], session: Session, service: ReturnsService
) -> None:
    call = run_tool(registry, session, ToolRequest("propose_return", PROPOSE))

    # nothing is created until the customer confirms through the API
    assert "return_id" not in call.result
    # and the model has no way to confirm
    assert "confirm_return" not in registry


def test_ineligible_proposal_fails_and_leaves_nothing_pending(
    registry: dict[str, ToolSpec], session: Session, clock: MutableClock
) -> None:
    clock.now = OUTSIDE_WINDOW

    call = run_tool(registry, session, ToolRequest("propose_return", PROPOSE))

    assert call.ok is False
    assert session.pending_proposal_id is None


def test_second_proposal_replaces_the_first(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    first = run_tool(registry, session, ToolRequest("propose_return", PROPOSE))
    second = run_tool(registry, session, ToolRequest("propose_return", {**PROPOSE, "action": "exchange"}))

    assert first.result["proposal_id"] != second.result["proposal_id"]
    assert session.pending_proposal_id == second.result["proposal_id"]


def test_proposal_for_another_customers_order_fails(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    request = ToolRequest("propose_return", {**PROPOSE, "order_id": "ORD-2004", "skus": ["EL-CH-010"]})

    call = run_tool(registry, session, request)

    assert call.ok is False
    assert session.pending_proposal_id is None


def test_proposal_without_skus_is_rejected(
    registry: dict[str, ToolSpec], session: Session
) -> None:
    call = run_tool(registry, session, ToolRequest("propose_return", {**PROPOSE, "skus": []}))

    assert call.ok is False
    assert "skus" in call.result["error"]
    assert session.pending_proposal_id is None


def test_every_tool_has_a_description(registry: dict[str, ToolSpec]) -> None:
    assert all(spec.description for spec in registry.values())
