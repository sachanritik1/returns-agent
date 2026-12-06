from typing import Any

import pytest

from returns_agent.agent.llm import ToolRequest
from returns_agent.agent.tools import StrictArgs, ToolSpec, build_registry, run_tool
from returns_agent.conversation.session import Session
from returns_agent.orders.repository import OrderRepository


@pytest.fixture
def session() -> Session:
    return Session(session_id="S-1", customer_id="CUS-221")


@pytest.fixture
def registry(repo: OrderRepository) -> dict[str, ToolSpec]:
    return build_registry(repo)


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
