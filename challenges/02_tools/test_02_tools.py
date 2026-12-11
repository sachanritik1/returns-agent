"""Challenge 02: tools and injected runtime context. Run: uv run pytest challenges/02_tools -v"""

import json
from typing import Annotated, Any, TypedDict

import pytest
from _support.fakes import tool_calls
from langchain_core.messages import AnyMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph, add_messages

from returns_agent.lc.context import AgentContext
from returns_agent.lc.tools import build_tool_node, build_tools


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    pending_proposal_id: str | None


def run_tools(tools: list[BaseTool], customer_id: str, *calls: tuple[str, dict[str, Any]]) -> State:
    """Run the requested tool calls through your ToolNode inside a one-node graph."""
    graph = StateGraph(State, context_schema=AgentContext)
    graph.add_node("tools", build_tool_node(tools))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    request = tool_calls(*calls)
    result = graph.compile().invoke(
        {"messages": [request], "pending_proposal_id": None}, context=AgentContext(customer_id=customer_id)
    )
    return result  # type: ignore[return-value]


def tool_messages(state: State) -> list[ToolMessage]:
    return [m for m in state["messages"] if isinstance(m, ToolMessage)]


@pytest.fixture
def tools(repo, service) -> list[BaseTool]:  # type: ignore[no-untyped-def]
    return build_tools(repo, service)


# --- what the model sees ---------------------------------------------------------


def test_three_tools_with_descriptions(tools) -> None:  # type: ignore[no-untyped-def]
    assert sorted(t.name for t in tools) == ["get_order", "list_recent_orders", "propose_return"]
    for t in tools:
        assert len(t.description) > 20, f"{t.name} needs a description: it is the model's only documentation"


def test_model_visible_schemas_never_mention_the_customer(tools) -> None:  # type: ignore[no-untyped-def]
    by_name = {t.name: t.tool_call_schema.model_json_schema() for t in tools}

    assert set(by_name["get_order"]["properties"]) == {"order_id"}
    assert set(by_name["list_recent_orders"]["properties"]) == {"limit"}
    assert set(by_name["propose_return"]["properties"]) == {"order_id", "skus", "action"}
    propose = json.dumps(by_name["propose_return"])
    assert '"refund"' in propose and '"exchange"' in propose, "action must be an enum the model can see"
    dumped = json.dumps(by_name)
    assert "customer_id" not in dumped and "customerId" not in dumped and "runtime" not in dumped


# --- running the tools ------------------------------------------------------------


def test_get_order_returns_the_order_without_the_customer_id(tools) -> None:  # type: ignore[no-untyped-def]
    (message,) = tool_messages(run_tools(tools, "CUS-221", ("get_order", {"order_id": "ORD-2001"})))

    assert message.status == "success"
    assert "HM-LM-112" in str(message.content)
    assert "CUS-221" not in str(message.content), "do not echo the customer id back to the model"


def test_someone_elses_order_looks_missing(tools) -> None:  # type: ignore[no-untyped-def]
    (message,) = tool_messages(run_tools(tools, "CUS-305", ("get_order", {"order_id": "ORD-2001"})))

    assert message.status == "error"
    assert "Order not found" in str(message.content)


def test_customer_id_smuggled_into_the_arguments_is_never_used(tools) -> None:  # type: ignore[no-untyped-def]
    state = run_tools(tools, "CUS-305", ("get_order", {"order_id": "ORD-2001", "customer_id": "CUS-221"}))
    (message,) = tool_messages(state)

    assert message.status == "error", "the session's customer always wins over anything the model sends"


def test_list_recent_orders_only_lists_this_customers_orders(tools) -> None:  # type: ignore[no-untyped-def]
    (message,) = tool_messages(run_tools(tools, "CUS-221", ("list_recent_orders", {"limit": 2})))

    content = str(message.content)
    assert message.status == "success"
    assert "ORD-2003" in content and "ORD-2002" in content  # newest two
    assert "ORD-2001" not in content and "ORD-2004" not in content


def test_propose_return_stores_the_pending_proposal_in_graph_state(tools) -> None:  # type: ignore[no-untyped-def]
    args = {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}
    state = run_tools(tools, "CUS-221", ("propose_return", args))
    (message,) = tool_messages(state)

    assert message.status == "success"
    assert state["pending_proposal_id"] is not None
    assert state["pending_proposal_id"].startswith("PRP-")
    assert state["pending_proposal_id"] in str(message.content)


def test_ineligible_and_unknown_items_are_errors_the_model_can_read(tools) -> None:  # type: ignore[no-untyped-def]
    state = run_tools(
        tools,
        "CUS-221",
        ("propose_return", {"order_id": "ORD-2003", "skus": ["AP-TS-031"], "action": "refund"}),  # not delivered
        ("propose_return", {"order_id": "ORD-2001", "skus": ["NOPE-1"], "action": "refund"}),  # not in the order
    )

    assert [m.status for m in tool_messages(state)] == ["error", "error"]
    assert "not delivered" in str(tool_messages(state)[0].content)
    assert state["pending_proposal_id"] is None


def test_bad_arguments_go_back_to_the_model_instead_of_crashing(tools) -> None:  # type: ignore[no-untyped-def]
    state = run_tools(
        tools,
        "CUS-221",
        ("propose_return", {"order_id": "ORD-2001", "skus": [], "action": "refund"}),
        ("propose_return", {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "steal"}),
        ("confirm_return", {"proposal_id": "PRP-1"}),  # a tool that does not exist
    )

    assert [m.status for m in tool_messages(state)] == ["error", "error", "error"]


def test_unexpected_errors_are_not_hidden_from_the_caller(tools) -> None:  # type: ignore[no-untyped-def]
    @tool
    def flaky_lookup(order_id: str) -> str:
        """Simulates a bug or an outage in a dependency."""
        raise RuntimeError("database is down")

    with pytest.raises(RuntimeError, match="database is down"):
        run_tools([*tools, flaky_lookup], "CUS-221", ("flaky_lookup", {"order_id": "ORD-2001"}))

