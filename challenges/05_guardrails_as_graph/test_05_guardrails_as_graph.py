"""Challenge 05: guardrails and handoff as graph nodes.

Run: uv run pytest challenges/05_guardrails_as_graph -v
"""

import pytest
from _support.fakes import ScriptedChatModel, text, tool_call
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from returns_agent.conversation.models import Role
from returns_agent.handoff.models import HandoffReason
from returns_agent.lc.context import AgentContext
from returns_agent.lc.graph.guarded import (
    build_guarded_graph,
    merge_counts,
    to_handoff_record,
)
from returns_agent.lc.tools import build_tools

CUS_221 = AgentContext(customer_id="CUS-221")
HEADPHONES = {"order_id": "ORD-2002", "skus": ["EL-HP-200"], "action": "refund"}


@pytest.fixture
def tools(repo, service):  # type: ignore[no-untyped-def]
    return build_tools(repo, service)


@pytest.fixture
def make_graph(tools, handoffs, clock):  # type: ignore[no-untyped-def]
    def make(model, extra_tools=(), **kwargs):  # type: ignore[no-untyped-def]
        return build_guarded_graph(model, [*tools, *extra_tools], handoffs, clock, **kwargs)

    return make


def say(graph, message: str, thread: str | None = None):  # type: ignore[no-untyped-def]
    config = {"configurable": {"thread_id": thread}} if thread else None
    return graph.invoke({"messages": [HumanMessage(message)]}, config, context=CUS_221)


# --- the reducer -----------------------------------------------------------------


def test_merge_counts_adds_counts_per_key() -> None:
    assert merge_counts({"a": 1}, {"a": 1, "b": 1}) == {"a": 2, "b": 1}
    assert merge_counts(None, {"a": 1}) == {"a": 1}
    assert merge_counts({"a": 2}, {}) == {"a": 2}


def test_merge_counts_does_not_mutate_its_inputs() -> None:
    left = {"a": 1}
    merge_counts(left, {"a": 5})
    assert left == {"a": 1}, "reducers must be pure: LangGraph may call them again on replay"


# --- the graph -------------------------------------------------------------------


def test_graph_has_the_guard_nodes(make_graph) -> None:  # type: ignore[no-untyped-def]
    nodes = set(make_graph(ScriptedChatModel(script=[])).get_graph().nodes)
    assert {"guard_input", "agent", "tools", "check_rejections", "handoff"} <= nodes


def test_normal_conversation_does_not_hand_off(make_graph, handoffs) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2001"}), text("Delivered on Aug 5.")])

    state = say(make_graph(model), "Where is ORD-2001?")

    assert state.get("handoff_id") is None
    assert state["messages"][-1].content == "Delivered on Aug 5."
    assert handoffs.list_all() == []


def test_asking_for_a_human_hands_off_before_the_model_is_called(make_graph, handoffs) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[])

    state = say(make_graph(model), "I want to speak to a human.")

    assert model.calls == [], "a request for a person is decided in code, the model is never asked"
    assert state["handoff_id"] is not None
    (record,) = handoffs.list_all()
    assert record.reason == HandoffReason.CUSTOMER_REQUESTED
    assert record.customer_id == "CUS-221", "the customer id comes from the run context"


def test_three_rejections_of_the_same_request_hand_off(make_graph, handoffs) -> None:  # type: ignore[no-untyped-def]
    # ORD-2003 is not delivered yet, so every proposal for it is rejected.
    shirt = {"order_id": "ORD-2003", "skus": ["AP-TS-031"], "action": "refund"}
    model = ScriptedChatModel(script=[tool_call("propose_return", shirt) for _ in range(3)])

    state = say(make_graph(model), "Refund my shirt. Keep trying!")

    assert len(model.calls) == 3
    assert state["handoff_id"] is not None
    assert handoffs.list_all()[0].reason == HandoffReason.REJECTED_N_TIMES


def test_rejections_are_counted_across_turns(make_graph, handoffs) -> None:  # type: ignore[no-untyped-def]
    shirt = {"order_id": "ORD-2003", "skus": ["AP-TS-031"], "action": "refund"}
    script = []
    for _ in range(3):
        script += [tool_call("propose_return", shirt), text("Sorry, it is not eligible.")]
    graph = make_graph(ScriptedChatModel(script=script), checkpointer=InMemorySaver())

    for message in ["Refund my shirt.", "Please try again.", "Try once more."]:
        state = say(graph, message, thread="t-1")

    assert state["handoff_id"] is not None
    assert handoffs.list_all()[0].reason == HandoffReason.REJECTED_N_TIMES


def test_model_failure_hands_off(make_graph, handoffs) -> None:  # type: ignore[no-untyped-def]
    state = say(make_graph(ScriptedChatModel(script=[TimeoutError("model API down")])), "hi")

    assert state["handoff_id"] is not None
    assert handoffs.list_all()[0].reason == HandoffReason.UNEXPECTED_FAILURE


def test_unexpected_tool_failure_hands_off_once(make_graph, handoffs) -> None:  # type: ignore[no-untyped-def]
    @tool
    def flaky_lookup(order_id: str) -> str:
        """Simulates a broken dependency."""
        raise RuntimeError("database is down")

    model = ScriptedChatModel(script=[tool_call("flaky_lookup", {"order_id": "ORD-2001"})])

    state = say(make_graph(model, extra_tools=[flaky_lookup]), "check ORD-2001")

    assert state["handoff_id"] is not None
    assert [r.reason for r in handoffs.list_all()] == [HandoffReason.UNEXPECTED_FAILURE], "exactly one handoff"


def test_too_many_model_calls_hand_off(make_graph, handoffs) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2001"}) for _ in range(20)])

    state = say(make_graph(model, max_model_calls=4), "loop")

    assert len(model.calls) == 4
    assert state["handoff_id"] is not None
    assert handoffs.list_all()[0].reason == HandoffReason.TOO_MANY_STEPS


def test_a_handed_off_conversation_stays_handed_off(make_graph, handoffs) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[text("should never be said")])
    graph = make_graph(model, checkpointer=InMemorySaver())

    first = say(graph, "Let me talk to a real person", thread="t-2")
    second = say(graph, "hello? anyone?", thread="t-2")

    assert second["handoff_id"] == first["handoff_id"]
    assert model.calls == []
    assert len(handoffs.list_all()) == 1


# --- converting back to the domain record ---------------------------------------


def test_to_handoff_record_rebuilds_transcript_and_tool_calls(clock) -> None:  # type: ignore[no-untyped-def]
    messages = [
        HumanMessage("refund the lamp from ORD-2001"),
        AIMessage("", tool_calls=[{"name": "get_order", "args": {"order_id": "ORD-2001"}, "id": "c1"}]),
        ToolMessage('{"orderId": "ORD-2001"}', tool_call_id="c1", status="success"),
        AIMessage("", tool_calls=[{"name": "propose_return", "args": HEADPHONES, "id": "c2"}]),
        ToolMessage("Error: not eligible", tool_call_id="c2", status="error"),
        AIMessage("Sorry, that item is not eligible."),
    ]

    record = to_handoff_record(messages, "CUS-221", HandoffReason.REJECTED_N_TIMES, clock())

    assert [(m.role, m.text) for m in record.transcript] == [
        (Role.CUSTOMER, "refund the lamp from ORD-2001"),
        (Role.AGENT, "Sorry, that item is not eligible."),
    ]
    assert [(c.name, c.ok) for c in record.tool_calls] == [("get_order", True), ("propose_return", False)]
    assert record.tool_calls[1].arguments == HEADPHONES
    assert record.order_id == "ORD-2002", "the last order the tools looked at helps the human agent"
    assert record.customer_id == "CUS-221"

