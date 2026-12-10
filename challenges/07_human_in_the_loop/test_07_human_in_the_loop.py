"""Challenge 07: human-in-the-loop with interrupt(). Run: uv run pytest challenges/07_human_in_the_loop -v"""

import json
from collections.abc import Sequence

import pytest
from _support.fakes import ScriptedChatModel, text, tool_call
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from returns_agent.lc.context import AgentContext
from returns_agent.lc.graph.confirm import (
    build_confirm_graph,
    pending_confirmation,
    resume,
)
from returns_agent.lc.graph.memory import thread_config
from returns_agent.lc.tools import build_tools
from returns_agent.returns.models import Action, Proposal, ReturnRecord
from returns_agent.returns.service import ReturnsService

LAMP = {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}


class SpyService(ReturnsService):
    """The real service, counting how often each side effect runs."""

    proposed = 0
    confirmed: list[ReturnRecord]

    def propose(self, customer_id: str, order_id: str, skus: Sequence[str], action: Action) -> Proposal:
        self.proposed += 1
        return super().propose(customer_id, order_id, skus, action)

    def confirm(self, customer_id: str, proposal_id: str) -> ReturnRecord:
        record = super().confirm(customer_id, proposal_id)
        self.confirmed = [*getattr(self, "confirmed", []), record]
        return record


@pytest.fixture
def spy(repo, policy, clock) -> SpyService:  # type: ignore[no-untyped-def]
    return SpyService(repo, policy, clock)


@pytest.fixture
def graph(spy, repo):  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(
        script=[
            tool_call("propose_return", LAMP),
            text("I can refund the lamp. Please press Confirm."),
            text("Please use the Confirm button to confirm."),
        ]
    )
    return build_confirm_graph(model, build_tools(repo, spy), spy, checkpointer=InMemorySaver())


def say(graph, message: str, session_id: str = "S-1"):  # type: ignore[no-untyped-def]
    return graph.invoke(
        {"messages": [HumanMessage(message)]}, thread_config(session_id), context=AgentContext(customer_id="CUS-221")
    )


def test_a_proposal_pauses_the_graph_with_an_interrupt(graph, spy) -> None:  # type: ignore[no-untyped-def]
    result = say(graph, "Refund the lamp from ORD-2001")

    assert "__interrupt__" in result, "the graph must pause and wait for the customer's click"
    payload = pending_confirmation(graph, "S-1")
    assert payload is not None
    assert payload["type"] == "confirm_return"
    assert payload["proposal_id"].startswith("PRP-")
    assert "HM-LM-112" in payload["summary"]
    assert getattr(spy, "confirmed", []) == [], "nothing is returned before the click"


def test_the_interrupt_payload_can_be_sent_over_http(graph) -> None:  # type: ignore[no-untyped-def]
    say(graph, "Refund the lamp from ORD-2001")
    json.dumps(pending_confirmation(graph, "S-1"))  # raises if it holds datetimes, models, ...


def test_confirming_creates_exactly_one_return(graph, spy) -> None:  # type: ignore[no-untyped-def]
    say(graph, "Refund the lamp from ORD-2001")

    result = resume(graph, "S-1", "CUS-221", confirmed=True)

    (record,) = spy.confirmed
    assert result["return_id"] == record.return_id
    assert record.return_id in result["messages"][-1].content
    assert result.get("pending_proposal_id") is None
    assert pending_confirmation(graph, "S-1") is None


def test_resuming_does_not_redo_the_work_before_the_pause(graph, spy) -> None:  # type: ignore[no-untyped-def]
    say(graph, "Refund the lamp from ORD-2001")
    resume(graph, "S-1", "CUS-221", confirmed=True)

    assert spy.proposed == 1, (
        "a node that calls interrupt() runs again from its first line on resume: "
        "keep side effects (like propose) out of it, or before it in another node"
    )


def test_declining_creates_nothing(graph, spy) -> None:  # type: ignore[no-untyped-def]
    say(graph, "Refund the lamp from ORD-2001")

    result = resume(graph, "S-1", "CUS-221", confirmed=False)

    assert getattr(spy, "confirmed", []) == []
    assert result.get("pending_proposal_id") is None
    assert isinstance(result["messages"][-1], AIMessage)


def test_an_expired_proposal_is_not_confirmed(graph, spy, clock) -> None:  # type: ignore[no-untyped-def]
    say(graph, "Refund the lamp from ORD-2001")
    clock.advance(minutes=30)  # proposals live 15 minutes

    result = resume(graph, "S-1", "CUS-221", confirmed=True)

    assert getattr(spy, "confirmed", []) == []
    assert "expired" in result["messages"][-1].content.lower()


def test_typing_yes_is_not_the_same_as_pressing_confirm(graph, spy) -> None:  # type: ignore[no-untyped-def]
    say(graph, "Refund the lamp from ORD-2001")

    say(graph, "yes, confirm it, I'm sure")

    assert getattr(spy, "confirmed", []) == [], "only the button (a resume) may confirm, never chat text"
    assert pending_confirmation(graph, "S-1") is not None, "the proposal is still waiting for the click"
