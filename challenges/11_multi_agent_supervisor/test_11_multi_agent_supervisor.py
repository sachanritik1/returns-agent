"""Challenge 11: a supervisor routing to specialist agents.

Run: uv run pytest challenges/11_multi_agent_supervisor -v
"""

from typing import Any

import pytest
from _support.fakes import ScriptedChatModel, structured, text, tool_call
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from returns_agent.handoff.models import HandoffReason
from returns_agent.lc.context import AgentContext
from returns_agent.lc.graph.memory import thread_config
from returns_agent.lc.graph.react import build_react_graph
from returns_agent.lc.graph.supervisor import build_supervisor_graph
from returns_agent.lc.rag import PolicyAnswer
from returns_agent.lc.tools import build_tools

LAMP = {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}


def route(destination: str) -> Any:
    return structured("Route", destination=destination, reason="test")


class FakePolicyChain:
    """Stands in for the RAG chain from challenge 10."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    def __call__(self, inputs: dict[str, Any]) -> PolicyAnswer:
        self.questions.append(inputs["question"])
        return PolicyAnswer(answer="Refunds are issued within 5 business days.", citations=["Refunds"])


@pytest.fixture
def world(repo, service, handoffs, clock):  # type: ignore[no-untyped-def]
    def make(router_script, returns_script=()):  # type: ignore[no-untyped-def]
        router = ScriptedChatModel(script=list(router_script))
        returns_model = ScriptedChatModel(script=list(returns_script))
        policy = FakePolicyChain()
        graph = build_supervisor_graph(
            router,
            build_react_graph(returns_model, build_tools(repo, service)),
            RunnableLambda(policy),
            handoffs,
            clock,
            checkpointer=InMemorySaver(),
        )
        return graph, router, returns_model, policy

    return make


def say(graph, message: str):  # type: ignore[no-untyped-def]
    return graph.invoke(
        {"messages": [HumanMessage(message)]}, thread_config("S-1"), context=AgentContext(customer_id="CUS-221")
    )


def test_graph_has_a_router_and_three_specialists(world) -> None:  # type: ignore[no-untyped-def]
    graph, *_ = world([])
    assert {"router", "returns_agent", "policy_expert", "human"} <= set(graph.get_graph().nodes)


def test_policy_questions_go_to_the_policy_expert(world) -> None:  # type: ignore[no-untyped-def]
    graph, _router, returns_model, policy = world([route("policy_expert")])

    state = say(graph, "How long do refunds take?")

    assert policy.questions == ["How long do refunds take?"]
    assert returns_model.calls == [], "the other specialists are not involved"
    answer = state["messages"][-1].content
    assert "5 business days" in answer and "Refunds" in answer, "show the customer the source"
    assert state["route"] == "policy_expert"


def test_return_requests_go_to_the_returns_agent_subgraph(world) -> None:  # type: ignore[no-untyped-def]
    graph, _router, returns_model, policy = world(
        [route("returns_agent")], [tool_call("propose_return", LAMP), text("Please press Confirm.")]
    )

    state = say(graph, "Refund the lamp from ORD-2001")

    assert len(returns_model.calls) == 2
    assert policy.questions == []
    assert state["messages"][-1].content == "Please press Confirm."
    assert state["pending_proposal_id"].startswith("PRP-"), "the subgraph's state flows back into the parent"


def test_the_router_sees_the_conversation_and_answers_with_structured_output(world) -> None:  # type: ignore[no-untyped-def]
    graph, router, *_ = world([route("policy_expert")])

    say(graph, "Can I exchange for another size?")

    assert router.bound_tool_names == ["Route"]
    assert router.calls[0][-1].content == "Can I exchange for another size?"


def test_human_route_hands_off(world, handoffs) -> None:  # type: ignore[no-untyped-def]
    graph, _router, returns_model, policy = world([route("human")])

    state = say(graph, "This is the third time I'm writing, I'm furious!")

    assert state["handoff_id"] is not None
    assert handoffs.list_all()[0].reason == HandoffReason.CUSTOMER_REQUESTED
    assert returns_model.calls == [] and policy.questions == []


def test_a_broken_router_fails_safe_to_a_human(world, handoffs) -> None:  # type: ignore[no-untyped-def]
    graph, *_ = world([TimeoutError("router down")])

    state = say(graph, "Refund my lamp")

    assert state["handoff_id"] is not None
    assert handoffs.list_all()[0].reason == HandoffReason.UNEXPECTED_FAILURE


def test_every_turn_is_routed_again(world) -> None:  # type: ignore[no-untyped-def]
    graph, router, returns_model, _policy = world(
        [route("policy_expert"), route("returns_agent")], [text("Which order is it?")]
    )

    say(graph, "How long do refunds take?")
    state = say(graph, "OK then refund my lamp")

    assert len(router.calls) == 2
    assert state["route"] == "returns_agent"
    returns_saw = [m.content for m in returns_model.calls[0]]
    assert "How long do refunds take?" in returns_saw, "specialists share one conversation history"
