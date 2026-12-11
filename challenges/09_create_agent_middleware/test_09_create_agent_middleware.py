"""Challenge 09: create_agent and middleware. Run: uv run pytest challenges/09_create_agent_middleware -v"""

import pytest
from _support.fakes import ScriptedChatModel, text, tool_call
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from returns_agent.agent.openrouter import SYSTEM_PROMPT
from returns_agent.handoff.models import HandoffReason
from returns_agent.lc.agent_v1 import build_agent
from returns_agent.lc.context import AgentContext
from returns_agent.lc.tools import build_tools

CUS_221 = AgentContext(customer_id="CUS-221")
LAMP = {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}


@pytest.fixture
def tools(repo, service):  # type: ignore[no-untyped-def]
    return build_tools(repo, service)


def say(agent, message: str, context: AgentContext = CUS_221, thread: str | None = None):  # type: ignore[no-untyped-def]
    config = {"configurable": {"thread_id": thread}} if thread else None
    return agent.invoke({"messages": [HumanMessage(message)]}, config, context=context)


def test_happy_path_uses_the_tools_the_system_prompt_and_the_context(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("propose_return", LAMP), text("Please press Confirm.")])

    state = say(build_agent(model, tools), "Refund the lamp from ORD-2001")

    assert isinstance(model.calls[0][0], SystemMessage) and model.calls[0][0].content == SYSTEM_PROMPT
    assert state["pending_proposal_id"].startswith("PRP-"), "add pending_proposal_id to the agent's state schema"
    assert state["messages"][-1].content == "Please press Confirm."


def test_asking_for_a_human_ends_the_run_without_calling_the_model(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[])

    state = say(build_agent(model, tools), "Can I talk to a real person please")

    assert model.calls == []
    assert state["handoff_reason"] == HandoffReason.CUSTOMER_REQUESTED


def test_expected_tool_errors_go_back_to_the_model(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2004"}), text("I can't find that order.")])

    state = say(build_agent(model, tools), "Where is ORD-2004?")  # CUS-305's order

    result = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert result.status == "error" and "Order not found" in result.text
    assert state.get("handoff_reason") is None
    assert len(model.calls) == 2


def test_unexpected_tool_errors_stop_the_agent_and_hand_off(tools) -> None:  # type: ignore[no-untyped-def]
    @tool
    def flaky_lookup(order_id: str) -> str:
        """Simulates a broken dependency."""
        raise RuntimeError("database is down: host=10.0.0.12 password=hunter2")

    model = ScriptedChatModel(script=[tool_call("flaky_lookup", {"order_id": "ORD-2001"}), text("should not run")])

    state = say(build_agent(model, [*tools, flaky_lookup]), "check ORD-2001")

    assert state["handoff_reason"] == HandoffReason.UNEXPECTED_FAILURE
    assert len(model.calls) == 1, "after an unexpected failure the model must not be called again"
    tool_result = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert "hunter2" not in tool_result.text, "never show internal error details to the model (or the customer)"


def test_emails_and_card_numbers_never_reach_the_model(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[text("Thanks, noted.")])

    say(build_agent(model, tools), "I'm bob@example.com and paid with card 4111 1111 1111 1111")

    seen = model.calls[0][-1].text
    assert "bob@example.com" not in seen
    assert "4111 1111 1111 1111" not in seen and "4111111111111111" not in seen


def test_model_calls_are_limited_per_run(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2001"}) for _ in range(20)])

    say(build_agent(model, tools, max_model_calls=3), "loop forever")

    assert len(model.calls) == 3


def test_handoff_sticks_across_turns(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[text("should not run")])
    agent = build_agent(model, tools, checkpointer=InMemorySaver())

    say(agent, "I want a human", thread="t-1")
    state = say(agent, "hello?", thread="t-1")

    assert model.calls == []
    assert state["handoff_reason"] == HandoffReason.CUSTOMER_REQUESTED
