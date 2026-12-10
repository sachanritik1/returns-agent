"""Challenge 04: your first StateGraph. Run: uv run pytest challenges/04_first_graph -v"""

import pytest
from _support.fakes import ScriptedChatModel, text, tool_call, tool_calls
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from returns_agent.agent.openrouter import SYSTEM_PROMPT
from returns_agent.lc.context import AgentContext
from returns_agent.lc.graph.react import build_react_graph
from returns_agent.lc.tools import build_tools

CUS_221 = AgentContext(customer_id="CUS-221")


@pytest.fixture
def tools(repo, service):  # type: ignore[no-untyped-def]
    return build_tools(repo, service)


def ask(graph, message: str, context: AgentContext = CUS_221, **config):  # type: ignore[no-untyped-def]
    return graph.invoke({"messages": [HumanMessage(message)]}, config or None, context=context)


def test_graph_has_an_agent_node_and_a_tools_node(tools) -> None:  # type: ignore[no-untyped-def]
    graph = build_react_graph(ScriptedChatModel(script=[]), tools)
    assert {"agent", "tools"} <= set(graph.get_graph().nodes)


def test_a_plain_answer_calls_the_model_once(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[text("Hi! How can I help?")])

    state = ask(build_react_graph(model, tools), "hello")

    assert len(model.calls) == 1
    assert [type(m) for m in state["messages"]] == [HumanMessage, AIMessage]


def test_system_prompt_goes_to_the_model_but_not_into_state(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[text("Hi!")])

    state = ask(build_react_graph(model, tools), "hello")

    first = model.calls[0][0]
    assert isinstance(first, SystemMessage) and first.content == SYSTEM_PROMPT
    assert not any(isinstance(m, SystemMessage) for m in state["messages"]), (
        "keep the prompt out of state: then you can change it without migrating stored conversations"
    )
    assert model.bound_tool_names, "bind the tools to the model so it can call them"


def test_the_loop_runs_a_tool_and_shows_the_result_to_the_model(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2001"}), text("Your lamp was delivered.")])

    state = ask(build_react_graph(model, tools), "where is ORD-2001?")

    assert [type(m) for m in state["messages"]] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert len(model.calls) == 2
    assert isinstance(model.calls[1][-1], ToolMessage), "the model's second call must end with the tool result"


def test_customer_comes_from_the_run_context(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2001"}), text("Not found.")])

    state = ask(build_react_graph(model, tools), "ORD-2001?", context=AgentContext(customer_id="CUS-305"))

    tool_message = state["messages"][2]
    assert isinstance(tool_message, ToolMessage) and tool_message.status == "error"


def test_parallel_tool_calls_all_run(tools) -> None:  # type: ignore[no-untyped-def]
    both = tool_calls(("get_order", {"order_id": "ORD-2001"}), ("get_order", {"order_id": "ORD-2002"}))
    model = ScriptedChatModel(script=[both, text("Both found.")])

    state = ask(build_react_graph(model, tools), "my two orders?")

    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(results) == 2 and all(m.status == "success" for m in results)


def test_propose_return_sets_pending_proposal_id(tools) -> None:  # type: ignore[no-untyped-def]
    propose = tool_call("propose_return", {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"})
    model = ScriptedChatModel(script=[propose, text("Press Confirm.")])

    state = ask(build_react_graph(model, tools), "refund the lamp")

    assert state["pending_proposal_id"] is not None and state["pending_proposal_id"].startswith("PRP-")


def test_a_model_stuck_in_a_loop_is_stopped_by_the_recursion_limit(tools) -> None:  # type: ignore[no-untyped-def]
    forever = [tool_call("get_order", {"order_id": "ORD-2001"}) for _ in range(50)]
    model = ScriptedChatModel(script=forever)

    with pytest.raises(GraphRecursionError):
        ask(build_react_graph(model, tools), "loop", recursion_limit=10)
    assert len(model.calls) <= 10
