"""Challenge 06: checkpointers, threads, time travel, short- and long-term memory.

Run: uv run pytest challenges/06_persistence_and_memory -v
"""

import pytest
from _support.fakes import ScriptedChatModel, text, tool_call
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from returns_agent.conversation.models import Role
from returns_agent.lc.context import AgentContext
from returns_agent.lc.graph.memory import (
    conversation_history,
    recall,
    remember,
    rewind,
    sqlite_checkpointer,
    thread_config,
    trim_for_model,
)
from returns_agent.lc.graph.react import build_react_graph
from returns_agent.lc.tools import build_tools

CUS_221 = AgentContext(customer_id="CUS-221")


@pytest.fixture
def tools(repo, service):  # type: ignore[no-untyped-def]
    return build_tools(repo, service)


def say(graph, session_id: str, message: str, config=None):  # type: ignore[no-untyped-def]
    return graph.invoke({"messages": [HumanMessage(message)]}, config or thread_config(session_id), context=CUS_221)


def test_thread_config() -> None:
    assert thread_config("S-1") == {"configurable": {"thread_id": "S-1"}}


def test_a_thread_remembers_earlier_turns(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[text("Hi Ritik!"), text("You said your name is Ritik.")])
    graph = build_react_graph(model, tools, checkpointer=InMemorySaver())

    say(graph, "S-1", "Hi, I'm Ritik")
    say(graph, "S-1", "What's my name?")  # only the new message is sent in

    second_call = [m.content for m in model.calls[1]]
    assert "Hi, I'm Ritik" in second_call, "the checkpointer must give the model the earlier turns"


def test_threads_are_isolated(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[text("Hi!"), text("Hello stranger.")])
    graph = build_react_graph(model, tools, checkpointer=InMemorySaver())

    say(graph, "S-1", "My secret is 42")
    say(graph, "S-2", "What's my secret?")

    assert "My secret is 42" not in [m.content for m in model.calls[1]]


def test_conversation_history_shows_only_what_people_said(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2001"}), text("It was delivered.")])
    graph = build_react_graph(model, tools, checkpointer=InMemorySaver())

    say(graph, "S-1", "Where is ORD-2001?")

    assert conversation_history(graph, "S-1") == [
        (Role.CUSTOMER, "Where is ORD-2001?"),
        (Role.AGENT, "It was delivered."),
    ]


def test_sqlite_checkpoints_survive_a_restart(tools, tmp_path) -> None:  # type: ignore[no-untyped-def]
    db = tmp_path / "checkpoints.sqlite"
    with sqlite_checkpointer(db) as saver:
        graph = build_react_graph(ScriptedChatModel(script=[text("Noted.")]), tools, checkpointer=saver)
        say(graph, "S-9", "Remember me")

    # a new process: new connection, new graph object, same file
    with sqlite_checkpointer(db) as saver:
        graph = build_react_graph(ScriptedChatModel(script=[]), tools, checkpointer=saver)
        assert conversation_history(graph, "S-9") == [(Role.CUSTOMER, "Remember me"), (Role.AGENT, "Noted.")]


def test_rewind_forks_the_conversation_before_a_turn(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[text("A1"), text("A2"), text("A2 again")])
    graph = build_react_graph(model, tools, checkpointer=InMemorySaver())
    say(graph, "S-1", "Q1")
    say(graph, "S-1", "Q2 (with a typo)")

    fork = rewind(graph, "S-1", turn=2)
    say(graph, "S-1", "Q2 fixed", config=fork)

    assert conversation_history(graph, "S-1") == [
        (Role.CUSTOMER, "Q1"),
        (Role.AGENT, "A1"),
        (Role.CUSTOMER, "Q2 fixed"),
        (Role.AGENT, "A2 again"),
    ]
    old_branch = [
        s for s in graph.get_state_history(thread_config("S-1"))
        if any(getattr(m, "content", "") == "Q2 (with a typo)" for m in s.values.get("messages", []))
    ]
    assert old_branch, "time travel forks: the old branch is still in the history"


def test_rewind_rejects_turns_that_do_not_exist(tools) -> None:  # type: ignore[no-untyped-def]
    graph = build_react_graph(ScriptedChatModel(script=[text("A1")]), tools, checkpointer=InMemorySaver())
    say(graph, "S-1", "Q1")
    with pytest.raises(ValueError):
        rewind(graph, "S-1", turn=5)


def test_trim_keeps_the_system_prompt_and_starts_on_a_customer_message() -> None:
    long_history = [SystemMessage("You are a returns agent.")]
    for i in range(30):
        long_history += [
            HumanMessage(f"question {i} " + "blah " * 20),
            AIMessage("", tool_calls=[{"name": "get_order", "args": {"order_id": f"O-{i}"}, "id": f"c{i}"}]),
            ToolMessage("{}", tool_call_id=f"c{i}"),
            AIMessage(f"answer {i} " + "blah " * 20),
        ]

    trimmed = trim_for_model(long_history, max_tokens=300)

    assert len(trimmed) < len(long_history)
    assert isinstance(trimmed[0], SystemMessage)
    assert isinstance(trimmed[1], HumanMessage), "never start on a ToolMessage: providers reject orphan tool results"
    assert trimmed[-1].content == long_history[-1].content, "the most recent messages are kept"


def test_long_term_memory_is_per_customer_and_shared_across_threads() -> None:
    store = InMemoryStore()

    remember(store, "CUS-221", "preferred_action", {"value": "exchange"})
    remember(store, "CUS-305", "preferred_action", {"value": "refund"})

    assert recall(store, "CUS-221") == {"preferred_action": {"value": "exchange"}}
    assert recall(store, "CUS-305") == {"preferred_action": {"value": "refund"}}
    assert recall(store, "CUS-999") == {}
