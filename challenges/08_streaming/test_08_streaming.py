"""Challenge 08: streaming tokens, tool progress and interrupts over SSE.

Run: uv run pytest challenges/08_streaming -v
"""

import json

import pytest
from _support.fakes import ScriptedChatModel, text, tool_call
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from returns_agent.lc.graph.confirm import build_confirm_graph
from returns_agent.lc.graph.react import build_react_graph
from returns_agent.lc.streaming import create_stream_app, sse_format, stream_turn
from returns_agent.lc.tools import build_tools

ANSWER = "Your lamp from ORD-2001 was delivered on August 5."


@pytest.fixture
def tools(repo, service):  # type: ignore[no-untyped-def]
    return build_tools(repo, service)


@pytest.fixture
def graph(tools):  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2001"}), text(ANSWER)])
    return build_react_graph(model, tools, checkpointer=InMemorySaver())


def events(graph, message: str = "Where is ORD-2001?", customer_id: str = "CUS-221"):  # type: ignore[no-untyped-def]
    return list(stream_turn(graph, "S-1", customer_id, message))


def test_tokens_arrive_one_by_one_and_add_up_to_the_answer(graph) -> None:  # type: ignore[no-untyped-def]
    tokens = [e["text"] for e in events(graph) if e["type"] == "token"]

    assert len(tokens) > 3, "stream_mode='messages' gives you the model's tokens as they are generated"
    assert "".join(tokens) == ANSWER


def test_tool_events_come_before_the_answer(graph) -> None:  # type: ignore[no-untyped-def]
    kinds = [e["type"] for e in events(graph)]

    assert kinds.index("tool_start") < kinds.index("tool_end") < kinds.index("token")


def test_tool_events_name_the_tool_and_say_if_it_worked(tools) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[tool_call("get_order", {"order_id": "ORD-2001"}), text("Not found.")])
    graph = build_react_graph(model, tools, checkpointer=InMemorySaver())

    out = events(graph, customer_id="CUS-305")  # not their order

    start = next(e for e in out if e["type"] == "tool_start")
    end = next(e for e in out if e["type"] == "tool_end")
    assert start["name"] == "get_order" and start["args"] == {"order_id": "ORD-2001"}
    assert end["name"] == "get_order" and end["ok"] is False


def test_tools_report_progress_with_a_custom_stream(graph) -> None:  # type: ignore[no-untyped-def]
    progress = [e for e in events(graph) if e["type"] == "progress"]

    assert progress, "get_order should call runtime.stream_writer(...) and you should stream mode 'custom'"
    assert "ORD-2001" in progress[0]["message"]


def test_the_last_event_is_done(graph) -> None:  # type: ignore[no-untyped-def]
    assert events(graph)[-1] == {"type": "done"}


def test_an_interrupt_becomes_an_awaiting_confirmation_event(repo, service, tools) -> None:  # type: ignore[no-untyped-def]
    lamp = {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}
    model = ScriptedChatModel(script=[tool_call("propose_return", lamp), text("Please press Confirm.")])
    graph = build_confirm_graph(model, tools, service, checkpointer=InMemorySaver())

    out = events(graph, "Refund the lamp")

    waiting = [e for e in out if e["type"] == "awaiting_confirmation"]
    assert len(waiting) == 1
    assert waiting[0]["proposal"]["proposal_id"].startswith("PRP-")
    assert out[-1] == {"type": "done"}


def test_sse_format() -> None:
    assert sse_format({"type": "token", "text": "Hi"}) == 'event: token\ndata: {"type": "token", "text": "Hi"}\n\n'


def test_the_http_endpoint_streams_server_sent_events(graph) -> None:  # type: ignore[no-untyped-def]
    client = TestClient(create_stream_app(graph))

    response = client.post(
        "/chat/stream", json={"session_id": "S-1", "message": "Where is ORD-2001?"}, headers={"X-Customer-Id": "CUS-221"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    blocks = [b for b in response.text.split("\n\n") if b]
    parsed = [json.loads(b.split("data: ", 1)[1]) for b in blocks]
    assert "".join(e["text"] for e in parsed if e["type"] == "token") == ANSWER
    assert parsed[-1]["type"] == "done"


def test_the_http_endpoint_needs_a_customer(graph) -> None:  # type: ignore[no-untyped-def]
    client = TestClient(create_stream_app(graph))
    response = client.post("/chat/stream", json={"session_id": "S-1", "message": "hi"})
    assert response.status_code == 401
