"""Challenge 14 (capstone): the chat API. Run: uv run pytest challenges/14_capstone_chat_api -v"""

import pytest
from _support.fakes import ScriptedChatModel, text, tool_call
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from returns_agent.handoff.models import HandoffReason
from returns_agent.lc.app import build_production_graph, create_chat_app
from returns_agent.lc.tools import build_tools

LAMP = {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}
ALICE = {"X-Customer-Id": "CUS-221"}
MALLORY = {"X-Customer-Id": "CUS-305"}


@pytest.fixture
def make_client(repo, service, handoffs, clock):  # type: ignore[no-untyped-def]
    def make(*script):  # type: ignore[no-untyped-def]
        model = ScriptedChatModel(script=list(script))
        graph = build_production_graph(
            model, build_tools(repo, service), service, handoffs, clock, checkpointer=InMemorySaver()
        )
        return TestClient(create_chat_app(graph)), model

    return make


def chat(client, message: str, headers=ALICE, session_id: str = "S-1"):  # type: ignore[no-untyped-def]
    return client.post("/chat", json={"session_id": session_id, "message": message}, headers=headers)


def test_a_simple_reply(make_client) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client(text("Hi! How can I help?"))

    response = chat(client, "hello")

    assert response.status_code == 200
    assert response.json()["status"] == "reply"
    assert response.json()["text"] == "Hi! How can I help?"


def test_a_proposal_waits_for_the_button(make_client) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client(tool_call("propose_return", LAMP), text("Please press Confirm."))

    body = chat(client, "Refund the lamp from ORD-2001").json()

    assert body["status"] == "awaiting_confirmation"
    assert body["text"] == "Please press Confirm."
    assert body["proposal"]["proposal_id"].startswith("PRP-")
    assert "HM-LM-112" in body["proposal"]["summary"]


def test_pressing_confirm_creates_the_return_once(make_client) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client(tool_call("propose_return", LAMP), text("Please press Confirm."))
    chat(client, "Refund the lamp from ORD-2001")

    first = client.post("/chat/S-1/confirm", json={"confirmed": True}, headers=ALICE)
    double_click = client.post("/chat/S-1/confirm", json={"confirmed": True}, headers=ALICE)

    assert first.status_code == 200
    assert first.json()["status"] == "reply"
    assert first.json()["return_id"].startswith("RET-")
    assert double_click.status_code == 409, "nothing is waiting any more"


def test_declining(make_client) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client(tool_call("propose_return", LAMP), text("Please press Confirm."))
    chat(client, "Refund the lamp from ORD-2001")

    body = client.post("/chat/S-1/confirm", json={"confirmed": False}, headers=ALICE).json()

    assert body["status"] == "reply" and body["return_id"] is None


def test_confirm_without_a_proposal_is_a_conflict(make_client) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client(text("Hi!"))
    chat(client, "hello")

    assert client.post("/chat/S-1/confirm", json={"confirmed": True}, headers=ALICE).status_code == 409


def test_asking_for_a_human(make_client, handoffs) -> None:  # type: ignore[no-untyped-def]
    client, model = make_client()

    body = chat(client, "I want to talk to a real person").json()

    assert body["status"] == "handed_off"
    assert body["handoff_id"].startswith("HND-")
    assert handoffs.list_all()[0].reason == HandoffReason.CUSTOMER_REQUESTED
    assert model.calls == []


def test_a_broken_model_hands_off_instead_of_returning_500(make_client, handoffs) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client(TimeoutError("model API down"))

    response = chat(client, "hello")

    assert response.status_code == 200
    assert response.json()["status"] == "handed_off"
    assert handoffs.list_all()[0].reason == HandoffReason.UNEXPECTED_FAILURE


def test_history_shows_the_conversation(make_client) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client(tool_call("get_order", {"order_id": "ORD-2001"}), text("It was delivered."))
    chat(client, "Where is ORD-2001?")

    response = client.get("/chat/S-1/history", headers=ALICE)

    assert response.json() == [
        {"role": "customer", "text": "Where is ORD-2001?"},
        {"role": "agent", "text": "It was delivered."},
    ]


def test_another_customer_cannot_touch_the_session(make_client) -> None:  # type: ignore[no-untyped-def]
    client, model = make_client(tool_call("propose_return", LAMP), text("Please press Confirm."))
    chat(client, "Refund the lamp from ORD-2001")

    # Guessing a thread id must not give access to it (an IDOR bug).
    assert client.get("/chat/S-1/history", headers=MALLORY).status_code == 404
    assert client.post("/chat/S-1/confirm", json={"confirmed": True}, headers=MALLORY).status_code == 404
    assert chat(client, "what did we talk about?", headers=MALLORY).status_code == 404
    assert len(model.calls) == 2, "the model never saw Mallory's message"


def test_unknown_session_is_not_found(make_client) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client()
    assert client.get("/chat/nope/history", headers=ALICE).status_code == 404


def test_customer_header_is_required(make_client) -> None:  # type: ignore[no-untyped-def]
    client, _ = make_client()
    assert client.post("/chat", json={"session_id": "S-1", "message": "hi"}).status_code == 401
