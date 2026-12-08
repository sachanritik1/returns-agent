import json
import threading
from collections.abc import Iterator, Sequence
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from returns_agent.agent.llm import ModelReply, ToolRequest
from returns_agent.agent.openrouter import (
    ModelError,
    OpenRouterModel,
    build_messages,
    tool_definition,
)
from returns_agent.agent.tools import ToolSpec, build_registry
from returns_agent.config import Settings
from returns_agent.conversation.models import Role
from returns_agent.conversation.session import Session
from returns_agent.orders.repository import OrderRepository
from returns_agent.policy.models import Policy
from returns_agent.returns.service import ReturnsService

NOW = datetime(2026, 8, 6, tzinfo=ZoneInfo("Asia/Kolkata"))
SETTINGS = Settings(api_key="sk-or-test-123", model="some/model")


@pytest.fixture
def registry(repo: OrderRepository, policy: Policy) -> dict[str, ToolSpec]:
    return build_registry(repo, ReturnsService(repo, policy, lambda: NOW))


def completion(message: dict[str, Any]) -> dict[str, Any]:
    return {"choices": [{"message": message}]}


class FakeSend:
    """Stands in for the network: remembers what was sent, returns a canned response."""

    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.payloads: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        return self.response


def make_model(registry: dict[str, ToolSpec], send: FakeSend) -> OpenRouterModel:
    return OpenRouterModel(SETTINGS, registry, send=send)


def ask(model: OpenRouterModel, registry: dict[str, ToolSpec], session: Session) -> ModelReply:
    return model.reply(session.transcript, session.tool_calls, list(registry))


# --- tool definitions -------------------------------------------------------


def test_every_tool_is_described_to_the_model(registry: dict[str, ToolSpec]) -> None:
    definitions = [tool_definition(spec) for spec in registry.values()]

    assert [d["function"]["name"] for d in definitions] == list(registry)
    assert all(d["type"] == "function" and d["function"]["description"] for d in definitions)


def test_customer_id_is_not_in_any_tool_schema(registry: dict[str, ToolSpec]) -> None:
    for spec in registry.values():
        assert "customer" not in json.dumps(tool_definition(spec)["function"]["parameters"]).lower()


# --- rebuilding the conversation -------------------------------------------


def test_messages_keep_tool_calls_where_they_happened() -> None:
    session = Session(session_id="S-1", customer_id="CUS-221")
    session.add_message(Role.CUSTOMER, "refund my lamp", NOW)
    session.add_tool_call("get_order", {"order_id": "ORD-2001"}, ok=True, result={"order_id": "ORD-2001"})
    session.add_message(Role.AGENT, "Found it. Which item?", NOW)
    session.add_message(Role.CUSTOMER, "the lamp", NOW)
    session.add_tool_call("propose_return", {"order_id": "ORD-2001"}, ok=False, result={"error": "nope"})

    messages = build_messages("SYSTEM", session.transcript, session.tool_calls)

    assert [m["role"] for m in messages] == [
        "system", "user", "assistant", "tool", "assistant", "user", "assistant", "tool",
    ]
    assert messages[0]["content"] == "SYSTEM"
    assert messages[2]["tool_calls"][0]["function"]["name"] == "get_order"
    assert messages[4]["content"] == "Found it. Which item?"
    assert messages[7]["content"] == json.dumps({"error": "nope"})


def test_tool_result_points_back_to_its_call() -> None:
    session = Session(session_id="S-1", customer_id="CUS-221")
    session.add_message(Role.CUSTOMER, "hi", NOW)
    session.add_tool_call("list_recent_orders", {}, ok=True, result=[])

    messages = build_messages("S", session.transcript, session.tool_calls)

    assert messages[2]["tool_calls"][0]["id"] == messages[3]["tool_call_id"]


# --- the request we send ----------------------------------------------------


def test_request_carries_model_tools_and_messages(registry: dict[str, ToolSpec]) -> None:
    send = FakeSend(completion({"content": "Hello!"}))
    session = Session(session_id="S-1", customer_id="CUS-221")
    session.add_message(Role.CUSTOMER, "hi", NOW)

    ask(make_model(registry, send), registry, session)

    payload = send.payloads[0]
    assert payload["model"] == "some/model"
    assert payload["temperature"] == 0
    assert [t["function"]["name"] for t in payload["tools"]] == list(registry)
    assert payload["messages"][-1] == {"role": "user", "content": "hi"}
    assert "sk-or-test-123" not in json.dumps(payload)


# --- the reply we read ------------------------------------------------------


def test_text_reply(registry: dict[str, ToolSpec]) -> None:
    send = FakeSend(completion({"content": "Which order?"}))

    reply = ask(make_model(registry, send), registry, Session("S", "CUS-221"))

    assert reply == ModelReply(text="Which order?")


def test_tool_reply_parses_the_arguments(registry: dict[str, ToolSpec]) -> None:
    call = {"function": {"name": "get_order", "arguments": '{"order_id": "ORD-2001"}'}}
    send = FakeSend(completion({"content": None, "tool_calls": [call]}))

    reply = ask(make_model(registry, send), registry, Session("S", "CUS-221"))

    assert reply == ModelReply(tool_request=ToolRequest("get_order", {"order_id": "ORD-2001"}))


def test_only_the_first_of_several_tool_calls_is_used(registry: dict[str, ToolSpec]) -> None:
    calls = [
        {"function": {"name": "get_order", "arguments": '{"order_id": "ORD-2001"}'}},
        {"function": {"name": "get_order", "arguments": '{"order_id": "ORD-2002"}'}},
    ]
    send = FakeSend(completion({"tool_calls": calls}))

    reply = ask(make_model(registry, send), registry, Session("S", "CUS-221"))

    assert reply.tool_request == ToolRequest("get_order", {"order_id": "ORD-2001"})


@pytest.mark.parametrize(
    "response",
    [
        completion({"content": None}),  # neither text nor a tool call
        completion({"content": ""}),
        {"choices": []},
        {"error": {"message": "rate limited"}},  # OpenRouter can send errors with a 200
        completion({"tool_calls": [{"function": {"name": "get_order", "arguments": "{not json"}}]}),
        completion({"tool_calls": [{"function": {"name": "get_order", "arguments": "[1, 2]"}}]}),
    ],
)
def test_unusable_responses_raise_model_error(registry: dict[str, ToolSpec], response: dict[str, Any]) -> None:
    with pytest.raises(ModelError):
        ask(make_model(registry, FakeSend(response)), registry, Session("S", "CUS-221"))


# --- the real HTTP call, against a local fake server ---------------------------


class _Handler(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]] = []
    status = 200

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Handler.seen.append(
            {"path": self.path, "auth": self.headers["Authorization"], "body": json.loads(body)}
        )
        self.send_response(_Handler.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(completion({"content": "from server"})).encode())

    def log_message(self, format: str, *args: Any) -> None:  # keep test output quiet
        pass


@pytest.fixture
def server_url() -> Iterator[str]:
    _Handler.seen = []
    _Handler.status = 200
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/api/v1"
    server.shutdown()


def test_default_sender_posts_with_bearer_key(registry: dict[str, ToolSpec], server_url: str) -> None:
    settings = Settings(api_key="sk-or-test-123", model="some/model", base_url=server_url, timeout_seconds=5)
    session = Session("S", "CUS-221")
    session.add_message(Role.CUSTOMER, "hi", NOW)

    reply = ask(OpenRouterModel(settings, registry), registry, session)

    assert reply == ModelReply(text="from server")
    assert _Handler.seen[0]["path"] == "/api/v1/chat/completions"
    assert _Handler.seen[0]["auth"] == "Bearer sk-or-test-123"
    assert _Handler.seen[0]["body"]["model"] == "some/model"


def test_http_error_becomes_model_error(registry: dict[str, ToolSpec], server_url: str) -> None:
    _Handler.status = 500
    settings = Settings(api_key="sk-or-test-123", model="some/model", base_url=server_url, timeout_seconds=5)

    with pytest.raises(ModelError, match="HTTP 500"):
        ask(OpenRouterModel(settings, registry), registry, Session("S", "CUS-221"))


def test_unreachable_server_becomes_model_error(registry: dict[str, ToolSpec]) -> None:
    settings = Settings(api_key="k", model="m", base_url="http://127.0.0.1:1/v1", timeout_seconds=2)

    with pytest.raises(ModelError):
        ask(OpenRouterModel(settings, registry), registry, Session("S", "CUS-221"))


# --- logging ----------------------------------------------------------------


def test_errors_keep_the_raw_response_and_never_the_key(
    registry: dict[str, ToolSpec], caplog: pytest.LogCaptureFixture
) -> None:
    bad = FakeSend({"error": {"message": "rate limited"}})
    with pytest.raises(ModelError):
        ask(make_model(registry, bad), registry, Session("S", "CUS-221"))

    assert "rate limited" in caplog.text  # the raw error body shows why it failed
    assert "sk-or-test-123" not in caplog.text


def test_successful_calls_do_not_dump_the_full_response(
    registry: dict[str, ToolSpec], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    ask(make_model(registry, FakeSend(completion({"content": "Which order?"}))), registry, Session("S", "CUS-221"))

    assert "choices" not in caplog.text


def test_tls_context_verifies_certificates() -> None:
    import ssl

    from returns_agent.agent.openrouter import _ssl_context

    context = _ssl_context()

    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True
