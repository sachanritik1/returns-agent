"""Challenge 01: chat models and messages. Run: uv run pytest challenges/01_chat_models -v"""

import json
from datetime import UTC, datetime

import pytest
from _support.fakes import ScriptedChatModel, text, tool_call, tool_calls
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from returns_agent.agent.llm import ToolRequest
from returns_agent.agent.loop import Agent, TurnKind
from returns_agent.agent.openrouter import SYSTEM_PROMPT
from returns_agent.agent.tools import build_registry
from returns_agent.config import Settings
from returns_agent.conversation.models import Message, Role, ToolCall
from returns_agent.conversation.session import Session
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.lc.messages import (
    EmptyReplyError,
    LangChainModel,
    make_chat_model,
    to_langchain_messages,
    to_model_reply,
)

AT = datetime(2026, 8, 6, tzinfo=UTC)


def msg(role: Role, content: str) -> Message:
    return Message(role=role, text=content, at=AT)


# --- to_langchain_messages ------------------------------------------------------


def test_messages_get_the_right_langchain_types_in_order() -> None:
    transcript = [msg(Role.CUSTOMER, "hi"), msg(Role.AGENT, "hello!"), msg(Role.CUSTOMER, "refund my lamp")]

    out = to_langchain_messages("be nice", transcript, [])

    assert [type(m) for m in out] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert [m.content for m in out] == ["be nice", "hi", "hello!", "refund my lamp"]


def test_each_tool_call_becomes_an_ai_tool_call_followed_by_its_tool_message() -> None:
    transcript = [msg(Role.CUSTOMER, "refund ORD-2001"), msg(Role.AGENT, "Press Confirm.")]
    calls = [
        ToolCall(name="get_order", arguments={"order_id": "ORD-2001"}, result={"orderId": "ORD-2001"}, ok=True, after_messages=1),
        ToolCall(name="propose_return", arguments={"order_id": "X"}, result={"error": "Order not found"}, ok=False, after_messages=1),
    ]

    out = to_langchain_messages("sys", transcript, calls)

    kinds = [type(m).__name__ for m in out]
    assert kinds == ["SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "AIMessage", "ToolMessage", "AIMessage"]

    ask, answer = out[2], out[3]
    assert isinstance(ask, AIMessage) and isinstance(answer, ToolMessage)
    assert ask.tool_calls[0]["name"] == "get_order"
    assert ask.tool_calls[0]["args"] == {"order_id": "ORD-2001"}
    assert answer.tool_call_id == ask.tool_calls[0]["id"], "a ToolMessage must point at the call it answers"
    assert json.loads(str(answer.content)) == {"orderId": "ORD-2001"}
    assert answer.status == "success"

    failed = out[5]
    assert isinstance(failed, ToolMessage)
    assert failed.status == "error", "failed tool calls should be marked status='error'"

    ids = [m.tool_calls[0]["id"] for m in out if isinstance(m, AIMessage) and m.tool_calls]
    assert len(set(ids)) == len(ids), "tool call ids must be unique within a conversation"


# --- to_model_reply -------------------------------------------------------------


def test_text_reply() -> None:
    reply = to_model_reply(AIMessage(content="Sure!"))
    assert reply.text == "Sure!" and reply.tool_request is None


def test_content_blocks_are_joined_into_text() -> None:
    # Anthropic-style and reasoning models return a list of content blocks, not a string.
    message = AIMessage(content=[{"type": "text", "text": "Hello "}, {"type": "text", "text": "there"}])
    assert to_model_reply(message).text == "Hello there"


def test_tool_call_reply_uses_the_first_tool_call() -> None:
    message = tool_calls(("get_order", {"order_id": "ORD-1"}), ("get_order", {"order_id": "ORD-2"}))
    assert to_model_reply(message).tool_request == ToolRequest("get_order", {"order_id": "ORD-1"})


def test_empty_reply_is_an_error() -> None:
    with pytest.raises(EmptyReplyError):
        to_model_reply(AIMessage(content=""))


# --- LangChainModel inside the existing loop -----------------------------------


def test_tools_are_bound_without_customer_id(repo, service) -> None:  # type: ignore[no-untyped-def]
    chat = ScriptedChatModel(script=[])
    LangChainModel(chat, build_registry(repo, service))

    assert sorted(chat.bound_tool_names) == ["get_order", "list_recent_orders", "propose_return"]
    assert "customer_id" not in json.dumps(chat.bound_tools)


def test_langchain_model_drives_the_existing_agent_loop(repo, service, clock) -> None:  # type: ignore[no-untyped-def]
    chat = ScriptedChatModel(
        script=[
            tool_call("get_order", {"order_id": "ORD-2001"}),
            tool_call("propose_return", {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}),
            text("I can refund the lamp. Please press Confirm."),
        ]
    )
    registry = build_registry(repo, service)
    agent = Agent(LangChainModel(chat, registry), registry, HandoffRepository(), clock)
    session = Session(session_id="S-1", customer_id="CUS-221")

    result = agent.handle_message(session, "Please refund the lamp from order ORD-2001.")

    assert result.kind == TurnKind.AWAITING_CONFIRMATION
    assert [c.name for c in session.tool_calls] == ["get_order", "propose_return"]
    first_call = chat.calls[0]
    assert isinstance(first_call[0], SystemMessage) and first_call[0].content == SYSTEM_PROMPT
    third_call = chat.calls[2]
    assert any(isinstance(m, ToolMessage) and "PRP-" in str(m.content) for m in third_call), (
        "on its third call the model must see the propose_return result"
    )


# --- a real model, configured for OpenRouter -----------------------------------


def test_make_chat_model_points_at_openrouter_and_hides_the_key() -> None:
    settings = Settings(api_key="sk-or-very-secret", model="some/model", base_url="https://openrouter.ai/api/v1", timeout_seconds=12)

    model = make_chat_model(settings)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "some/model"
    assert model.openai_api_base == "https://openrouter.ai/api/v1"
    assert model.temperature == 0
    assert model.request_timeout == 12
    assert model.max_retries is not None and model.max_retries >= 1
    assert "sk-or-very-secret" not in repr(model)
