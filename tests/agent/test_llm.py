from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from returns_agent.agent.llm import (
    LanguageModel,
    ModelReply,
    ScriptedModel,
    ScriptExhaustedError,
    ToolRequest,
)
from returns_agent.conversation.models import Message, Role

NOW = datetime(2026, 8, 6, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


def test_replies_come_back_in_order() -> None:
    model: LanguageModel = ScriptedModel(
        [
            ModelReply(text="Which order is it?"),
            ModelReply(tool_request=ToolRequest("get_order", {"order_id": "ORD-2001"})),
        ]
    )

    first = model.reply([], [], ["get_order"])
    second = model.reply([], [], ["get_order"])

    assert first.text == "Which order is it?"
    assert second.tool_request == ToolRequest("get_order", {"order_id": "ORD-2001"})


def test_exhausted_script_raises() -> None:
    model = ScriptedModel([ModelReply(text="only one")])
    model.reply([], [], [])

    with pytest.raises(ScriptExhaustedError):
        model.reply([], [], [])


def test_model_remembers_how_much_transcript_it_saw() -> None:
    model = ScriptedModel([ModelReply(text="a"), ModelReply(text="b")])
    message = Message(role=Role.CUSTOMER, text="hi", at=NOW)

    model.reply([], [], [])
    model.reply([message], [], [])

    assert model.transcript_lengths == [0, 1]


def test_reply_with_both_text_and_tool_is_rejected() -> None:
    with pytest.raises(ValueError):
        ModelReply(text="hi", tool_request=ToolRequest("get_order", {}))


def test_reply_with_neither_is_rejected() -> None:
    with pytest.raises(ValueError):
        ModelReply()
