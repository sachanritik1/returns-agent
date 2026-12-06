from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from returns_agent.conversation.models import Message, ToolCall


@dataclass(frozen=True)
class ToolRequest:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelReply:
    """Either text for the customer, or a request to run a tool. Not both."""
    text: str | None = None
    tool_request: ToolRequest | None = None


class LanguageModel(Protocol):
    def reply(
        self,
        transcript: Sequence[Message],
        tool_calls: Sequence[ToolCall],
        tool_names: Sequence[str],
    ) -> ModelReply: ...


class ScriptedModel:
    def __init__(self, replies: list[ModelReply]) -> None:
        self._replies = list(replies)
        self._next = 0

    def reply(
        self,
        transcript: Sequence[Message],
        tool_calls: Sequence[ToolCall],
        tool_names: Sequence[str],
    ) -> ModelReply:
        ...  # return the next scripted reply, or raise if there are none left