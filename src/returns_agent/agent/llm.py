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

    def __post_init__(self) -> None:
        if (self.text is None) == (self.tool_request is None):
            raise ValueError("a reply needs exactly one of text or tool_request")


class LanguageModel(Protocol):
    def reply(
        self,
        transcript: Sequence[Message],
        tool_calls: Sequence[ToolCall],
        tool_names: Sequence[str],
    ) -> ModelReply: ...


class ScriptExhaustedError(Exception):
    """The loop asked the model for more turns than the test scripted."""


class ScriptedModel(LanguageModel):
    """A fake model for tests: hands out pre-written replies, one per call.

    It ignores what it is shown, but remembers how much transcript it saw on
    each call, so a test can check the loop passes the right context.
    """

    def __init__(self, replies: list[ModelReply]) -> None:
        self._replies = list(replies)
        self._next = 0
        self.transcript_lengths: list[int] = []

    def reply(
        self,
        transcript: Sequence[Message],
        tool_calls: Sequence[ToolCall],
        tool_names: Sequence[str],
    ) -> ModelReply:
        self.transcript_lengths.append(len(transcript))
        if self._next >= len(self._replies):
            raise ScriptExhaustedError(
                f"script has {len(self._replies)} replies, call number {self._next + 1} has none"
            )
        reply = self._replies[self._next]
        self._next += 1
        return reply
