"""Challenge 01: chat models and messages.

Goal: plug a LangChain chat model into the agent loop you already have, without changing
the loop. Read challenges/01_chat_models/README.md first.
Tests: uv run pytest challenges/01_chat_models -v
"""

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI

from returns_agent.agent.llm import LanguageModel, ModelReply
from returns_agent.agent.openrouter import SYSTEM_PROMPT
from returns_agent.agent.tools import ToolSpec
from returns_agent.config import Settings
from returns_agent.conversation.models import Message, ToolCall


class EmptyReplyError(ValueError):
    """The model answered with neither text nor a tool call."""


def to_langchain_messages(
    system_prompt: str, transcript: Sequence[Message], tool_calls: Sequence[ToolCall]
) -> list[BaseMessage]:
    """Rebuild the conversation as LangChain messages, in the order it happened.

    - First a SystemMessage with `system_prompt`.
    - Customer messages become HumanMessage, agent messages become AIMessage.
    - Each ToolCall becomes TWO messages, placed after `call.after_messages` transcript
      messages: an AIMessage with `tool_calls=[{"name", "args", "id"}]`, then a ToolMessage
      whose `tool_call_id` is that same id, with the JSON result as content and
      status "success" or "error" from `call.ok`.
    - Tool call ids must be unique within the conversation.

    Compare with `build_messages` in agent/openrouter.py: same job, raw dicts instead of classes.
    """
    raise NotImplementedError("Challenge 01")


def to_model_reply(message: AIMessage) -> ModelReply:
    """Turn the model's AIMessage into the loop's ModelReply.

    - If it has tool calls, use the FIRST one (the old loop runs one tool at a time).
    - Otherwise use its text. Content may be a string OR a list of content blocks:
      look at `AIMessage.text`.
    - Neither text nor tool calls: raise EmptyReplyError.
    """
    raise NotImplementedError("Challenge 01")


class LangChainModel(LanguageModel):
    """Any LangChain chat model, behind the agent's existing LanguageModel protocol (an adapter)."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        registry: dict[str, ToolSpec],
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        # TODO: bind the registry's tools to the model ONCE, here.
        # Hint: agent/openrouter.py already has `tool_definition(spec)`.
        raise NotImplementedError("Challenge 01")

    def reply(
        self,
        transcript: Sequence[Message],
        tool_calls: Sequence[ToolCall],
        tool_names: Sequence[str],
    ) -> ModelReply:
        raise NotImplementedError("Challenge 01")


def make_chat_model(settings: Settings) -> ChatOpenAI:
    """A real chat model for OpenRouter, which speaks the OpenAI API.

    Use the settings' model, key, base URL and timeout, temperature 0 and a couple of retries.
    The key must not show up in repr(model): pass it as a pydantic SecretStr.
    """
    raise NotImplementedError("Challenge 01")
