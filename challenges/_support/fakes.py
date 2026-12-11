"""Offline stand-ins for a chat model and an embedding model.

Every challenge test runs without an API key and without the network. Instead of a real
LLM the tests hand your code a `ScriptedChatModel`: it plays back AIMessages written in
the test, one per call, and remembers what it was sent so the test can check your prompts.

Read this file: knowing how a fake chat model is built is a common interview question
("how do you unit-test code that calls an LLM?").
"""

import hashlib
import json
import math
import re
from collections.abc import Iterator, Sequence
from typing import Any
from uuid import uuid4

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field


class ScriptExhaustedError(RuntimeError):
    """The code under test called the model more often than the test scripted."""


class ScriptedChatModel(BaseChatModel):
    """A chat model that replies from a script.

    script: AIMessages to return in order. An Exception in the list is raised instead,
            which is how tests simulate a model API that times out or errors.
    calls:  the messages the model received on every call, in order.
    bound_tools: the tools from the last bind_tools(...), in OpenAI format.

    Supports invoke, stream (text is streamed word by word), batch, bind_tools and
    with_structured_output (which uses bind_tools + a tool call named after the schema).
    """

    script: list[Any]  # AIMessage | Exception (typed loosely so pydantic keeps exceptions as they are)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[dict[str, Any]] = Field(default_factory=list)
    position: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _next(self, messages: Sequence[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        if self.position >= len(self.script):
            raise ScriptExhaustedError(
                f"the script has {len(self.script)} replies but the model was called {self.position + 1} times"
            )
        item = self.script[self.position]
        self.position += 1
        if isinstance(item, Exception):
            raise item
        return item

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message = self._next(messages)
        if message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=message.content,
                    id=message.id,
                    usage_metadata=message.usage_metadata,
                    tool_call_chunks=[
                        {"name": call["name"], "args": json.dumps(call["args"]), "id": call["id"], "index": i}
                        for i, call in enumerate(message.tool_calls)
                    ],
                )
            )
            return
        words = message.text.split(" ")
        for i, word in enumerate(words):
            piece = word if i == 0 else " " + word
            last = i == len(words) - 1
            chunk = ChatGenerationChunk(
                message=AIMessageChunk(
                    content=piece, id=message.id, usage_metadata=message.usage_metadata if last else None
                )
            )
            if run_manager is not None:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":  # type: ignore[override]
        self.bound_tools = [convert_to_openai_tool(tool) for tool in tools]
        return self

    # -- helpers for assertions --------------------------------------------------
    @property
    def bound_tool_names(self) -> list[str]:
        return [tool["function"]["name"] for tool in self.bound_tools]


def tool_call(name: str, args: dict[str, Any] | None = None, *, call_id: str | None = None) -> AIMessage:
    """An AIMessage asking for exactly one tool call."""
    return tool_calls((name, args or {}), call_ids=[call_id] if call_id else None)


def tool_calls(*calls: tuple[str, dict[str, Any]], call_ids: list[str] | None = None) -> AIMessage:
    """An AIMessage asking for several tool calls at once (parallel tool calling)."""
    ids = call_ids or [f"call_{uuid4().hex[:8]}" for _ in calls]
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id} for (name, args), call_id in zip(calls, ids)],
    )


def text(content: str, *, input_tokens: int = 0, output_tokens: int = 0) -> AIMessage:
    """An AIMessage with text for the customer. Token counts are optional usage metadata."""
    message = AIMessage(content=content)
    if input_tokens or output_tokens:
        message.usage_metadata = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
    return message


def structured(schema_name: str, **fields: Any) -> AIMessage:
    """What a model answers when `with_structured_output(Schema)` asks it for `Schema`."""
    return tool_call(schema_name, fields)


class KeywordEmbeddings(Embeddings):
    """A tiny, deterministic "embedding model": a hashed bag of words.

    Texts that share words get similar vectors, so retrieval behaves sensibly in tests
    without downloading a model or calling an API. Real embeddings also match synonyms
    ("money back" ~ "refund"); this one only matches words, after a crude plural strip.
    """

    def __init__(self, size: int = 512) -> None:
        self.size = size
        self.calls = 0

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) <= 2 or word in _STOPWORDS:
                continue
            word = word[:-1] if word.endswith("s") and len(word) > 4 else word
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._embed(text)


_STOPWORDS = {
    "the", "and", "for", "you", "your", "are", "can", "with", "that", "this", "from", "have", "how",
    "what", "when", "does", "will", "not", "but", "all", "any", "our", "who", "was", "has", "its",
    "into", "they", "them", "their", "than", "then", "also", "may", "must", "out", "get", "a", "an",
}
