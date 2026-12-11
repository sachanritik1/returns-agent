"""Challenge 06: checkpointers, threads, time travel, and short- vs long-term memory.

Read challenges/06_persistence_and_memory/README.md first.
Tests: uv run pytest challenges/06_persistence_and_memory -v
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from returns_agent.conversation.models import Role


def thread_config(session_id: str) -> RunnableConfig:
    """The config that selects a conversation thread: one session = one thread."""
    raise NotImplementedError("Challenge 06")


@contextmanager
def sqlite_checkpointer(path: str | Path) -> Iterator[SqliteSaver]:
    """A SqliteSaver on a file, closed when the `with` block ends.

    Graph nodes can run on worker threads: the sqlite3 connection must allow that.
    """
    raise NotImplementedError("Challenge 06")
    yield  # pragma: no cover  (keeps this a generator until you implement it)


def conversation_history(graph: CompiledStateGraph[Any, Any, Any, Any], session_id: str) -> list[tuple[Role, str]]:
    """What the customer and the agent said, in order: no tool calls, no tool results."""
    raise NotImplementedError("Challenge 06")


def rewind(graph: CompiledStateGraph[Any, Any, Any, Any], session_id: str, turn: int) -> RunnableConfig:
    """The config of the checkpoint just before customer turn `turn` (1-based) started.

    Invoking the graph with a new message and this config forks the thread: the conversation
    continues from there, and the old branch stays in the checkpoint history.
    Raise ValueError for turn < 2 or a turn that does not exist.
    Hint: graph.get_state_history(...) yields snapshots, newest first.
    """
    raise NotImplementedError("Challenge 06")


def trim_for_model(messages: Sequence[BaseMessage], max_tokens: int) -> list[BaseMessage]:
    """Keep the conversation under `max_tokens` before it goes to the model.

    Keep the system message, keep the most recent messages, and start on a human message
    (a leading ToolMessage without its tool call is rejected by providers).
    Look at langchain_core.messages.trim_messages.
    """
    raise NotImplementedError("Challenge 06")


def remember(store: BaseStore, customer_id: str, key: str, value: dict[str, Any]) -> None:
    """Long-term memory: save a fact about a customer, shared by all their threads."""
    raise NotImplementedError("Challenge 06")


def recall(store: BaseStore, customer_id: str) -> dict[str, dict[str, Any]]:
    """Everything remembered about this customer (and only this customer), as {key: value}."""
    raise NotImplementedError("Challenge 06")
