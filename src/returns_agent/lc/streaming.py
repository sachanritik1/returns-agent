"""Challenge 08: streaming tokens, tool progress and interrupts to a browser over SSE.

Read challenges/08_streaming/README.md first.
Tests: uv run pytest challenges/08_streaming -v
"""

from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

StreamEvent = dict[str, Any]


def stream_turn(
    graph: CompiledStateGraph[Any, Any, Any, Any], session_id: str, customer_id: str, message: str
) -> Iterator[StreamEvent]:
    """Run one customer turn and yield UI events as they happen:

      {"type": "token", "text": ...}                   the model's text, piece by piece (node "agent" only)
      {"type": "tool_start", "name": ..., "args": ...}  the model asked for a tool
      {"type": "tool_end", "name": ..., "ok": bool}     the tool finished
      {"type": "progress", "message": ...}              written by a tool with runtime.stream_writer
      {"type": "awaiting_confirmation", "proposal": ...} the graph paused on an interrupt (challenge 07)
      {"type": "done"}                                  always last

    One graph.stream(...) call with several stream modes: "messages", "updates" and "custom".
    Also go back to challenge 02's get_order and make it report progress.
    """
    raise NotImplementedError("Challenge 08")


def sse_format(event: StreamEvent) -> str:
    """One Server-Sent Event: 'event: <type>\\ndata: <json>\\n\\n'."""
    raise NotImplementedError("Challenge 08")


class ChatRequest(BaseModel):
    session_id: str
    message: str


def create_stream_app(graph: CompiledStateGraph[Any, Any, Any, Any]) -> FastAPI:
    """A FastAPI app with POST /chat/stream (body: ChatRequest) returning text/event-stream.

    The customer comes from the X-Customer-Id header, like the existing API
    (api.dependencies.get_customer_id, api.errors.register_error_handlers).
    """
    raise NotImplementedError("Challenge 08")
