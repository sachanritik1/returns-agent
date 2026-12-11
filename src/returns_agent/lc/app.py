"""Challenge 14 (capstone): the production chat API on top of your graph.

Read challenges/14_capstone_chat_api/README.md first.
Tests: uv run pytest challenges/14_capstone_chat_api -v
Run it with a real model: uv run --env-file .env python -m returns_agent.lc.app
"""

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from returns_agent.conversation.models import Role
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.returns.service import ReturnsService

Graph = CompiledStateGraph[Any, Any, Any, Any]


def build_production_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    service: ReturnsService,
    handoffs: HandoffRepository,
    clock: Callable[[], datetime],
    *,
    checkpointer: BaseCheckpointSaver[Any],
) -> Graph:
    """Your guarded graph (05) with the Confirm interrupt (07), in one graph.

    The API also stores the session owner in state: accept an "owner_id" key in the input.
    Refactor 05 and 07 to share nodes rather than copying them.
    """
    raise NotImplementedError("Challenge 14")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ConfirmRequest(BaseModel):
    confirmed: bool


class ChatResponse(BaseModel):
    status: Literal["reply", "awaiting_confirmation", "handed_off"]
    text: str | None = None  # the agent's last message
    proposal: dict[str, Any] | None = None  # the interrupt payload, when awaiting confirmation
    handoff_id: str | None = None
    return_id: str | None = None


class HistoryItem(BaseModel):
    role: Role
    text: str


def create_chat_app(graph: Graph) -> FastAPI:
    """The HTTP API. The customer always comes from the X-Customer-Id header.

    POST /chat                      ChatRequest -> ChatResponse
    POST /chat/{session_id}/confirm ConfirmRequest -> ChatResponse; 409 if nothing is waiting
    GET  /chat/{session_id}/history -> list[HistoryItem]; 404 for an unknown session

    A session belongs to the customer who started it. Anyone else gets 404 on every endpoint,
    the same answer as for a session that does not exist, and the graph never runs for them.
    Two requests for the same session must not run the graph at the same time.
    """
    raise NotImplementedError("Challenge 14")


def main() -> None:  # pragma: no cover - needs a real API key
    """Serve the API with a real model and SQLite checkpoints, then open http://127.0.0.1:8000/docs."""
    import uvicorn

    from returns_agent.config import load_settings
    from returns_agent.lc.graph.memory import sqlite_checkpointer
    from returns_agent.lc.messages import make_chat_model
    from returns_agent.lc.tools import build_tools
    from returns_agent.orders.models import Order
    from returns_agent.orders.repository import OrderRepository
    from returns_agent.policy.models import load_policy

    fixtures = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
    repo = OrderRepository(Order.model_validate(o) for o in json.loads((fixtures / "orders.json").read_text()))

    def clock() -> datetime:
        return datetime.now(UTC)

    service = ReturnsService(repo, load_policy(fixtures / "policy.json"), clock)
    with sqlite_checkpointer("checkpoints.sqlite") as saver:
        graph = build_production_graph(
            make_chat_model(load_settings()),
            build_tools(repo, service),
            service,
            HandoffRepository(),
            clock,
            checkpointer=saver,
        )
        uvicorn.run(create_chat_app(graph), port=8000)


if __name__ == "__main__":  # pragma: no cover
    main()
