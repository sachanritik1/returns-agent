"""Challenge 11: multi-agent. A supervisor routes each message to a specialist.

Read challenges/11_multi_agent_supervisor/README.md first.
Tests: uv run pytest challenges/11_multi_agent_supervisor -v
"""

from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from returns_agent.handoff.repository import HandoffRepository
from returns_agent.lc.rag import PolicyAnswer

Destination = Literal["returns_agent", "policy_expert", "human"]


class Route(BaseModel):
    """Where the supervisor sends the customer's latest message. (Provided: this is the contract.)"""

    destination: Destination = Field(
        description="returns_agent: look up orders, start a return or exchange. "
        "policy_expert: general questions about the returns policy. "
        "human: the customer asks for a person, or is angry, or it is something else entirely."
    )
    reason: str = Field(description="One short sentence")


def build_supervisor_graph(
    router_model: BaseChatModel,
    returns_agent: CompiledStateGraph[Any, Any, Any, Any],
    policy_chain: Runnable[dict[str, Any], PolicyAnswer],
    handoffs: HandoffRepository,
    clock: Callable[[], datetime],
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """START -> router -> one of returns_agent | policy_expert | human -> END. Every turn is routed.

    - router: router_model.with_structured_output(Route) on the recent conversation; store the
      choice in state["route"]. If the router fails, fail safe: go to human (UNEXPECTED_FAILURE).
    - returns_agent: the compiled graph you are given, added directly as a node (a subgraph).
      Its state keys (messages, pending_proposal_id) must flow back to the parent.
    - policy_expert: policy_chain on the latest customer message; reply with the answer and
      its sources.
    - human: a handoff record (CUSTOMER_REQUESTED when the router chose it), like challenge 05.
    """
    raise NotImplementedError("Challenge 11")
