"""Challenge 07: human-in-the-loop. The Confirm button becomes an interrupt().

Read challenges/07_human_in_the_loop/README.md first.
Tests: uv run pytest challenges/07_human_in_the_loop -v
"""

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from returns_agent.agent.openrouter import SYSTEM_PROMPT
from returns_agent.returns.service import ReturnsService

# TODO: the state needs messages, pending_proposal_id and return_id.


def build_confirm_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    service: ReturnsService,
    system_prompt: str = SYSTEM_PROMPT,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The ReAct loop, plus a node that waits for the Confirm button.

    - When the model has finished its turn (no tool calls) and a proposal is pending, go to an
      "await_confirmation" node instead of END.
    - That node calls interrupt() with a JSON-serialisable payload:
      {"type": "confirm_return", "proposal_id": ..., "summary": ..., "expires_at": ...}
      (the proposal details are in propose_return's ToolMessage).
    - It is resumed with Command(resume={"confirmed": bool}).
      confirmed -> service.confirm(customer from the run context, proposal id); set "return_id";
      tell the customer the return id. Expired proposal -> say it expired. Declined -> say nothing
      was returned. Always clear pending_proposal_id.
    - Only a resume may confirm. A chat message like "yes, confirm" must not.
    - On resume the interrupted node runs AGAIN from its first line. Nothing with a side effect
      may run before interrupt() in that node.
    """
    raise NotImplementedError("Challenge 07")


def pending_confirmation(graph: CompiledStateGraph[Any, Any, Any, Any], session_id: str) -> dict[str, Any] | None:
    """The payload of the confirm_return interrupt the thread is waiting on, or None."""
    raise NotImplementedError("Challenge 07")


def resume(
    graph: CompiledStateGraph[Any, Any, Any, Any], session_id: str, customer_id: str, confirmed: bool
) -> dict[str, Any]:
    """The customer clicked Confirm (or Cancel): resume the thread and return the final state."""
    raise NotImplementedError("Challenge 07")
