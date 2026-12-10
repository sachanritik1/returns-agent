"""Challenge 04: your first StateGraph, a hand-built ReAct loop.

Read challenges/04_first_graph/README.md first.
Tests: uv run pytest challenges/04_first_graph -v
"""

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from returns_agent.agent.openrouter import SYSTEM_PROMPT

# TODO: define the graph's state. Start from MessagesState and add what propose_return writes:
#
#   class ReactState(MessagesState):
#       pending_proposal_id: str | None


def build_react_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    system_prompt: str = SYSTEM_PROMPT,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The agent loop as a graph: START -> agent -> (tools -> agent)* -> END.

    - Node "agent": calls the model (tools bound) with the system prompt + state["messages"].
      The system prompt is sent to the model but NOT stored in state.
    - Node "tools": your ToolNode from challenge 02 (build_tool_node).
    - A conditional edge after "agent": to "tools" if the last AIMessage has tool calls, else END.
    - The graph's context_schema is AgentContext, so tools can read the customer id.
    - Compile with `checkpointer` (you will need it in challenge 06; None is fine until then).
    """
    raise NotImplementedError("Challenge 04")
