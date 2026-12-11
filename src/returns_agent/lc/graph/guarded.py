"""Challenge 05: custom state, reducers, Command routing, and handoff as graph nodes.

Move the rules of agent/loop.py and handoff/triggers.py into the graph.
Read challenges/05_guardrails_as_graph/README.md first.
Tests: uv run pytest challenges/05_guardrails_as_graph -v
"""

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from returns_agent.agent.loop import MAX_MODEL_CALLS
from returns_agent.agent.openrouter import SYSTEM_PROMPT
from returns_agent.handoff.models import HandoffReason, HandoffRecord
from returns_agent.handoff.repository import HandoffRepository


def merge_counts(left: dict[str, int] | None, right: dict[str, int] | None) -> dict[str, int]:
    """A reducer: how LangGraph combines the old value of a state key with a node's update.

    Add the counts per key. Either side may be None. Do not mutate the inputs.
    """
    raise NotImplementedError("Challenge 05")


# TODO: define the state. A sketch:
#
#   class GuardedState(MessagesState):
#       pending_proposal_id: str | None
#       rejections: Annotated[dict[str, int], merge_counts]   # a key with a custom reducer
#       model_calls: int                                      # model calls in this turn
#       handoff_reason: HandoffReason | None
#       handoff_id: str | None


def to_handoff_record(
    messages: Sequence[AnyMessage], customer_id: str, reason: HandoffReason, created_at: datetime
) -> HandoffRecord:
    """Turn LangChain messages back into the domain's HandoffRecord (challenge 01, backwards).

    - transcript: HumanMessage -> customer, AIMessage with text -> agent (skip empty tool-call messages).
      LangChain messages have no timestamp: use created_at.
    - tool_calls: one ToolCall per ToolMessage, with the name and args of the AIMessage tool call
      it answers, ok = status == "success", the result parsed from JSON when possible, and
      after_messages = how many transcript messages came before it.
    - order_id: the order_id of the last tool call that had one (handy for the human agent).
    """
    raise NotImplementedError("Challenge 05")


def build_guarded_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    handoffs: HandoffRepository,
    clock: Callable[[], datetime],
    system_prompt: str = SYSTEM_PROMPT,
    *,
    max_model_calls: int = MAX_MODEL_CALLS,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The ReAct loop of challenge 04, with the old loop's guardrails as nodes.

    Nodes (these names are checked): guard_input, agent, tools, check_rejections, handoff.

    - guard_input: already handed off -> END (the conversation stays with the human).
      The customer asks for a person (handoff.detection.wants_human) -> handoff, without calling the model.
      Otherwise reset the per-turn model call count and go to agent.
    - agent: more than max_model_calls this turn -> handoff (TOO_MANY_STEPS).
      The model raises -> handoff (UNEXPECTED_FAILURE). Else tools or END.
    - tools: your ToolNode. An unexpected exception -> handoff (UNEXPECTED_FAILURE), exactly once.
    - check_rejections: count failed propose_return calls per (order, skus, action)
      (conversation.session.rejection_key) in a reducer-backed state key; MAX_REJECTIONS of
      the same request -> handoff (REJECTED_N_TIMES), else back to agent.
    - handoff: build the record with to_handoff_record (customer from the run context),
      store it in `handoffs`, put the id in state, tell the customer, END.

    Route with `Command(goto=..., update=...)` from nodes (declare `destinations=` in add_node
    so the graph can still be drawn), or with conditional edges. Your choice; know both.
    """
    raise NotImplementedError("Challenge 05")
