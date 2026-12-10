"""Challenge 09: the same agent with LangChain v1's create_agent and middleware.

Read challenges/09_create_agent_middleware/README.md first.
Tests: uv run pytest challenges/09_create_agent_middleware -v
"""

from collections.abc import Sequence
from typing import Any

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from returns_agent.agent.loop import MAX_MODEL_CALLS
from returns_agent.lc.context import AgentContext

# TODO: extend AgentState with pending_proposal_id and handoff_reason (NotRequired keys),
# and attach it to your middleware with `state_schema = ...`.


class HandoffGuard(AgentMiddleware[AgentState[Any], AgentContext]):
    """Your guardrails as a reusable middleware.

    - before_model: if the conversation is already handed off, or the last customer message
      asks for a person, set handoff_reason and jump to the end without calling the model
      (`@hook_config(can_jump_to=["end"])` and return {"jump_to": "end", ...}).
    - wrap_tool_call: expected errors (EXPECTED_ERRORS, ToolException) -> a ToolMessage with
      status="error" so the model can react. Anything else -> set handoff_reason to
      UNEXPECTED_FAILURE (return a Command) with a generic error message: never show the
      exception text, it can hold internal details.
    """


def build_agent(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    max_model_calls: int = MAX_MODEL_CALLS,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """create_agent(...) with the system prompt, AgentContext as the context schema, and middleware:

    - HandoffGuard
    - built-in PII middleware: emails and card numbers never reach the model
    - built-in model call limit: at most max_model_calls model calls per run
    """
    raise NotImplementedError("Challenge 09")
