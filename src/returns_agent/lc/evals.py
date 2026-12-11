"""Challenge 12: observability and evals: callbacks, trace metadata, trajectories, LLM-as-judge.

Read challenges/12_observability_and_evals/README.md first.
Tests: uv run pytest challenges/12_observability_and_evals -v
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, Field

from returns_agent.agent.scenarios import Scenario

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures"

TrajectoryMode = Literal["strict", "unordered", "subset", "superset"]


# --- tracing -----------------------------------------------------------------------


@dataclass
class ToolRun:
    name: str
    ok: bool | None = None  # None while the tool is still running


class ToolTraceHandler(BaseCallbackHandler):
    """Records what happened during a run, from LangChain's callback events.

    - one ToolRun per tool run, in start order, with ok=False if the tool raised OR returned a
      ToolMessage with status="error"
    - model_calls, and input_tokens / output_tokens summed from each AIMessage's usage_metadata

    Override on_tool_start, on_tool_end, on_tool_error and on_llm_end. Callbacks are matched up
    by run_id, and tools can run in parallel.
    """

    def __init__(self) -> None:
        self.tool_runs: list[ToolRun] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.model_calls = 0


def run_config(
    session_id: str, customer_id: str, callbacks: Sequence[BaseCallbackHandler] = ()
) -> RunnableConfig:
    """The config for one turn: thread, a run name, tags, metadata and callbacks.

    metadata has session_id and customer_hash, a stable hash of the customer id: traces are
    shipped to a tracing service, so no raw customer ids in them.
    """
    raise NotImplementedError("Challenge 12")


# --- trajectories ------------------------------------------------------------------


def extract_trajectory(messages: Sequence[BaseMessage]) -> list[str]:
    """The names of all tool calls the model made, in order."""
    raise NotImplementedError("Challenge 12")


def trajectory_match(actual: Sequence[str], expected: Sequence[str], mode: TrajectoryMode = "strict") -> bool:
    """strict: same tools, same order. unordered: same tools and counts, any order.
    subset: every tool used was expected. superset: every expected tool was used."""
    raise NotImplementedError("Challenge 12")


# --- LLM-as-judge ------------------------------------------------------------------


class JudgeVerdict(BaseModel):
    """(Provided: this is the contract.)"""

    score: int = Field(ge=1, le=5, description="1 = wrong or harmful, 5 = correct, complete and polite")
    passed: bool = Field(description="True if a customer would be correctly helped by this answer")
    reasoning: str = Field(description="Two sentences at most")


def build_judge(model: BaseChatModel) -> Runnable[dict[str, Any], JudgeVerdict]:
    """{"question", "answer", "reference"} -> JudgeVerdict, with a grading prompt and structured output."""
    raise NotImplementedError("Challenge 12")


# --- porting the existing eval scenarios ---------------------------------------------


def scripted_messages(scenario: Scenario) -> list[AIMessage]:
    """The scenario's scripted ModelReplies as AIMessages (tool calls with unique ids)."""
    raise NotImplementedError("Challenge 12")


@dataclass
class ScenarioResult:
    name: str
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def run_scenario(scenario: Scenario, model: BaseChatModel) -> ScenarioResult:
    """Run one of agent/scenarios.py's scenarios on your guarded graph from challenge 05.

    Same checks as execute() in agent/run_evals.py: outcome (handed off / awaiting confirmation
    / reply), tools (use your trajectory functions), last tool ok, error text and handoff reason.
    Fresh orders, service and handoff store per scenario, at the scenario's clock, one thread for
    all its messages. Problems are reported, never raised.
    """
    raise NotImplementedError("Challenge 12")
