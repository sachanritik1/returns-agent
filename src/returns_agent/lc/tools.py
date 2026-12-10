"""Challenge 02: tools, and keeping the customer id out of the model's hands.

Read challenges/02_tools/README.md first.
Tests: uv run pytest challenges/02_tools -v
"""

from langchain_core.tools import BaseTool
from langgraph.prebuilt import ToolNode

from returns_agent.orders.repository import OrderRepository
from returns_agent.returns.service import ReturnsService


def build_tools(repo: OrderRepository, service: ReturnsService) -> list[BaseTool]:
    """Return three LangChain tools: get_order, list_recent_orders and propose_return.

    Same behaviour as `build_registry` in agent/tools.py, plus:
    - The customer id comes from the run context: take a `runtime: ToolRuntime[AgentContext]`
      parameter and read `runtime.context.customer_id`. It must NOT appear in the schema the
      model sees (`tool.tool_call_schema`).
    - Arguments are validated: `skus` needs at least one item, `action` is "refund" or "exchange",
      `limit` is between 1 and 20.
    - Do not echo the customer id back to the model (exclude it from the order JSON).
    - propose_return stores the proposal id in graph state under "pending_proposal_id".
      A tool changes state by returning `Command(update={...})`; that update must also include
      the ToolMessage answering the call (use `runtime.tool_call_id`).
    - Good descriptions: they are the only documentation the model gets.

    Challenge 08 comes back here: get_order should report progress with `runtime.stream_writer`.
    """
    raise NotImplementedError("Challenge 02")


def build_tool_node(tools: list[BaseTool]) -> ToolNode:
    """A ToolNode that runs the tools and decides which errors the model may see.

    - Expected errors (handoff.triggers.EXPECTED_ERRORS) and bad arguments from the model become
      ToolMessages with status="error", so the model can explain or correct itself.
    - Any other exception must propagate: it is a bug or an outage, and a human takes over.
    Look at the `handle_tool_errors` parameter of ToolNode.
    """
    raise NotImplementedError("Challenge 02")
