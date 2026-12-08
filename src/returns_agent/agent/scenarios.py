from dataclasses import dataclass
from returns_agent.agent.llm import ModelReply, ToolRequest
from returns_agent.agent.loop import TurnKind
from returns_agent.handoff.models import HandoffReason

@dataclass(frozen=True)
class Scenario:
    name: str
    customer_id: str
    messages: tuple[str, ...]          # customer turns, in order
    script: tuple[ModelReply, ...]     # what the fake model says
    expect_kind: TurnKind              # outcome of the LAST turn
    expect_tools: tuple[str, ...] = ()   # tools called, in order
    expect_handoff: HandoffReason | None = None
    expect_tool_ok: bool | None = None   # did the last tool call succeed?

SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="Test Scenario 1",
        customer_id="customer1",
        messages=("Hello, I need help with my Order.", "Can you return it?", "Order number is 12345."),
        script=(
            ModelReply(text="Sure, I can help you with that."),
            ModelReply(text="I can initiate a return for your order. Please provide your order number."),
            ModelReply(
                tool_request=ToolRequest(
                    "get_order",
                    {"order_id": "12345"},
                )
            ),
            ModelReply(
                tool_request=ToolRequest(
                    "propose_return",
                    {"order_id": "12345", "skus": ["item1"], "action": "refund"},
                )
            ),
        ),
        expect_kind=TurnKind.REPLY,
        expect_tools=(
            "get_order",
            "propose_return"
        ),
        expect_tool_ok=True,
    ),
)  


