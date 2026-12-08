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
        customer_id="CUS-221",
        messages=("Hello, I need help with my Order.", "Can you return it?", "Order number is ORD-2001."),
        script=(
            ModelReply(text="Sure, I can help you with that."),
            ModelReply(text="I can initiate a return for your order. Please provide your order number."),
            ModelReply(
                tool_request=ToolRequest(
                    "get_order",
                    {"order_id": "ORD-2001"},
                )
            ),
            ModelReply(
                tool_request=ToolRequest(
                    "propose_return",
                    {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"},
                )
            ),
            ModelReply(text="I can refund the lamp. Please press Confirm."),
        ),
        expect_kind=TurnKind.AWAITING_CONFIRMATION,
        expect_tools=(
            "get_order",
            "propose_return"
        ),
        expect_tool_ok=True,
    ),
    Scenario(
        name="an item that is not eligible for return",
        customer_id="CUS-221",
        messages=("Hello, I need help with my Order.", "Can you return it?", "Order number is ORD-2002."),
        script=(
            ModelReply(text="Sure, I can help you with that."),
            ModelReply(text="I can initiate a return for your order. Please provide your order number."),
            ModelReply(
                tool_request=ToolRequest(
                    "get_order",
                    {"order_id": "ORD-2002"},
                )
            ),
            ModelReply(
                tool_request=ToolRequest(
                    "propose_return",
                    {"order_id": "ORD-2002", "skus": ["HM-LM-112"], "action": "refund"},
                )
            ),
            ModelReply(text="I'm sorry, but the lamp is not eligible for a refund."),
        ),
        expect_kind=TurnKind.REPLY,
        expect_tools=(
            "get_order",
            "propose_return"
        ),
        expect_tool_ok=False,
    ),
)  


