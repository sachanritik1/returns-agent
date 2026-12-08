from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from returns_agent.agent.llm import ModelReply, ToolRequest
from returns_agent.agent.loop import TurnKind
from returns_agent.handoff.models import HandoffReason

IST = ZoneInfo("Asia/Kolkata")
# ORD-2001 (home, delivered 2026-08-05, 30 day window) is returnable on this day
INSIDE_WINDOW = datetime(2026, 8, 6, tzinfo=IST)
# ORD-2002 (electronics, delivered 2026-09-24, 15 day window) has expired by this day
OUTSIDE_WINDOW = datetime(2026, 11, 13, tzinfo=IST)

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
    expect_error: str | None = None
    now: datetime = INSIDE_WINDOW        # the clock the scenario runs at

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
        name="An item that is outside the return window",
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
                    {"order_id": "ORD-2002", "skus": ["EL-HP-200"], "action": "refund"},
                )
            ),
            ModelReply(text="I'm sorry, but the headphones are not eligible for a refund."),
        ),
        expect_kind=TurnKind.REPLY,
        expect_tools=(
            "get_order",
            "propose_return"
        ),
        expect_tool_ok=False,
        expect_error="window expired",
        now=OUTSIDE_WINDOW,
    ),

    Scenario(
        name="Item is not part of the order",
        customer_id="CUS-221",
        messages=("Hello, I need help with my Order.", "Can you return it?", "Order number is ORD-2001."),
        script=(
            ModelReply(text="Sure, I can help you with that."),
            ModelReply(text="I can initiate a return for your order. Please provide your order number."),
            ModelReply(
                tool_request=ToolRequest(
                    "get_order",
                    {"order_id": "ORD-404"},   
                )
            ),
            ModelReply(text="I'm sorry, but I couldn't find that order. Please check the order number and try again."),
        ),
        expect_kind=TurnKind.REPLY,
        expect_tools=(
            "get_order",
        ),
        expect_tool_ok=False,
        expect_error="Order not found",
    ),
    Scenario(
        name="The customer asking for a human",
        customer_id="CUS-221",
        messages=("Hello, I need help with my Order.", "I want to speak to a human."),
        script=(
            ModelReply(text="Sure, I can help you with that."),
        ),
        expect_kind=TurnKind.HANDED_OFF,
        expect_handoff=HandoffReason.CUSTOMER_REQUESTED,
    ),
)  


