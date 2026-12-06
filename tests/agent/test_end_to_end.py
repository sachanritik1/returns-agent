from datetime import datetime
from zoneinfo import ZoneInfo

from returns_agent.agent.llm import ModelReply, ScriptedModel, ToolRequest
from returns_agent.agent.loop import Agent, TurnKind
from returns_agent.agent.tools import build_registry
from returns_agent.conversation.session import Session
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.orders.repository import OrderRepository
from returns_agent.policy.models import Policy
from returns_agent.returns.service import ReturnsService

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 8, 6, tzinfo=IST)  # inside the 30 day window of ORD-2001


def test_full_return_flow_with_button_confirmation(repo: OrderRepository, policy: Policy) -> None:
    service = ReturnsService(repo, policy, lambda: NOW)
    session = Session(session_id="S-1", customer_id="CUS-221")
    model = ScriptedModel(
        [
            ModelReply(
                tool_request=ToolRequest(
                    "propose_return",
                    {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"},
                )
            ),
            ModelReply(text="I can refund the lamp. Please press Confirm."),
        ]
    )
    agent = Agent(model, build_registry(repo, service), HandoffRepository(), lambda: NOW)

    # 1. customer asks, agent proposes, nothing is confirmed yet
    result = agent.handle_message(session, "I want to refund the lamp from ORD-2001")
    assert result.kind == TurnKind.AWAITING_CONFIRMATION
    assert result.proposal_id is not None
    assert [c.name for c in session.tool_calls] == ["propose_return"]

    # 2. the customer clicks the button: the app calls confirm, not the model
    record = service.confirm(session.customer_id, result.proposal_id)
    assert record.order_id == "ORD-2001"
    assert record.skus == ("HM-LM-112",)
    assert record.action == "refund"

    # 3. a double click is safe: same return, no duplicate
    assert service.confirm(session.customer_id, result.proposal_id) == record
