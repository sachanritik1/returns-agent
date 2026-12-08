from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


from returns_agent.conversation.session import Session
from returns_agent.orders.repository import OrderRepository
from returns_agent.returns.models import Action
from returns_agent.returns.service import ReturnsService
from returns_agent.conversation.models import ToolCall
from returns_agent.agent.llm import ToolRequest
from returns_agent.handoff.triggers import EXPECTED_ERRORS


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")  # any unknown field is an error


class GetOrderArgs(StrictArgs):
    order_id: str

class ListRecentOrdersArgs(StrictArgs):
    limit: int = Field(default=5, gt=0, le=20)

class ProposeReturnArgs(StrictArgs):
    order_id: str
    skus: list[str] = Field(min_length=1)
    action: Action


@dataclass(frozen=True)
class ToolSpec:
    name: str
    args_model: type[StrictArgs]
    run: Callable[[Session, Any], Any]
    description: str = ""  # shown to the model so it knows when to use the tool


def build_registry(repo: OrderRepository, service: ReturnsService) -> dict[str, ToolSpec]:
    def get_order(session: Session, args: GetOrderArgs) -> dict[str, Any]:
        # customer_id comes from the session, never from the model's arguments
        order = repo.get_order(session.customer_id, args.order_id)
        return order.model_dump(mode="json", exclude={"customer_id"})

    def list_recent_orders(session: Session, args: ListRecentOrdersArgs) -> list[dict[str, Any]]:
        orders = repo.list_recent_orders(customer_id=session.customer_id, limit=args.limit)
        return [order.model_dump(mode="json", exclude={"customer_id"}) for order in orders]

    def propose_return(session: Session, args: ProposeReturnArgs) -> dict[str, Any]:
        proposal = service.propose(
            customer_id=session.customer_id,
            order_id=args.order_id,
            skus=args.skus,
            action=args.action,
        )
        # a new proposal replaces any older pending one
        session.set_pending_proposal(proposal.proposal_id)
        return proposal.model_dump(mode="json", exclude={"customer_id"})


    return {
        "get_order": ToolSpec(
            "get_order",
            GetOrderArgs,
            get_order,
            "Look up one of the customer's orders by order id: items, status and delivery date.",
        ),
        "list_recent_orders": ToolSpec(
            "list_recent_orders",
            ListRecentOrdersArgs,
            list_recent_orders,
            "List the customer's most recent orders, newest first. Use when they do not know the order id.",
        ),
        "propose_return": ToolSpec(
            "propose_return",
            ProposeReturnArgs,
            propose_return,
            "Check eligibility and prepare a return or exchange for items of one order. "
            "This only PROPOSES: nothing is returned until the customer presses Confirm. "
            "Tell the customer to press Confirm after a successful proposal.",
        ),
    }

def failed(request: ToolRequest, message: str) -> ToolCall:
    return ToolCall(name=request.name, arguments=request.arguments, result={"error": message}, ok=False)


def run_tool(registry: dict[str, ToolSpec], session: Session, request: ToolRequest) -> ToolCall:
    spec = registry.get(request.name)
    if spec is None:
        return failed(request, f"unknown tool: {request.name}")

    try:
        args = spec.args_model.model_validate(request.arguments)
    except ValidationError as e:
        return failed(request, "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()
        ))

    try:
        result = spec.run(session, args)
    except EXPECTED_ERRORS as exc:
        return failed(request, str(exc) or type(exc).__name__)

    return ToolCall(name=request.name, arguments=request.arguments, result=result, ok=True)