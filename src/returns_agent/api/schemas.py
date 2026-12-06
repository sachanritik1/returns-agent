"""Request and response shapes of the HTTP API, and the converters into them."""

from datetime import datetime

from pydantic import BaseModel, Field

from returns_agent.orders.models import Order
from returns_agent.returns.models import Action, Proposal, ReturnRecord


class ItemResponse(BaseModel):
    sku: str
    name: str
    category: str

class OrderResponse(BaseModel):
    order_id: str
    status: str
    items: list[ItemResponse]
    ordered_at: datetime
    delivered_at: datetime | None

class EligibilityResponse(BaseModel):
    sku: str
    eligible: bool
    reasons: list[str]

class ProposeRequest(BaseModel):
    order_id: str
    skus: list[str] = Field(min_length=1)
    action: Action


class ConfirmRequest(BaseModel):
    proposal_id: str


class ProposalResponse(BaseModel):
    proposal_id: str
    order_id: str
    skus: list[str]
    action: Action
    summary: str
    expires_at: datetime


class ReturnResponse(BaseModel):
    return_id: str
    order_id: str
    skus: list[str]
    action: Action
    created_at: datetime


def to_order_response(order: Order) -> OrderResponse:
    return OrderResponse(
        order_id=order.order_id,
        status=order.status,
        items=[ItemResponse(sku=i.sku, name=i.name, category=i.category) for i in order.items],
        ordered_at=order.ordered_at,
        delivered_at=order.delivered_at,
    )



def to_proposal_response(proposal: Proposal) -> ProposalResponse:
    return ProposalResponse(
        proposal_id=proposal.proposal_id,
        order_id=proposal.order_id,
        skus=list(proposal.skus),
        action=proposal.action,
        summary=proposal.summary,
        expires_at=proposal.expires_at,
    )


def to_return_response(record: ReturnRecord) -> ReturnResponse:
    return ReturnResponse(
        return_id=record.return_id,
        order_id=record.order_id,
        skus=list(record.skus),
        action=record.action,
        created_at=record.created_at,
    )
