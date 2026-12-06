from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from typing import Annotated
from returns_agent.models import Action, Order, Policy
from returns_agent.repository import OrderNotFoundError, OrderRepository
from returns_agent.eligibility import check_eligibility
from returns_agent.returns import (
    NotEligibleError,
    Proposal,
    ProposalExpiredError,
    ProposalNotFoundError,
    ReturnRecord,
    ReturnsService,
    UnknownSkuError,
)

import logging
from datetime import datetime, timedelta, timezone
from pydantic import BaseModel, Field
from collections.abc import Callable

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)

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


class ErrorResponse(BaseModel):
    code: str       # machine-readable, e.g. "order_not_found"
    message: str    # human-readable

class MissingCustomerIdError(Exception):
    pass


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


def create_app(
    repo: OrderRepository,
    policy: Policy,
    clock: Callable[[], datetime] = utc_now,
    proposal_ttl: timedelta = timedelta(minutes=15),
) -> FastAPI:
    """Build the FastAPI app.

    The repository and policy are passed in (not created here) so tests can
    hand in the fixtures, and later a real database can replace the repo.
    """
    app = FastAPI(title="Returns Agent")
    service = ReturnsService(repo, policy, clock, proposal_ttl)

    def get_customer_id(x_customer_id: Annotated[str | None, Header()] = None) -> str:
        if x_customer_id is None:
            raise MissingCustomerIdError()
        return x_customer_id

    @app.exception_handler(OrderNotFoundError)
    def handle_order_not_found(request: Request, exc: OrderNotFoundError) -> JSONResponse:
        # Same response for a missing order and someone else's order, on purpose.
        error = ErrorResponse(code="order_not_found", message="Order not found")
        return JSONResponse(status_code=404, content=error.model_dump())

    @app.exception_handler(MissingCustomerIdError)
    def handle_missing_customer_id(request: Request, exc: MissingCustomerIdError) -> JSONResponse:
        error = ErrorResponse(code="missing_customer_id", message="X-Customer-Id header is required")
        return JSONResponse(status_code=401, content=error.model_dump())

    @app.exception_handler(ProposalNotFoundError)
    def handle_proposal_not_found(request: Request, exc: ProposalNotFoundError) -> JSONResponse:
        # Same answer for a missing proposal and someone else's proposal.
        error = ErrorResponse(code="proposal_not_found", message="Proposal not found")
        return JSONResponse(status_code=404, content=error.model_dump())

    @app.exception_handler(ProposalExpiredError)
    def handle_proposal_expired(request: Request, exc: ProposalExpiredError) -> JSONResponse:
        error = ErrorResponse(
            code="proposal_expired", message="Proposal has expired, please propose again"
        )
        return JSONResponse(status_code=410, content=error.model_dump())

    @app.exception_handler(NotEligibleError)
    def handle_not_eligible(request: Request, exc: NotEligibleError) -> JSONResponse:
        error = ErrorResponse(code="not_eligible", message=f"Not eligible: {exc}")
        return JSONResponse(status_code=422, content=error.model_dump())

    @app.exception_handler(UnknownSkuError)
    def handle_unknown_sku(request: Request, exc: UnknownSkuError) -> JSONResponse:
        error = ErrorResponse(code="unknown_sku", message=f"Not in this order: {exc}")
        return JSONResponse(status_code=422, content=error.model_dump())

    @app.exception_handler(RequestValidationError)
    def handle_invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 has its own shape; use ours instead.
        problems = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        error = ErrorResponse(code="invalid_request", message=problems)
        return JSONResponse(status_code=422, content=error.model_dump())

    @app.exception_handler(Exception)
    def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Full details go to the log; the caller only gets a generic message.
        logger.error("Unhandled error on %s", request.url.path, exc_info=exc)
        error = ErrorResponse(code="internal_error", message="Something went wrong")
        return JSONResponse(status_code=500, content=error.model_dump())

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/orders")
    def get_orders(customer_id: Annotated[str, Depends(get_customer_id)]) -> list[OrderResponse]:
        orders = repo.list_recent_orders(customer_id)
        return [to_order_response(order) for order in orders]

    @app.get("/orders/{order_id}")
    def get_order_by_id(order_id: str, customer_id: Annotated[str, Depends(get_customer_id)]) -> OrderResponse:
        return to_order_response(repo.get_order(customer_id, order_id))

    @app.get("/orders/{order_id}/eligibility")
    def get_eligibility(
        order_id: str,
        customer_id: Annotated[str, Depends(get_customer_id)],
    ) -> list[EligibilityResponse]:
        order = repo.get_order(customer_id, order_id)
        results = check_eligibility(order, policy, clock())
        return [
            EligibilityResponse(sku=r.sku, eligible=r.eligible, reasons=list(r.reasons))
            for r in results
        ]

    @app.post("/returns/propose")
    def propose_return(
        body: ProposeRequest,
        customer_id: Annotated[str, Depends(get_customer_id)],
    ) -> ProposalResponse:
        proposal = service.propose(customer_id, body.order_id, body.skus, body.action)
        return to_proposal_response(proposal)

    @app.post("/returns/confirm")
    def confirm_return(
        body: ConfirmRequest,
        customer_id: Annotated[str, Depends(get_customer_id)],
    ) -> ReturnResponse:
        return to_return_response(service.confirm(customer_id, body.proposal_id))

    return app
