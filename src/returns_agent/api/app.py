from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import Depends, FastAPI

from returns_agent.api.dependencies import get_customer_id
from returns_agent.api.errors import register_error_handlers
from returns_agent.api.schemas import (
    ConfirmRequest,
    EligibilityResponse,
    OrderResponse,
    ProposalResponse,
    ProposeRequest,
    ReturnResponse,
    to_order_response,
    to_proposal_response,
    to_return_response,
)
from returns_agent.orders.repository import OrderRepository
from returns_agent.policy.eligibility import check_eligibility
from returns_agent.policy.models import Policy
from returns_agent.returns.service import ReturnsService


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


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
    register_error_handlers(app)
    service = ReturnsService(repo, policy, clock, proposal_ttl)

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
