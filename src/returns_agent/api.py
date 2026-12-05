from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse
from typing import Annotated
from returns_agent.models import EligibilityResult, Policy
from returns_agent.repository import OrderNotFoundError, OrderRepository
from returns_agent.eligibility import check_eligibility

from datetime import datetime, timezone
from pydantic import BaseModel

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

class ErrorResponse(BaseModel):
    code: str       # machine-readable, e.g. "order_not_found"
    message: str    # human-readable



def create_app(repo: OrderRepository, policy: Policy) -> FastAPI:
    """Build the FastAPI app.

    The repository and policy are passed in (not created here) so tests can
    hand in the fixtures, and later a real database can replace the repo.
    """
    app = FastAPI(title="Returns Agent")

    def get_customer_id(x_customer_id: Annotated[str, Header()]) -> str:
        return x_customer_id

    @app.exception_handler(OrderNotFoundError)
    def handle_order_not_found(request: Request, exc: OrderNotFoundError) -> JSONResponse:
        # Same response for a missing order and someone else's order, on purpose.
        error = ErrorResponse(code="order_not_found", message="Order not found")
        return JSONResponse(status_code=404, content=error.model_dump())

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/orders")
    def get_orders(customer_id: Annotated[str, Depends(get_customer_id)]) -> list[OrderResponse]:
        orders = repo.list_recent_orders(customer_id)
        response : list[OrderResponse] = []
        for order in orders:
            response.append(OrderResponse(
            order_id=order.order_id,
            status=order.status,
            items=[ItemResponse(sku=i.sku, name=i.name, category=i.category) for i in order.items],
            ordered_at=order.ordered_at,
            delivered_at=order.delivered_at,
        ))
        return response


    @app.get("/orders/{order_id}")
    def get_order_by_id(order_id: str, customer_id: Annotated[str, Depends(get_customer_id)]) -> OrderResponse:
        order = repo.get_order(customer_id, order_id)
        return OrderResponse(
            order_id=order.order_id,
            status=order.status,
            items=[ItemResponse(sku=i.sku, name=i.name, category=i.category) for i in order.items],
            ordered_at=order.ordered_at,
            delivered_at=order.delivered_at,
        )
    
    @app.get("/orders/{order_id}/eligibility")
    def get_eligibility(
        order_id: str,
        customer_id: Annotated[str, Depends(get_customer_id)],
    ) -> tuple[EligibilityResult, ...]:
        order = repo.get_order(customer_id, order_id)
        return check_eligibility(order, policy, datetime.now(timezone.utc))

    return app
