from fastapi import FastAPI, Header, Depends
from typing import Annotated
from returns_agent.models import Policy
from returns_agent.repository import OrderRepository
from returns_agent.eligibility import check_eligibility, EligibilityResult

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

    def get_customer_id(x_api_key: Annotated[str, Header()]) -> str:
        return x_api_key

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/whoami")
    def get_me(customer_id: Annotated[str, Depends(get_customer_id)]) -> dict[str, str]:
        return {"customer_id": customer_id}
    
    @app.get("/orders")
    def get_orders(customer_id: Annotated[str, Depends(get_customer_id)]):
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
    def get_order_by_id(order_id: str, customer_id: Annotated[str, Depends(get_customer_id)]):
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
        try:
            order = repo.get_order(customer_id, order_id)
            return check_eligibility(order, policy, datetime.now(timezone.utc))
        except ValueError as str(e):
            return ErrorResponse(
                code=404,
                message=e
            )
            
    
    return app
