from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from returns_agent.common import APIModel


type Category = Literal["electronics", "apparel", "home"]


class Item(APIModel):
    sku: str = Field(..., description="SKU of the item")
    name: str = Field(..., description="Name of the item")
    category: Category

    @field_validator("sku")
    @classmethod
    def normalize_sku(cls, v: str) -> str:
        return v.strip().upper()


type Status = Literal["pending", "shipped", "delivered", "cancelled"]


class Order(APIModel):
    order_id: str = Field(..., description="Unique identifier for the order")
    customer_id: str = Field(..., description="Unique identifier for the customer")
    status: Status = Field(..., description="Status of the order")
    items: list[Item] = Field(min_length=1)
    ordered_at: datetime = Field(..., description="Timestamp when the order was placed")
    delivered_at: datetime | None = Field(
        None, description="Timestamp when the order was delivered"
    )

    @model_validator(mode="after")  # runs after fields are parsed
    def delivered_needs_date(self) -> "Order":
        if self.status == "delivered" and self.delivered_at is None:
            raise ValueError("delivered orders must have deliveredAt")
        return self


class OrderLoadError(Exception):
    """Order could not be loaded or is invalid."""


def load_order(path: Path) -> Order:
    try:
        raw = path.read_text()
        return Order.model_validate_json(raw)
    except (OSError, ValidationError) as e:
        raise OrderLoadError(f"cannot load order from {path}") from e
