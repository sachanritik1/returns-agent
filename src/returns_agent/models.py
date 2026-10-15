from typing import Literal
from datetime import datetime
from pydantic import BaseModel, Field
from decimal import Decimal
# from enum import StrEnum
from dataclasses import dataclass


class Item(BaseModel):
    name: str = Field(..., description="Name of the item")
    sku: str = Field(..., description="SKU of the item")
    price: Decimal = Field(gt=0, description="Price must be greater than 0")
    quantity: int = Field(ge=1, description="Quantity must be greater than 0")
    category: Literal["electronics", "apparel", "home"]
    opened: bool = Field(..., description="Indicates if the item has been opened")
    clearance: bool = Field(..., description="Indicates if the item is on clearance")


# class OrderStatus(StrEnum):
#     PENDING = "pending"
#     SHIPPED = "shipped"
#     DELIVERED = "delivered"
#     CANCELLED = "cancelled"

class Order(BaseModel):
    order_id: str = Field(..., description="Unique identifier for the order")
    customer_id: str = Field(..., description="Unique identifier for the customer")
    status: Literal["pending", "shipped", "delivered", "cancelled"] = Field(..., description="Status of the order")
    items: list[Item] = Field(min_length=1)
    ordered_at: datetime = Field(..., description="Timestamp when the order was placed")
    delivered_at: datetime | None = Field(None, description="Timestamp when the order was delivered")


@dataclass(frozen=True)
class EligibilityResult:
    sku: str
    eligible: bool
    allowed_actions: tuple[Literal["exchange", "refund"], ...]
    reasons: tuple[str, ...]