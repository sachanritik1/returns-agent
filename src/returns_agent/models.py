from pathlib import Path
from typing import  Literal
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from decimal import Decimal
# from enum import StrEnum
from dataclasses import dataclass
from pydantic.alias_generators import to_camel



class APIModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
    )


type Category = Literal["electronics", "apparel", "home"]
class Item(APIModel):
    name: str = Field(..., description="Name of the item")
    sku: str = Field(..., description="SKU of the item")
    @field_validator("sku")
    @classmethod
    def normalize_sku(cls, v: str) -> str:
        return v.strip().upper()
    price: Decimal = Field(gt=0, description="Price must be greater than 0")
    quantity: int = Field(ge=1, description="Quantity must be greater than 0")
    category: Category
    opened: bool = Field(..., description="Indicates if the item has been opened")
    clearance: bool = Field(..., description="Indicates if the item is on clearance")


# class OrderStatus(StrEnum):
#     PENDING = "pending"
#     SHIPPED = "shipped"
#     DELIVERED = "delivered"
#     CANCELLED = "cancelled"

type Status = Literal["pending", "shipped", "delivered", "cancelled"]

class Order(APIModel):
    order_id: str = Field(..., description="Unique identifier for the order")
    customer_id: str = Field(..., description="Unique identifier for the customer")
    status: Status = Field(..., description="Status of the order")
    items: list[Item] = Field(min_length=1)
    ordered_at: datetime = Field(..., description="Timestamp when the order was placed")
    delivered_at: datetime | None = Field(None, description="Timestamp when the order was delivered")

    @model_validator(mode="after")           # runs after fields are parsed
    def delivered_needs_date(self) -> "Order":
        if self.status == "delivered" and self.delivered_at is None:
            raise ValueError("delivered orders must have deliveredAt")
        return self

type Action = Literal["exchange", "refund"]

@dataclass(frozen=True)
class EligibilityResult:
    sku: str
    eligible: bool
    allowed_actions: tuple[Action, ...]
    reasons: tuple[str, ...]



class CategoryRules(APIModel):
    window_days: int = Field(gt=0, description="Return window in days for the category")
    opened_allowed_actions: tuple[Action, ...] = Field(default=("exchange", "refund"), min_length=1)

class Policy(APIModel):
    version: str = Field( description="Version of the policy")
    default_window_days: int = Field(description="Default return window in days")
    clearance_returnable: bool = Field(description="Indicates if clearance items are returnable")
    categories: dict[Category, CategoryRules]


class PolicyLoadError(Exception):
    """Policy could not be loaded or is invalid."""

class OrderLoadError(Exception):
    """Order could not be loaded or is invalid."""

def load_order(path: Path) -> Order:
    try:
        raw = path.read_text()
        return Order.model_validate_json(raw)
    except (OSError, ValidationError) as e:
        raise OrderLoadError(f"cannot load order from {path}") from e
    
def load_policy(path: Path) -> Policy:
    try:
        raw = path.read_text()
        return Policy.model_validate_json(raw)
    except (OSError, ValidationError) as e:
        raise PolicyLoadError(f"cannot load policy from {path}") from e


