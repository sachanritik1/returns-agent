from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

type Action = Literal["exchange", "refund"]


class Proposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    proposal_id: str
    customer_id: str
    order_id: str
    skus: tuple[str, ...]
    action: Action
    summary: str
    created_at: datetime
    expires_at: datetime


class ReturnRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    return_id: str
    customer_id: str
    order_id: str
    skus: tuple[str, ...]
    action: Action
    created_at: datetime
