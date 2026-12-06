from enum import Enum
from pydantic import BaseModel, ConfigDict
from datetime import datetime
from typing import Any

class HandoffReason(str, Enum):
    CUSTOMER_REQUESTED = "customer_requested"
    UNEXPECTED_FAILURE = "unexpected_failure"
    REJECTED_N_TIMES = "rejected_n_times"

class Role(str, Enum):
    CUSTOMER = "customer"
    AGENT = 'agent'

class Message(BaseModel):
    role: Role
    text: str
    at: datetime

class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: Any
    ok: bool

class HandoffRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    reason: HandoffReason
    customer_id: str
    order_id: str | None = None
    tool_calls: tuple[ToolCall, ...]
    transcript: tuple[Message, ...]
    created_at: datetime