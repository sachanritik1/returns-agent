from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict

from returns_agent.conversation.models import Message, ToolCall


class HandoffReason(str, Enum):
    CUSTOMER_REQUESTED = "customer_requested"
    UNEXPECTED_FAILURE = "unexpected_failure"
    REJECTED_N_TIMES = "rejected_n_times"
    TOO_MANY_STEPS = "too_many_steps"


class HandoffRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    reason: HandoffReason
    customer_id: str
    order_id: str | None = None
    tool_calls: tuple[ToolCall, ...]
    transcript: tuple[Message, ...]
    created_at: datetime
