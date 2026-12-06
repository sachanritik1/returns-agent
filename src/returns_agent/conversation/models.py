from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel


class Role(str, Enum):
    CUSTOMER = "customer"
    AGENT = "agent"


class Message(BaseModel):
    role: Role
    text: str
    at: datetime


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: Any
    ok: bool
