import re
from enum import Enum
from pydantic import BaseModel, ConfigDict
from datetime import datetime
from typing import Any
from returns_agent.session import Session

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


# Each pattern is one way of asking for a person. They are checked one by one.
#   \b       word boundary, so "human" matches but "humanity" does not
#   \s+      one or more spaces
#   (a|b)    a or b
#   (?!...)  "not followed by ...", used to skip "human resources"
HUMAN_REQUEST_PATTERNS: list[re.Pattern[str]] = [
    # "real person", "live agent", "actual human"
    re.compile(r"\b(real|actual|live)\s+(person|human|agent)\b", re.IGNORECASE),
    # "talk to a human", "speak with someone", "chat to your manager"
    re.compile(
        r"\b(talk|speak|chat)\s+(to|with)\s+(a\s+|an\s+|the\s+|your\s+)?"
        r"(human|person|agent|representative|manager|supervisor|someone|somebody)\b",
        re.IGNORECASE,
    ),
    # "connect me to ...", "transfer me to ...", "put me through to ..."
    re.compile(r"\b(connect|transfer|put)\s+me\s+(to|with|through)\b", re.IGNORECASE),
    # "I want a human", "need a representative", but not "human resources"
    re.compile(r"\b(human|representative|supervisor)\b(?!\s+resources)", re.IGNORECASE),
    # "someone real I can talk to", "is there anyone I can speak to"
    re.compile(r"\b(someone|somebody|anyone|anybody)\b.{0,25}\b(talk|speak|chat)\b", re.IGNORECASE),
]


def wants_human(text: str) -> bool:
    """True if the customer is asking to talk to a person.

    Limits: it only knows the phrasings above, so a paraphrase can be missed,
    and it does not understand negation ("I don't want a human" still matches).
    Leaning towards handing off is deliberate: a false positive costs a human a
    few minutes, a missed request costs the customer's trust.
    """
    return any(pattern.search(text) for pattern in HUMAN_REQUEST_PATTERNS)

