"""When should the conversation be handed to a human?

These checks run in code, not in the model. `check_handoff` only decides and
returns a reason; building the HandoffRecord happens elsewhere.
"""

from returns_agent.handoff import HandoffReason, Role, wants_human, HandoffRecord
from returns_agent.repository import OrderNotFoundError
from returns_agent.returns import (
    NotEligibleError,
    ProposalExpiredError,
    ProposalNotFoundError,
    UnknownSkuError,
)
from returns_agent.session import Session
from datetime import datetime

MAX_REJECTIONS = 3

# Normal "no" answers. They count towards MAX_REJECTIONS, they do not hand off
# on their own. Anything not listed here is treated as unexpected.
EXPECTED_ERRORS = (
    NotEligibleError,
    UnknownSkuError,
    ProposalExpiredError,
    ProposalNotFoundError,
    OrderNotFoundError,
)


def should_handoff_for_rejections(count: int) -> bool:
    return count >= MAX_REJECTIONS


def is_unexpected_error(exc: Exception) -> bool:
    # Safer to list what is expected: a new, unplanned error then hands off by default.
    return not isinstance(exc, EXPECTED_ERRORS)


def last_customer_text(session: Session) -> str | None:
    for message in reversed(session.transcript):
        if message.role == Role.CUSTOMER:
            return message.text
    return None


def check_handoff(session: Session, error: Exception | None = None) -> HandoffReason | None:
    """Return why we should hand off now, or None to carry on.

    Priority: an explicit request for a person, then an unexpected failure,
    then too many rejections.
    """
    text = last_customer_text(session)
    if text is not None and wants_human(text):
        return HandoffReason.CUSTOMER_REQUESTED

    if error is not None and is_unexpected_error(error):
        return HandoffReason.UNEXPECTED_FAILURE

    if any(should_handoff_for_rejections(n) for n in session.rejection_count.values()):
        return HandoffReason.REJECTED_N_TIMES

    return None

def build_handoff_record(session: Session, reason: HandoffReason, created_at:datetime, order_id : str | None = None) -> HandoffRecord:
    
    return HandoffRecord(
        reason=reason,
        customer_id=session.customer_id,
        tool_calls=tuple(session.tool_calls),
        transcript=tuple(session.transcript),
        order_id=order_id,
        created_at=created_at
    )