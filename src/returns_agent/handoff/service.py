"""The handoff action: build the record, store it, stop the session."""

from datetime import datetime

from returns_agent.conversation.session import Session
from returns_agent.handoff.models import HandoffReason, HandoffRecord
from returns_agent.handoff.repository import HandoffRepository


def build_handoff_record(
    session: Session,
    reason: HandoffReason,
    created_at: datetime,
    order_id: str | None = None,
) -> HandoffRecord:
    """Snapshot the session into a frozen record.

    The customer id always comes from the session, never from a parameter.
    """
    return HandoffRecord(
        reason=reason,
        customer_id=session.customer_id,
        tool_calls=tuple(session.tool_calls),
        transcript=tuple(session.transcript),
        order_id=order_id,
        created_at=created_at,
    )


def handoff_to_human(
    session: Session,
    reason: HandoffReason,
    store: HandoffRepository,
    now: datetime,
    order_id: str | None = None,
) -> str:
    """Hand the conversation to a person and return the handoff id.

    Calling it again on a session that is already handed off returns the first
    id and creates no second record.
    """
    if session.handoff_id is not None:
        return session.handoff_id

    record = build_handoff_record(session, reason, now, order_id)
    handoff_id = store.add(record)
    session.mark_handed_off(handoff_id)
    return handoff_id
