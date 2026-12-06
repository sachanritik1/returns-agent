"""The handoff action: build the record, store it, stop the session."""

from datetime import datetime

from returns_agent.handoff import HandoffReason
from returns_agent.handoff_store import HandoffRepository
from returns_agent.session import Session
from returns_agent.triggers import build_handoff_record


def handoff_to_human(
    session: Session,
    reason: HandoffReason,
    store: HandoffRepository,
    now: datetime,
    order_id: str | None = None,
) -> str:
    """Hand the conversation to a person and return the handoff id.
    """

    if session.handoff_id is not None:
        return session.handoff_id
        
    record = build_handoff_record(session=session, reason=reason, order_id=order_id, created_at=now)
    handoff_id = store.add(record=record)
    session.mark_handed_off(handoff_id=handoff_id)
    return handoff_id
