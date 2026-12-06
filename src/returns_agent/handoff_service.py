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

    Rules to implement:
      1. Build the record with build_handoff_record (customer id comes from the session).
      2. Store it with store.add(...).
      3. Mark the session as handed off with session.mark_handed_off().
      4. Calling it again on a session that is already handed off must NOT create
         a second record. Decide what to return then (the first handoff id?) and
         write down why. You will need to remember the id somewhere.
    """
    # TODO
    raise NotImplementedError
