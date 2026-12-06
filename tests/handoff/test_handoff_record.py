from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from returns_agent.conversation.models import Role
from returns_agent.conversation.session import Session
from returns_agent.handoff.models import HandoffReason, HandoffRecord
from returns_agent.handoff.service import build_handoff_record

NOW = datetime(2026, 8, 6, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


@pytest.fixture
def session() -> Session:
    return Session(session_id="S-1", customer_id="CUS-221")


def test_handoff_record_accepts_empty_history() -> None:
    record = HandoffRecord(
        reason=HandoffReason.CUSTOMER_REQUESTED,
        customer_id="CUS-221",
        tool_calls=(),
        transcript=(),
        created_at=NOW,
    )

    assert record.order_id is None
    assert record.transcript == ()


def test_build_handoff_record_records_the_sessions_customer_id(session: Session) -> None:
    record = build_handoff_record(session, HandoffReason.REJECTED_N_TIMES, NOW, order_id="ORD-2001")

    assert record.customer_id == "CUS-221"


def test_record_is_a_snapshot(session: Session) -> None:
    session.add_message(Role.CUSTOMER, "get me a human", NOW)
    record = build_handoff_record(session, HandoffReason.CUSTOMER_REQUESTED, NOW)
    session.add_message(Role.CUSTOMER, "never mind, return my lamp", NOW)  # added later

    assert len(record.transcript) == 1


def test_record_keeps_the_order_id_when_given(session: Session) -> None:
    record = build_handoff_record(
        session, HandoffReason.REJECTED_N_TIMES, NOW, order_id="ORD-2001"
    )

    assert record.order_id == "ORD-2001"


def test_record_order_id_is_none_when_not_given(session: Session) -> None:
    record = build_handoff_record(session, HandoffReason.CUSTOMER_REQUESTED, NOW)

    assert record.order_id is None


def test_record_cannot_be_changed_after_it_is_built(session: Session) -> None:
    record = build_handoff_record(session, HandoffReason.CUSTOMER_REQUESTED, NOW)

    with pytest.raises(ValidationError):
        setattr(record, "reason", HandoffReason.REJECTED_N_TIMES)

    assert record.reason == HandoffReason.CUSTOMER_REQUESTED
