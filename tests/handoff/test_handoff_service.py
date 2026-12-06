"""Tests for handoff_to_human and HandoffRepository.

Handoff ids are random, so tests use the id the function returns.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from returns_agent.conversation.models import Role
from returns_agent.handoff.models import HandoffReason
from returns_agent.handoff.service import handoff_to_human
from returns_agent.handoff.repository import HandoffNotFoundError, HandoffRepository
from returns_agent.conversation.session import Session

NOW = datetime(2026, 8, 6, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


@pytest.fixture
def session() -> Session:
    s = Session(session_id="S-1", customer_id="CUS-221")
    s.add_message(Role.CUSTOMER, "get me a human", NOW)
    return s


@pytest.fixture
def store() -> HandoffRepository:
    return HandoffRepository()


# Example test, already written for you.
def test_handoff_stores_a_record_a_human_can_read(
    session: Session, store: HandoffRepository
) -> None:
    handoff_id = handoff_to_human(session, HandoffReason.CUSTOMER_REQUESTED, store, NOW, "ORD-2001")

    record = store.get(handoff_id)
    assert record.customer_id == "CUS-221"
    assert record.order_id == "ORD-2001"
    assert record.reason == HandoffReason.CUSTOMER_REQUESTED
    assert [m.text for m in record.transcript] == ["get me a human"]


def test_handoff_marks_the_session_as_handed_off(
    session: Session, store: HandoffRepository
) -> None:
    assert session.handed_off is False

    handoff_id = handoff_to_human(session, HandoffReason.REJECTED_N_TIMES, store, NOW)

    assert session.handed_off is True
    assert session.handoff_id == handoff_id


def test_second_handoff_does_not_create_a_second_record(
    session: Session, store: HandoffRepository
) -> None:
    handoff_id1 = handoff_to_human(session, HandoffReason.REJECTED_N_TIMES, store, NOW)
    session.add_message(Role.CUSTOMER, "hello? anyone there?", NOW)
    handoff_id2 = handoff_to_human(session, HandoffReason.REJECTED_N_TIMES, store, NOW)

    assert handoff_id1 == handoff_id2
    assert len(store.list_all()) == 1
    # the stored record is still the first one, not rebuilt with the later message
    assert len(store.get(handoff_id1).transcript) == 1


def test_unknown_handoff_id_raises(store: HandoffRepository) -> None:
    with pytest.raises(HandoffNotFoundError):
        store.get("HND-nope")


def test_list_all_returns_oldest_first(store: HandoffRepository) -> None:
    session1 = Session(session_id="S-001", customer_id="C-001")
    session2 = Session(session_id="S-002", customer_id="C-002")
    handoff_to_human(session1, HandoffReason.REJECTED_N_TIMES, store, NOW)
    handoff_to_human(session2, HandoffReason.REJECTED_N_TIMES, store, NOW)

    assert [r.customer_id for r in store.list_all()] == ["C-001", "C-002"]
