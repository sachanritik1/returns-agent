"""Tests for handoff_to_human and HandoffRepository.

Delete the `pytestmark` line below when you start implementing, then make
each test pass one by one.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from returns_agent.handoff import HandoffReason, Role
from returns_agent.handoff_service import handoff_to_human
from returns_agent.handoff_store import HandoffNotFoundError, HandoffRepository
from returns_agent.session import Session

pytestmark = pytest.mark.skip(reason="stage 5: implement the TODOs first")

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
    # assert session.handed_off is False before, True after
    ...


def test_second_handoff_does_not_create_a_second_record(
    session: Session, store: HandoffRepository
) -> None:
    # call handoff_to_human twice; assert len(store.list_all()) == 1
    # and that both calls return the same id (or whatever you decided)
    ...


def test_unknown_handoff_id_raises(store: HandoffRepository) -> None:
    # with pytest.raises(HandoffNotFoundError): store.get("HND-nope")
    ...


def test_list_all_returns_oldest_first(store: HandoffRepository) -> None:
    # make two sessions (different customers), hand both off,
    # assert the customer ids come back in the order they were added
    ...
