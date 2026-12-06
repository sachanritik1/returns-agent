from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from returns_agent.handoff import HandoffReason, Role
from returns_agent.repository import OrderNotFoundError
from returns_agent.returns import NotEligibleError
from returns_agent.session import Session
from returns_agent.triggers import (
    MAX_REJECTIONS,
    check_handoff,
    is_unexpected_error,
    should_handoff_for_rejections,
    build_handoff_record
)

NOW = datetime(2026, 8, 6, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


@pytest.fixture
def session() -> Session:
    return Session(session_id="S-1", customer_id="CUS-221")


def reject(session: Session, times: int, skus: tuple[str, ...] = ("HM-LM-112",)) -> None:
    for _ in range(times):
        session.record_rejection("ORD-2001", skus, "refund")


def test_rejection_threshold() -> None:
    assert should_handoff_for_rejections(MAX_REJECTIONS - 1) is False
    assert should_handoff_for_rejections(MAX_REJECTIONS) is True


def test_expected_errors_are_not_unexpected() -> None:
    assert is_unexpected_error(OrderNotFoundError("x")) is False
    assert is_unexpected_error(NotEligibleError(("window",))) is False


def test_other_errors_are_unexpected() -> None:
    assert is_unexpected_error(RuntimeError("boom")) is True


def test_no_trigger_for_a_normal_conversation(session: Session) -> None:
    session.add_message(Role.CUSTOMER, "I want to return my lamp", NOW)

    assert check_handoff(session) is None


def test_empty_session_has_no_trigger(session: Session) -> None:
    assert check_handoff(session) is None


def test_customer_asks_for_a_person(session: Session) -> None:
    session.add_message(Role.CUSTOMER, "Please connect me to a human", NOW)

    assert check_handoff(session) == HandoffReason.CUSTOMER_REQUESTED


def test_only_the_last_customer_message_counts(session: Session) -> None:
    session.add_message(Role.CUSTOMER, "get me a real person", NOW)
    session.add_message(Role.AGENT, "Sure, one moment", NOW)
    session.add_message(Role.CUSTOMER, "never mind, return my lamp", NOW)

    assert check_handoff(session) is None


def test_agent_messages_are_ignored(session: Session) -> None:
    session.add_message(Role.AGENT, "I can connect you to a human if you like", NOW)

    assert check_handoff(session) is None


def test_unexpected_error_triggers_handoff(session: Session) -> None:
    assert check_handoff(session, RuntimeError("boom")) == HandoffReason.UNEXPECTED_FAILURE


def test_expected_error_alone_does_not_trigger(session: Session) -> None:
    assert check_handoff(session, NotEligibleError(("window",))) is None


def test_repeated_rejection_of_same_request_triggers(session: Session) -> None:
    reject(session, MAX_REJECTIONS)

    assert check_handoff(session) == HandoffReason.REJECTED_N_TIMES


def test_rejections_of_different_requests_do_not_add_up(session: Session) -> None:
    reject(session, MAX_REJECTIONS - 1, skus=("A",))
    reject(session, MAX_REJECTIONS - 1, skus=("B",))

    assert check_handoff(session) is None


def test_explicit_request_wins_over_other_reasons(session: Session) -> None:
    session.add_message(Role.CUSTOMER, "I want a human", NOW)
    reject(session, MAX_REJECTIONS)

    assert check_handoff(session, RuntimeError("boom")) == HandoffReason.CUSTOMER_REQUESTED


def test_build_handoff_record_records_the_sessions_customer_id(session: Session) -> None:
    reject(session, MAX_REJECTIONS)
    reject(session, MAX_REJECTIONS)
    reject(session, MAX_REJECTIONS)
    handoff = build_handoff_record(session=session, created_at=datetime.now(tz=timezone.utc), order_id='ORD-2001', reason=HandoffReason.REJECTED_N_TIMES)
    assert handoff.customer_id == "CUS-221"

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
