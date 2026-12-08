from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from returns_agent.conversation.models import Role
from returns_agent.conversation.session import Session, rejection_key

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 8, 6, 10, 0, tzinfo=IST)


@pytest.fixture
def session() -> Session:
    return Session(session_id="S-1", customer_id="CUS-221")


def test_messages_are_stored_in_order(session: Session) -> None:
    session.add_message(Role.CUSTOMER, "I want to return my lamp", NOW)
    session.add_message(Role.AGENT, "Sure, which order?", NOW)

    assert [m.text for m in session.transcript] == [
        "I want to return my lamp",
        "Sure, which order?",
    ]
    assert [m.role for m in session.transcript] == [Role.CUSTOMER, Role.AGENT]


def test_tool_calls_are_stored_in_order(session: Session) -> None:
    session.add_tool_call(name="GET_CUSTOMER", arguments={"customer_id": "CUS-001"}, ok=True, result={"name": "Ritik"})
    session.add_tool_call(name="GET_ORDER", arguments={"customer_id": "CUS-001", "order_id": "ORD-001"}, ok=False)

    assert [call.name for call in session.tool_calls] == [
           "GET_CUSTOMER",
           "GET_ORDER",
       ]
    assert [call.ok for call in session.tool_calls] == [True, False]
    assert session.tool_calls[0].result == {"name": "Ritik"}


def test_same_request_rejected_twice_counts_up(session: Session) -> None:
    res1 =session.record_rejection(order_id="ORD-001", skus=["P001", "P002"], action="refund")
    res2 = session.record_rejection(order_id="ORD-001", skus=["P001", "P002"], action="refund")
    key = rejection_key(order_id="ORD-001", skus=["P001", "P002"], action="refund")
    assert session.rejection_count[key] == 2
    assert res1 == 1
    assert res2 == 2


def test_different_request_starts_again_at_one(session: Session) -> None:
    res1 = session.record_rejection(order_id="ORD-001", skus=["P001", "P002"], action="refund")
    res2 = session.record_rejection(order_id="ORD-001", skus=["P001", "P002"], action="refund")

    res3 = session.record_rejection(order_id="ORD-001", skus=["P001", "P003"], action="refund")

    key1 = rejection_key(order_id="ORD-001", skus=["P001", "P002"], action="refund")
    key2 = rejection_key(order_id="ORD-001", skus=["P001", "P003"], action="refund")

    
    assert session.rejection_count[key1] == 2
    assert session.rejection_count[key2] == 1
    assert res1 == 1
    assert res2 == 2
    assert res3 == 1


def test_sku_order_and_duplicates_do_not_change_the_key() -> None:
    key1 = rejection_key(order_id="ORD-001", skus=["P001", "P002"], action="refund")
    key2 = rejection_key(order_id="ORD-001", skus=["P002", "P001"], action="refund")
    key3 = rejection_key(order_id="ORD-001", skus=["P002", "P001", "P002"], action="refund")
    assert key1 == key2 == key3


def test_new_sessions_do_not_share_state() -> None:
    session1 = Session(session_id='S-001',customer_id='C-001')
    session2 = Session(session_id='S-002',customer_id='C-002')
    session1.add_message(Role.AGENT, "Sure, which order?", NOW)
    assert len(session2.transcript) == 0


def test_set_pending_proposal_remembers_the_id(session: Session) -> None:
    session.set_pending_proposal("PRP-1")

    assert session.pending_proposal_id == "PRP-1"


def test_clear_pending_proposal_forgets_the_id(session: Session) -> None:
    session.set_pending_proposal("PRP-1")

    session.clear_pending_proposal()

    assert session.pending_proposal_id is None


def test_tool_call_remembers_how_many_messages_came_before() -> None:
    session = Session(session_id="S-1", customer_id="CUS-221")
    session.add_message(Role.CUSTOMER, "hi", NOW)
    session.add_tool_call("get_order", {"order_id": "ORD-2001"}, ok=True)
    session.add_message(Role.AGENT, "here you go", NOW)
    session.add_message(Role.CUSTOMER, "thanks", NOW)
    session.add_tool_call("list_recent_orders", {}, ok=True)

    assert [c.after_messages for c in session.tool_calls] == [1, 3]
