"""Stage 2: make OrderRepository work, and prove it with tests.

Test data (tests/fixtures/orders.json):
  CUS-221: ORD-2001 (Aug), ORD-2002 (Sep), ORD-2003 (Nov)
  CUS-305: ORD-2004 (Oct), ORD-2005 (Nov)

One example test is written for you. Write the rest yourself:
  - list_recent_orders returns only that customer's orders
  - list_recent_orders is newest first
  - list_recent_orders respects `limit`
  - get_order for someone else's order raises OrderNotFoundError
  - get_order for a missing order raises the SAME error with the SAME message
  - a customer with no orders gets an empty list
"""

import pytest

from returns_agent.orders.repository import OrderNotFoundError, OrderRepository


def test_get_order_returns_own_order(repo: OrderRepository) -> None:
    order = repo.get_order("CUS-221", "ORD-2002")

    assert order.order_id == "ORD-2002"
    assert order.customer_id == "CUS-221"


def test_list_recent_is_newest_first_and_only_own(repo: OrderRepository) -> None:
    ids = [o.order_id for o in repo.list_recent_orders("CUS-221")]

    assert ids == ["ORD-2003", "ORD-2002", "ORD-2001"]


def test_list_recent_never_includes_other_customers(repo: OrderRepository) -> None:
    ids = [o.order_id for o in repo.list_recent_orders("CUS-305")]

    assert ids == ["ORD-2005", "ORD-2004"]


def test_list_recent_limit_returns_only_the_newest(repo: OrderRepository) -> None:
    ids = [o.order_id for o in repo.list_recent_orders("CUS-221", limit=2)]

    assert ids == ["ORD-2003", "ORD-2002"]


def test_list_recent_limit_zero_returns_nothing(repo: OrderRepository) -> None:
    assert repo.list_recent_orders("CUS-221", limit=0) == []


def test_list_recent_unknown_customer_gets_empty_list(repo: OrderRepository) -> None:
    assert repo.list_recent_orders("CUS-not-exist") == []


def test_get_order_of_other_customer_raises(repo: OrderRepository) -> None:
    with pytest.raises(OrderNotFoundError, match="Order not found"):
        repo.get_order("CUS-221", "ORD-2004")  # ORD-2004 belongs to CUS-305


def test_get_order_missing_raises(repo: OrderRepository) -> None:
    with pytest.raises(OrderNotFoundError, match="Order not found"):
        repo.get_order("CUS-221", "ORD-not-exist")


def test_missing_and_foreign_orders_give_identical_error(
    repo: OrderRepository,
) -> None:
    with pytest.raises(OrderNotFoundError) as foreign:
        repo.get_order("CUS-221", "ORD-2004")
    with pytest.raises(OrderNotFoundError) as missing:
        repo.get_order("CUS-221", "ORD-not-exist")

    assert str(foreign.value) == str(missing.value)
