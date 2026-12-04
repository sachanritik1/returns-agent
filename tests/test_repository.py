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

from returns_agent.repository import OrderRepository, OrderNotFoundError
import pytest


def test_get_order_returns_own_order(repo: OrderRepository) -> None:
    order = repo.get_order("CUS-221", "ORD-2002")

    assert order.order_id == "ORD-2002"
    assert order.customer_id == "CUS-221"


def test_list_recent_orders_returns_own_orders(repo: OrderRepository) -> None:
    orders = repo.list_recent_orders("CUS-221", 5)

    for order in orders:
        assert order.customer_id == 'CUS-221'
        assert order.order_id != 'ORD-2004'
        assert order.customer_id != 'CUS-305'

def test_list_recent_orders_are_newest_first(repo: OrderRepository) -> None:
    orders = repo.list_recent_orders("CUS-221", 5)
    n = len(orders)
    for i in range(1, n):
        assert orders[i-1].ordered_at >= orders[i].ordered_at

def test_list_recent_orders_returns_respects_limit(repo: OrderRepository) -> None:
    orders = repo.list_recent_orders("CUS-221", 5)
    assert len(orders) <= 5


def test_get_order_raises_order_not_found_error_for_someone_elses_order_and_order_not_found(repo: OrderRepository) -> None:
    with pytest.raises(OrderNotFoundError, match="Order not found"):
        repo.get_order("CUS-221", "ORD-2004")
    with pytest.raises(OrderNotFoundError, match="Order not found"):
        repo.get_order("CUS-221", "ORD-not-exist")

def test_list_recent_orders_returns_customer_with_no_orders_empty_list(repo: OrderRepository) -> None:
    orders = repo.list_recent_orders("CUS-not-exist", 5)
    assert len(orders) == 0
    