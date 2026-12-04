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

from returns_agent.repository import OrderRepository


def test_get_order_returns_own_order(repo: OrderRepository) -> None:
    order = repo.get_order("CUS-221", "ORD-2002")

    assert order.order_id == "ORD-2002"
    assert order.customer_id == "CUS-221"
