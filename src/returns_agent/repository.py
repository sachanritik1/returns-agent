from collections.abc import Iterable

from returns_agent.models import Order


class OrderNotFoundError(Exception):
    """Raised when an order is not found for this customer.

    Use the same error and the same message whether the order does not exist
    or belongs to someone else, so existence is never leaked.
    """


class OrderRepository:
    """In-memory store of orders. A customer can only ever see their own."""

    def __init__(self, orders: Iterable[Order]) -> None:
        # TODO: decide how to store the orders so both methods below are easy
        # and fast to write (a list? a dict keyed by order_id? both?).
        self._orders_by_id: dict[str, Order] = {}
        for order in orders:
            self._orders_by_id[order.order_id] = order

    def list_recent_orders(self, customer_id: str, limit: int = 5) -> list[Order]:
        """Return this customer's orders, newest `ordered_at` first.

        Never returns another customer's orders. At most `limit` orders.
        """
        if limit <= 0:
            return []
        result: list[Order] = []
        orders = list(self._orders_by_id.values())
        orders.sort(key=lambda o: o.ordered_at, reverse=True)
        for order in orders:
            if order.customer_id == customer_id:
                result.append(order)
                if len(result) == limit:
                    break

        return result

    def get_order(self, customer_id: str, order_id: str) -> Order:
        """Return one order, only if it belongs to `customer_id`.

        Raises OrderNotFoundError otherwise (see the class docstring).
        """

        order = self._orders_by_id.get(order_id)
        if order is None or order.customer_id != customer_id:
            raise OrderNotFoundError("Order not found")
        return order
        
