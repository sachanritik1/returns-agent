from pathlib import Path

import pytest

from returns_agent.models import (
    Order,
    OrderLoadError,
    Policy,
    PolicyLoadError,
    load_order,
    load_policy,
)


def test_valid_order_loads(order_ok: Order) -> None:
    assert order_ok.order_id == "ORD-10482"
    assert len(order_ok.items) == 3


def test_sku_is_normalized(order_ok: Order) -> None:
    # fixture has " el-hp-200 " with spaces and lowercase
    assert order_ok.items[0].sku == "EL-HP-200"


def test_invalid_order_raises_load_error(fixtures_dir: Path) -> None:
    with pytest.raises(OrderLoadError):
        load_order(fixtures_dir / "order_bad.json")


def test_missing_order_file_raises_load_error(tmp_path: Path) -> None:
    with pytest.raises(OrderLoadError):
        load_order(tmp_path / "nope.json")


def test_delivered_order_requires_delivered_at(tmp_path: Path) -> None:
    path = tmp_path / "order.json"
    path.write_text(
        '{"orderId": "O1", "customerId": "C1", "status": "delivered",'
        ' "orderedAt": "2026-09-20T10:00:00+05:30", "items": [{"sku": "A", "name": "x",'
        ' "category": "home", "price": "10", "quantity": 1, "opened": false,'
        ' "clearance": false}]}'
    )
    with pytest.raises(OrderLoadError):
        load_order(path)


def test_policy_loads(policy: Policy) -> None:
    assert policy.categories["electronics"].window_days == 15


def test_policy_default_actions_when_not_specified(policy: Policy) -> None:
    assert policy.categories["apparel"].opened_allowed_actions == ("exchange", "refund")
    assert policy.categories["electronics"].opened_allowed_actions == ("exchange",)


def test_missing_policy_file_raises_load_error(tmp_path: Path) -> None:
    with pytest.raises(PolicyLoadError):
        load_policy(tmp_path / "nope.json")
