import json
from pathlib import Path

import pytest

from returns_agent.orders.models import Order, load_order
from returns_agent.policy.models import Policy, load_policy
from returns_agent.orders.repository import OrderRepository

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def order_ok() -> Order:
    return load_order(FIXTURES / "order_ok.json")


@pytest.fixture
def policy() -> Policy:
    return load_policy(FIXTURES / "policy.json")


@pytest.fixture
def orders() -> list[Order]:
    """Five orders: three for CUS-221 and two for CUS-305."""
    raw = json.loads((FIXTURES / "orders.json").read_text())
    return [Order.model_validate(o) for o in raw]


@pytest.fixture
def repo(orders: list[Order]) -> OrderRepository:
    return OrderRepository(orders)
