from pathlib import Path

import pytest

from returns_agent.models import Order, Policy, load_order, load_policy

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
