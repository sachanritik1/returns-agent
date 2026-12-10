"""Fixtures shared by all challenge tests: the same orders and policy as tests/fixtures."""

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # makes `from _support.fakes import ...` work in every test

from returns_agent.agent.scenarios import INSIDE_WINDOW
from returns_agent.handoff.repository import HandoffRepository
from returns_agent.orders.models import Order
from returns_agent.orders.repository import OrderRepository
from returns_agent.policy.models import Policy, load_policy
from returns_agent.returns.service import ReturnsService

FIXTURES = ROOT.parent / "tests" / "fixtures"


@dataclass
class Clock:
    """A clock the test can move: `clock.advance(minutes=20)`."""

    now: datetime = INSIDE_WINDOW

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now = self.now + timedelta(**delta)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def repo() -> OrderRepository:
    raw = json.loads((FIXTURES / "orders.json").read_text())
    return OrderRepository(Order.model_validate(o) for o in raw)


@pytest.fixture
def policy() -> Policy:
    return load_policy(FIXTURES / "policy.json")


@pytest.fixture
def service(repo: OrderRepository, policy: Policy, clock: Clock) -> ReturnsService:
    return ReturnsService(repo, policy, clock)


@pytest.fixture
def handoffs() -> HandoffRepository:
    return HandoffRepository()
