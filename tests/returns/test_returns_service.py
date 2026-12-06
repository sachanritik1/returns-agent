import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from returns_agent.policy.models import Policy
from returns_agent.orders.repository import OrderNotFoundError, OrderRepository
from returns_agent.returns.errors import (
    NotEligibleError,
    ProposalExpiredError,
    ProposalNotFoundError,
    UnknownSkuError,
)
from returns_agent.returns.service import ReturnsService

IST = ZoneInfo("Asia/Kolkata")
# ORD-2001 (CUS-221): one home item HM-LM-112, delivered 2026-08-05, 30 day window.
INSIDE_WINDOW = datetime(2026, 8, 6, 10, 0, tzinfo=IST)
OUTSIDE_WINDOW = datetime(2026, 11, 13, tzinfo=IST)


class FakeClock:
    def __init__(self, now: datetime, delay: float = 0.0) -> None:
        self.now = now
        self.delay = delay

    def __call__(self) -> datetime:
        if self.delay:
            time.sleep(self.delay)  # widens the race window for the lock test
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(INSIDE_WINDOW)


@pytest.fixture
def service(repo: OrderRepository, policy: Policy, clock: FakeClock) -> ReturnsService:
    return ReturnsService(repo, policy, clock)


def test_propose_returns_pending_proposal(service: ReturnsService) -> None:
    proposal = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")

    assert proposal.customer_id == "CUS-221"
    assert proposal.order_id == "ORD-2001"
    assert proposal.skus == ("HM-LM-112",)
    assert proposal.action == "refund"
    assert proposal.expires_at == INSIDE_WINDOW + timedelta(minutes=15)


def test_propose_normalizes_sku(service: ReturnsService) -> None:
    proposal = service.propose("CUS-221", "ORD-2001", [" hm-lm-112 "], "refund")

    assert proposal.skus == ("HM-LM-112",)


def test_propose_ineligible_item_fails_with_reason(
    service: ReturnsService, clock: FakeClock
) -> None:
    clock.now = OUTSIDE_WINDOW

    with pytest.raises(NotEligibleError) as exc_info:
        service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")

    assert "HM-LM-112" in str(exc_info.value)
    assert "window" in str(exc_info.value)


def test_propose_unknown_sku(service: ReturnsService) -> None:
    with pytest.raises(UnknownSkuError):
        service.propose("CUS-221", "ORD-2001", ["NOPE-1"], "refund")


def test_propose_other_customers_order_looks_missing(service: ReturnsService) -> None:
    with pytest.raises(OrderNotFoundError):
        service.propose("CUS-221", "ORD-2004", ["EL-CH-010"], "refund")


def test_confirm_happy_path(service: ReturnsService) -> None:
    proposal = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")

    record = service.confirm("CUS-221", proposal.proposal_id)

    assert record.order_id == "ORD-2001"
    assert record.skus == ("HM-LM-112",)
    assert record.action == "refund"
    assert record.customer_id == "CUS-221"


def test_confirm_twice_returns_same_return(service: ReturnsService) -> None:
    proposal = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")

    first = service.confirm("CUS-221", proposal.proposal_id)
    second = service.confirm("CUS-221", proposal.proposal_id)

    assert first == second


def test_two_proposals_for_same_items_give_one_return(service: ReturnsService) -> None:
    p1 = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")
    p2 = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")
    assert p1.proposal_id != p2.proposal_id

    r1 = service.confirm("CUS-221", p1.proposal_id)
    r2 = service.confirm("CUS-221", p2.proposal_id)

    assert r1.return_id == r2.return_id


def test_different_action_is_a_different_return(service: ReturnsService) -> None:
    refund = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")
    exchange = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "exchange")

    r1 = service.confirm("CUS-221", refund.proposal_id)
    r2 = service.confirm("CUS-221", exchange.proposal_id)

    assert r1.return_id != r2.return_id


def test_confirm_by_other_customer_fails(service: ReturnsService) -> None:
    proposal = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")

    with pytest.raises(ProposalNotFoundError):
        service.confirm("CUS-305", proposal.proposal_id)


def test_confirm_unknown_proposal_fails_the_same_way(service: ReturnsService) -> None:
    with pytest.raises(ProposalNotFoundError):
        service.confirm("CUS-221", "PRP-doesnotexist")


def test_confirm_expired_proposal_fails(service: ReturnsService, clock: FakeClock) -> None:
    proposal = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")
    clock.now = INSIDE_WINDOW + timedelta(minutes=15)  # exactly at expiry counts as expired

    with pytest.raises(ProposalExpiredError):
        service.confirm("CUS-221", proposal.proposal_id)


def test_confirm_just_before_expiry_works(service: ReturnsService, clock: FakeClock) -> None:
    proposal = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")
    clock.now = INSIDE_WINDOW + timedelta(minutes=15) - timedelta(seconds=1)

    service.confirm("CUS-221", proposal.proposal_id)


def test_retry_after_expiry_still_returns_the_same_return(
    service: ReturnsService, clock: FakeClock
) -> None:
    proposal = service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund")
    first = service.confirm("CUS-221", proposal.proposal_id)
    clock.now = INSIDE_WINDOW + timedelta(hours=1)

    again = service.confirm("CUS-221", proposal.proposal_id)

    assert again == first


def test_concurrent_confirms_create_one_return(
    repo: OrderRepository, policy: Policy
) -> None:
    # The slow clock sits inside the locked section, so without the lock
    # several threads would pass the "does it exist yet?" check together.
    slow_clock = FakeClock(INSIDE_WINDOW, delay=0.01)
    service = ReturnsService(repo, policy, slow_clock)
    proposals = [
        service.propose("CUS-221", "ORD-2001", ["HM-LM-112"], "refund") for _ in range(20)
    ]

    with ThreadPoolExecutor(max_workers=20) as pool:
        records = list(
            pool.map(lambda p: service.confirm("CUS-221", p.proposal_id), proposals)
        )

    assert len({r.return_id for r in records}) == 1
