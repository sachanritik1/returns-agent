"""First task: make these pass by implementing check_eligibility.

Fixture timeline (order_ok.json): delivered 2026-09-24.
  - electronics window 15 days -> last day ~ 2026-10-09
  - apparel / home window 30 days -> last day ~ 2026-10-24
The headphones are opened (electronics: exchange only), the t-shirt is
clearance, the lamp is plain.
"""

from datetime import datetime, timedelta, timezone

from returns_agent.eligibility import check_eligibility
from returns_agent.models import EligibilityResult, Order, Policy

IST = timezone(timedelta(hours=5, minutes=30))


def by_sku(results: tuple[EligibilityResult, ...]) -> dict[str, EligibilityResult]:
    return {r.sku: r for r in results}


def test_inside_window(order_ok: Order, policy: Policy) -> None:
    results = by_sku(check_eligibility(order_ok, policy, datetime(2026, 10, 1, tzinfo=IST)))

    headphones = results["EL-HP-200"]
    assert headphones.eligible
    assert headphones.allowed_actions == ("exchange",)  # opened electronics

    lamp = results["HM-LM-112"]
    assert lamp.eligible
    assert lamp.allowed_actions == ("exchange", "refund")


def test_clearance_item_is_not_returnable(order_ok: Order, policy: Policy) -> None:
    results = by_sku(check_eligibility(order_ok, policy, datetime(2026, 10, 1, tzinfo=IST)))

    tshirt = results["AP-TS-031"]
    assert not tshirt.eligible
    assert tshirt.allowed_actions == ()
    assert tshirt.reasons  # must explain why


def test_electronics_window_expired_but_home_still_open(
    order_ok: Order, policy: Policy
) -> None:
    results = by_sku(check_eligibility(order_ok, policy, datetime(2026, 10, 15, tzinfo=IST)))

    assert not results["EL-HP-200"].eligible
    assert results["EL-HP-200"].reasons
    assert results["HM-LM-112"].eligible


def test_order_not_delivered_is_not_eligible(order_ok: Order, policy: Policy) -> None:
    shipped = order_ok.model_copy(update={"status": "shipped", "delivered_at": None})
    results = check_eligibility(shipped, policy, datetime(2026, 10, 1, tzinfo=IST))

    assert len(results) == 3
    assert all(not r.eligible for r in results)
