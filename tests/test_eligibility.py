"""First task: make these pass by implementing check_eligibility.

Fixture timeline (order_ok.json): delivered 2026-09-24.
  - electronics window 15 days -> last day ~ 2026-10-09
  - apparel / home window 30 days -> last day ~ 2026-10-24
"""

from datetime import datetime, timedelta, timezone

from returns_agent.eligibility import check_eligibility
from returns_agent.models import EligibilityResult, Order, Policy

IST = timezone(timedelta(hours=5, minutes=30))


def by_sku(results: tuple[EligibilityResult, ...]) -> dict[str, EligibilityResult]:
    return {r.sku: r for r in results}


def test_all_items_inside_window(order_ok: Order, policy: Policy) -> None:
    results = check_eligibility(order_ok, policy, datetime(2026, 10, 1, tzinfo=IST))

    assert len(results) == 3
    assert all(r.eligible for r in results)


def test_electronics_window_expired_but_others_still_open(
    order_ok: Order, policy: Policy
) -> None:
    results = by_sku(check_eligibility(order_ok, policy, datetime(2026, 10, 15, tzinfo=IST)))

    assert not results["EL-HP-200"].eligible
    assert results["EL-HP-200"].reasons  # must explain why
    assert results["AP-TS-031"].eligible
    assert results["HM-LM-112"].eligible


def test_all_windows_expired(order_ok: Order, policy: Policy) -> None:
    results = check_eligibility(order_ok, policy, datetime(2026, 11, 15, tzinfo=IST))

    assert all(not r.eligible for r in results)
    assert all(r.reasons for r in results)


def test_order_not_delivered_is_not_eligible(order_ok: Order, policy: Policy) -> None:
    shipped = order_ok.model_copy(update={"status": "shipped", "delivered_at": None})
    results = check_eligibility(shipped, policy, datetime(2026, 10, 1, tzinfo=IST))

    assert len(results) == 3
    assert all(not r.eligible for r in results)
    assert all(r.reasons for r in results)
