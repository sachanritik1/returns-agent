"""First task: make these pass by implementing check_eligibility.

Fixture timeline (order_ok.json): delivered 2026-09-24.
  - electronics window 15 days -> last day ~ 2026-10-09
  - apparel / home window 30 days -> last day ~ 2026-10-24
"""

from datetime import datetime, timedelta, timezone

import pytest

from returns_agent.policy.eligibility import check_eligibility
from returns_agent.orders.models import Order
from returns_agent.policy.eligibility import EligibilityResult
from returns_agent.policy.models import Policy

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


def test_order_delivered_but_delivered_at_missing_raises(order_ok: Order, policy: Policy) -> None:
    delivered = order_ok.model_copy(update={"status": "delivered", "delivered_at": None})
    try:
        check_eligibility(delivered, policy, datetime(2026, 10, 1, tzinfo=IST))
    except ValueError as e:
        assert str(e) == "delivered orders must have deliveredAt"
    else:
        assert False, "Expected ValueError for missing delivered_at"


def test_item_with_category_not_in_policy(order_ok: Order, policy: Policy) -> None:
    # Add an item with a category not in the policy
    new_item = order_ok.items[0].model_copy(update={"category": "toys", "sku": "TY-001"})
    modified_order = order_ok.model_copy(update={"items": order_ok.items + [new_item]})

    results = by_sku(check_eligibility(modified_order, policy, datetime(2026, 10, 1, tzinfo=IST)))

    assert not results["TY-001"].eligible
    assert results["TY-001"].reasons == ("category toys not in policy",)


def test_item_with_category_not_in_policy_and_window_expired(order_ok: Order, policy: Policy) -> None:
    # Add an item with a category not in the policy and check eligibility after window expired
    new_item = order_ok.items[0].model_copy(update={"category": "toys", "sku": "TY-002"})
    modified_order = order_ok.model_copy(update={"items": order_ok.items + [new_item]})

    results = by_sku(check_eligibility(modified_order, policy, datetime(2026, 11, 15, tzinfo=IST)))

    assert not results["TY-002"].eligible
    assert results["TY-002"].reasons == ("category toys not in policy",)


def test_naive_now_is_rejected(order_ok: Order, policy: Policy) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        check_eligibility(order_ok, policy, datetime(2026, 10, 1))


def test_naive_now_is_rejected_even_when_order_not_delivered(
    order_ok: Order, policy: Policy
) -> None:
    shipped = order_ok.model_copy(update={"status": "shipped", "delivered_at": None})

    with pytest.raises(ValueError, match="timezone-aware"):
        check_eligibility(shipped, policy, datetime(2026, 10, 1))


def test_different_timezone_is_fine(order_ok: Order, policy: Policy) -> None:
    now = datetime(2026, 10, 1, tzinfo=timezone.utc)

    assert all(r.eligible for r in check_eligibility(order_ok, policy, now))


def test_last_instant_of_window_is_still_eligible(
    order_ok: Order, policy: Policy
) -> None:
    # Delivered 2026-09-24 18:40 IST + 15 days (electronics) = 2026-10-09 18:40 IST
    window_end = datetime(2026, 10, 9, 18, 40, tzinfo=IST)
    results = by_sku(check_eligibility(order_ok, policy, window_end))

    assert results["EL-HP-200"].eligible


def test_one_second_after_window_is_not_eligible(
    order_ok: Order, policy: Policy
) -> None:
    just_after = datetime(2026, 10, 9, 18, 40, 1, tzinfo=IST)
    results = by_sku(check_eligibility(order_ok, policy, just_after))

    assert not results["EL-HP-200"].eligible
    assert results["EL-HP-200"].reasons
    assert results["AP-TS-031"].eligible  # 30-day window, still open
