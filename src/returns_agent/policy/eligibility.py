from dataclasses import dataclass
from datetime import datetime, timedelta

from returns_agent.orders.models import Order
from returns_agent.policy.models import Policy


@dataclass(frozen=True)
class EligibilityResult:
    sku: str
    eligible: bool
    reasons: tuple[str, ...]



def check_eligibility(
    order: Order, policy: Policy, now: datetime
) -> tuple[EligibilityResult, ...]:
    """Decide, per item, whether it can be returned or exchanged right now.

    Plain code, no LLM: the agent will call this as a tool, but the decision
    must be deterministic and testable.

    Rules to implement:
      1. Only delivered orders can be returned.
      2. The window starts at `delivered_at`, and its length comes from the
         item's category in the policy.
      3. Every ineligible item gets at least one human-readable reason.

    `now` must be timezone-aware (ValueError otherwise). The window is
    inclusive: at exactly `delivered_at + window_days` the item is still
    eligible, and one instant later it is not.

    Returns one EligibilityResult per item in the order.
    """
    if now.tzinfo is None:
        raise ValueError("`now` must be timezone-aware")

    if order.status != "delivered":
        return tuple(
            EligibilityResult(
                sku=item.sku,
                eligible=False,
                reasons=("order not delivered",),
            )
            for item in order.items
        )

    if order.delivered_at is None:
        raise ValueError("delivered orders must have deliveredAt")

    eligibility_results: list[EligibilityResult] = []

    for item in order.items:
        category = item.category
        if category not in policy.categories:
            eligibility_results.append(
                EligibilityResult(
                    sku=item.sku,
                    eligible=False,
                    reasons=(f"category {category} not in policy",),
                ),
            )
            continue

        rules = policy.categories[category]

        window_end = order.delivered_at + timedelta(days=rules.window_days)
        if now > window_end:
            eligibility_results.append(
                EligibilityResult(
                    sku=item.sku,
                    eligible=False,
                    reasons=(
                        f"return window expired (delivered at {order.delivered_at}, "
                        f"window ends at {window_end})",
                    ),
                )
            )
        else:
            eligibility_results.append(
                EligibilityResult(
                    sku=item.sku,
                    eligible=True,
                    reasons=(),
                )
            )

    return tuple(eligibility_results)
