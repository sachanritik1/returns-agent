from datetime import datetime

from returns_agent.models import EligibilityResult, Order, Policy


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

    Returns one EligibilityResult per item in the order.
    """
    raise NotImplementedError
