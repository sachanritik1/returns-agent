"""Stage 4: propose a return, then confirm it.

Two steps on purpose: `propose` only checks eligibility and remembers what was
asked for. Nothing is created until `confirm`, and confirm is enforced here in
code, not left to a prompt.

Idempotency: the key is (customer, order, SKUs, action). Confirming the same
proposal twice, or confirming two different proposals for the same items,
gives back the one return that already exists.

Concurrency: one lock covers the check-then-create steps of `confirm`, so two
confirms arriving together cannot both create a return. This only protects a
single process; a database would use a unique constraint on the key instead.
"""

import threading
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from returns_agent.eligibility import check_eligibility
from returns_agent.models import Action, Policy
from returns_agent.repository import OrderRepository


class ProposalNotFoundError(Exception):
    """Unknown proposal, or one that belongs to another customer (same error on purpose)."""


class ProposalExpiredError(Exception):
    pass


class NotEligibleError(Exception):
    def __init__(self, reasons: tuple[str, ...]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class UnknownSkuError(Exception):
    def __init__(self, skus: tuple[str, ...]) -> None:
        super().__init__(", ".join(skus))
        self.skus = skus


class Proposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    proposal_id: str
    customer_id: str
    order_id: str
    skus: tuple[str, ...]
    action: Action
    summary: str
    created_at: datetime
    expires_at: datetime


class ReturnRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    return_id: str
    customer_id: str
    order_id: str
    skus: tuple[str, ...]
    action: Action
    created_at: datetime


ReturnKey = tuple[str, str, tuple[str, ...], str]


class ReturnsService:
    def __init__(
        self,
        orders: OrderRepository,
        policy: Policy,
        clock: Callable[[], datetime],
        proposal_ttl: timedelta = timedelta(minutes=15),
    ) -> None:
        self._orders = orders
        self._policy = policy
        self._clock = clock
        self._proposal_ttl = proposal_ttl
        self._lock = threading.Lock()
        self._proposals: dict[str, Proposal] = {}
        self._returns_by_proposal: dict[str, ReturnRecord] = {}
        self._returns_by_key: dict[ReturnKey, ReturnRecord] = {}

    def propose(
        self,
        customer_id: str,
        order_id: str,
        skus: Sequence[str],
        action: Action,
    ) -> Proposal:
        # Ownership is enforced by the repository (raises OrderNotFoundError).
        order = self._orders.get_order(customer_id, order_id)

        wanted = tuple(sorted({s.strip().upper() for s in skus}))
        in_order = {item.sku for item in order.items}
        unknown = tuple(s for s in wanted if s not in in_order)
        if unknown:
            raise UnknownSkuError(unknown)

        now = self._clock()
        results = {r.sku: r for r in check_eligibility(order, self._policy, now)}
        reasons = tuple(
            f"{sku}: {reason}"
            for sku in wanted
            if not results[sku].eligible
            for reason in results[sku].reasons
        )
        if any(not results[sku].eligible for sku in wanted):
            raise NotEligibleError(reasons)

        proposal = Proposal(
            proposal_id=f"PRP-{uuid4().hex[:8]}",
            customer_id=customer_id,
            order_id=order_id,
            skus=wanted,
            action=action,
            summary=f"{action.capitalize()} {', '.join(wanted)} from order {order_id}",
            created_at=now,
            expires_at=now + self._proposal_ttl,
        )
        with self._lock:
            self._proposals[proposal.proposal_id] = proposal
        return proposal

    def confirm(self, customer_id: str, proposal_id: str) -> ReturnRecord:
        # The whole check-then-create sequence runs under one lock.
        with self._lock:
            proposal = self._proposals.get(proposal_id)
            if proposal is None or proposal.customer_id != customer_id:
                raise ProposalNotFoundError(proposal_id)

            # Retry of an already confirmed proposal: same answer, even if it
            # has expired in the meantime.
            existing = self._returns_by_proposal.get(proposal_id)
            if existing is not None:
                return existing

            now = self._clock()
            if now >= proposal.expires_at:
                raise ProposalExpiredError(proposal_id)

            key: ReturnKey = (
                proposal.customer_id,
                proposal.order_id,
                proposal.skus,
                proposal.action,
            )
            record = self._returns_by_key.get(key)
            if record is None:
                record = ReturnRecord(
                    return_id=f"RET-{uuid4().hex[:8]}",
                    customer_id=proposal.customer_id,
                    order_id=proposal.order_id,
                    skus=proposal.skus,
                    action=proposal.action,
                    created_at=self._clock(),
                )
                self._returns_by_key[key] = record
            self._returns_by_proposal[proposal_id] = record
            return record
