"""Stage 3: the FastAPI layer.

Before running these, install the dependencies once (from the repo folder):
    uv add fastapi "uvicorn[standard]"
    uv add --dev httpx

One example test is written for you (it checks the app starts). Write the rest:
  - GET /orders returns only the caller's orders, newest first
  - GET /orders/{id} returns an own order
  - GET /orders/{id} for someone else's order and for a missing order give the
    same status code and the same body
  - a request with no customer header is rejected
  - GET /orders/{id}/eligibility returns one result per item
  - error responses all have the same shape

To send the customer header in a test:
    client.get("/orders", headers={"X-Customer-Id": "CUS-221"})
"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from returns_agent.api import create_app
from returns_agent.orders.models import Order
from returns_agent.policy.models import Policy
from returns_agent.orders.repository import OrderRepository


@pytest.fixture
def client(repo: OrderRepository, policy: Policy) -> TestClient:
    return TestClient(create_app(repo, policy))


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def get_as(client: TestClient, path: str, customer_id: str) -> Response:
    response: Response = client.get(path, headers={"X-Customer-Id": customer_id})
    return response


def test_get_order_not_found(client: TestClient) -> None:
    response = get_as(client, "/orders/ORD-9999", "CUS-221")

    assert response.status_code == 404
    assert response.json() == {"code": "order_not_found", "message": "Order not found"}


def test_get_order_of_other_customer_looks_like_not_found(client: TestClient) -> None:
    missing = get_as(client, "/orders/ORD-9999", "CUS-221")
    foreign = get_as(client, "/orders/ORD-2004", "CUS-221")  # belongs to CUS-305

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json()


def test_get_own_order_has_no_customer_id(client: TestClient) -> None:
    response = get_as(client, "/orders/ORD-2001", "CUS-221")

    assert response.status_code == 200
    body = response.json()
    assert body["order_id"] == "ORD-2001"
    assert "customer_id" not in body
    assert "CUS-221" not in response.text

def test_missing_customer_id_header_returns_401(client: TestClient)->None:
    response = client.get("/orders/ORD-2001/eligibility")
    assert response.status_code == 401
    assert response.json()['code'] == "missing_customer_id"

def test_list_orders_returns_only_callers_orders(client: TestClient) -> None:
    response = get_as(client, "/orders", "CUS-305")

    assert response.status_code == 200
    ids = [o["order_id"] for o in response.json()]
    assert set(ids) == {"ORD-2004", "ORD-2005"}   


IST = ZoneInfo("Asia/Kolkata")


def client_at(repo: OrderRepository, policy: Policy, now: datetime) -> TestClient:
    """A client whose clock is frozen at `now`."""
    return TestClient(create_app(repo, policy, clock=lambda: now))


def test_eligibility_inside_window(repo: OrderRepository, policy: Policy) -> None:
    # ORD-2001: one home item, delivered 2026-08-05, 30 day window
    client = client_at(repo, policy, datetime(2026, 8, 6, tzinfo=IST))

    response = get_as(client, "/orders/ORD-2001/eligibility", "CUS-221")

    assert response.status_code == 200
    results = response.json()
    assert [r["sku"] for r in results] == ["HM-LM-112"]
    assert results[0]["eligible"] is True


def test_eligibility_outside_window(repo: OrderRepository, policy: Policy) -> None:
    client = client_at(repo, policy, datetime(2026, 11, 13, tzinfo=IST))

    response = get_as(client, "/orders/ORD-2001/eligibility", "CUS-221")

    assert response.status_code == 200
    results = response.json()
    assert [r["sku"] for r in results] == ["HM-LM-112"]
    assert results[0]["eligible"] is False
    assert results[0]["reasons"] != []


class BrokenRepository(OrderRepository):
    def get_order(self, customer_id: str, order_id: str) -> Order:
        raise RuntimeError("database password is hunter2")


def test_unexpected_error_has_same_shape_and_leaks_nothing(policy: Policy) -> None:
    app = create_app(BrokenRepository([]), policy)
    # By default TestClient re-raises server errors; we want to see the response.
    client = TestClient(app, raise_server_exceptions=False)

    response = get_as(client, "/orders/ORD-2001", "CUS-221")

    assert response.status_code == 500
    assert response.json() == {"code": "internal_error", "message": "Something went wrong"}
    assert "hunter2" not in response.text


class MutableClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def post_as(client: TestClient, path: str, customer_id: str, body: dict[str, object]) -> Response:
    response: Response = client.post(path, json=body, headers={"X-Customer-Id": customer_id})
    return response


PROPOSE_BODY: dict[str, object] = {"order_id": "ORD-2001", "skus": ["HM-LM-112"], "action": "refund"}


@pytest.fixture
def clock() -> MutableClock:
    return MutableClock(datetime(2026, 8, 6, tzinfo=IST))


@pytest.fixture
def returns_client(repo: OrderRepository, policy: Policy, clock: MutableClock) -> TestClient:
    return TestClient(create_app(repo, policy, clock=clock))


def test_propose_then_confirm(returns_client: TestClient) -> None:
    proposed = post_as(returns_client, "/returns/propose", "CUS-221", PROPOSE_BODY)
    assert proposed.status_code == 200
    proposal_id = proposed.json()["proposal_id"]

    confirmed = post_as(returns_client, "/returns/confirm", "CUS-221", {"proposal_id": proposal_id})

    assert confirmed.status_code == 200
    body = confirmed.json()
    assert body["order_id"] == "ORD-2001"
    assert body["skus"] == ["HM-LM-112"]
    assert body["action"] == "refund"
    assert "customer_id" not in body


def test_confirm_twice_gives_same_return(returns_client: TestClient) -> None:
    proposal_id = post_as(returns_client, "/returns/propose", "CUS-221", PROPOSE_BODY).json()["proposal_id"]

    first = post_as(returns_client, "/returns/confirm", "CUS-221", {"proposal_id": proposal_id})
    second = post_as(returns_client, "/returns/confirm", "CUS-221", {"proposal_id": proposal_id})

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()


def test_propose_ineligible_item(returns_client: TestClient, clock: MutableClock) -> None:
    clock.now = datetime(2026, 11, 13, tzinfo=IST)

    response = post_as(returns_client, "/returns/propose", "CUS-221", PROPOSE_BODY)

    assert response.status_code == 422
    assert response.json()["code"] == "not_eligible"
    assert "HM-LM-112" in response.json()["message"]


def test_confirm_other_customers_proposal_looks_missing(returns_client: TestClient) -> None:
    proposal_id = post_as(returns_client, "/returns/propose", "CUS-221", PROPOSE_BODY).json()["proposal_id"]

    foreign = post_as(returns_client, "/returns/confirm", "CUS-305", {"proposal_id": proposal_id})
    missing = post_as(returns_client, "/returns/confirm", "CUS-305", {"proposal_id": "PRP-nope"})

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json()


def test_confirm_expired_proposal(returns_client: TestClient, clock: MutableClock) -> None:
    proposal_id = post_as(returns_client, "/returns/propose", "CUS-221", PROPOSE_BODY).json()["proposal_id"]
    clock.now = clock.now + timedelta(minutes=16)

    response = post_as(returns_client, "/returns/confirm", "CUS-221", {"proposal_id": proposal_id})

    assert response.status_code == 410
    assert response.json()["code"] == "proposal_expired"


def test_propose_requires_at_least_one_sku(returns_client: TestClient) -> None:
    response = post_as(
        returns_client, "/returns/propose", "CUS-221", {**PROPOSE_BODY, "skus": []}
    )

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"
    assert "skus" in response.json()["message"]


def test_propose_without_header_is_401(returns_client: TestClient) -> None:
    response = returns_client.post("/returns/propose", json=PROPOSE_BODY)

    assert response.status_code == 401
    assert response.json()["code"] == "missing_customer_id"
