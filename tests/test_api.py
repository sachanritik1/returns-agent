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

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from returns_agent.api import create_app
from returns_agent.models import Policy
from returns_agent.repository import OrderRepository


@pytest.fixture
def client(repo: OrderRepository, policy: Policy) -> TestClient:
    return TestClient(create_app(repo, policy))


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def get_as(client: TestClient, path: str, customer_id: str) -> Response:
    return client.get(path, headers={"X-Customer-Id": customer_id})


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
