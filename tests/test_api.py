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
