from fastapi import FastAPI

from returns_agent.models import Policy
from returns_agent.repository import OrderRepository


def create_app(repo: OrderRepository, policy: Policy) -> FastAPI:
    """Build the FastAPI app.

    The repository and policy are passed in (not created here) so tests can
    hand in the fixtures, and later a real database can replace the repo.
    """
    app = FastAPI(title="Returns Agent")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # TODO (stage 3): add these routes inside this function, so they can use
    # `repo` and `policy`:
    #   GET /orders
    #   GET /orders/{order_id}
    #   GET /orders/{order_id}/eligibility
    #
    # Rules (see the doc):
    #   - customer id comes from a request header through a dependency
    #   - response models are explicit pydantic models, not raw dicts
    #   - errors have one consistent shape and sensible status codes

    return app
