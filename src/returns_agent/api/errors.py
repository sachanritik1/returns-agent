"""One error shape for the whole API: {"code": ..., "message": ...}."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from returns_agent.orders.repository import OrderNotFoundError
from returns_agent.returns.errors import (
    NotEligibleError,
    ProposalExpiredError,
    ProposalNotFoundError,
    UnknownSkuError,
)

logger = logging.getLogger(__name__)


class ErrorResponse(BaseModel):
    code: str  # machine-readable, e.g. "order_not_found"
    message: str  # human-readable


class MissingCustomerIdError(Exception):
    pass


def register_error_handlers(app: FastAPI) -> None:
    """Turn each exception type into a response in the standard shape."""

    @app.exception_handler(OrderNotFoundError)
    def handle_order_not_found(request: Request, exc: OrderNotFoundError) -> JSONResponse:
        # Same response for a missing order and someone else's order, on purpose.
        error = ErrorResponse(code="order_not_found", message="Order not found")
        return JSONResponse(status_code=404, content=error.model_dump())

    @app.exception_handler(MissingCustomerIdError)
    def handle_missing_customer_id(request: Request, exc: MissingCustomerIdError) -> JSONResponse:
        error = ErrorResponse(code="missing_customer_id", message="X-Customer-Id header is required")
        return JSONResponse(status_code=401, content=error.model_dump())

    @app.exception_handler(ProposalNotFoundError)
    def handle_proposal_not_found(request: Request, exc: ProposalNotFoundError) -> JSONResponse:
        # Same answer for a missing proposal and someone else's proposal.
        error = ErrorResponse(code="proposal_not_found", message="Proposal not found")
        return JSONResponse(status_code=404, content=error.model_dump())

    @app.exception_handler(ProposalExpiredError)
    def handle_proposal_expired(request: Request, exc: ProposalExpiredError) -> JSONResponse:
        error = ErrorResponse(
            code="proposal_expired", message="Proposal has expired, please propose again"
        )
        return JSONResponse(status_code=410, content=error.model_dump())

    @app.exception_handler(NotEligibleError)
    def handle_not_eligible(request: Request, exc: NotEligibleError) -> JSONResponse:
        error = ErrorResponse(code="not_eligible", message=f"Not eligible: {exc}")
        return JSONResponse(status_code=422, content=error.model_dump())

    @app.exception_handler(UnknownSkuError)
    def handle_unknown_sku(request: Request, exc: UnknownSkuError) -> JSONResponse:
        error = ErrorResponse(code="unknown_sku", message=f"Not in this order: {exc}")
        return JSONResponse(status_code=422, content=error.model_dump())

    @app.exception_handler(RequestValidationError)
    def handle_invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 has its own shape; use ours instead.
        problems = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        error = ErrorResponse(code="invalid_request", message=problems)
        return JSONResponse(status_code=422, content=error.model_dump())

    @app.exception_handler(Exception)
    def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Full details go to the log; the caller only gets a generic message.
        logger.error("Unhandled error on %s", request.url.path, exc_info=exc)
        error = ErrorResponse(code="internal_error", message="Something went wrong")
        return JSONResponse(status_code=500, content=error.model_dump())
