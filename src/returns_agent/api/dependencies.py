from typing import Annotated

from fastapi import Header

from returns_agent.api.errors import MissingCustomerIdError


def get_customer_id(x_customer_id: Annotated[str | None, Header()] = None) -> str:
    """Stand-in for real auth: the customer id comes from a header, never from the body or path."""
    if x_customer_id is None:
        raise MissingCustomerIdError()
    return x_customer_id
