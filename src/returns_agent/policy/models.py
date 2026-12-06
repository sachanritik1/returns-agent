from pathlib import Path

from pydantic import Field, ValidationError

from returns_agent.common import APIModel
from returns_agent.orders.models import Category


class CategoryRules(APIModel):
    window_days: int = Field(gt=0, description="Return window in days for the category")


class Policy(APIModel):
    categories: dict[Category, CategoryRules]


class PolicyLoadError(Exception):
    """Policy could not be loaded or is invalid."""


def load_policy(path: Path) -> Policy:
    try:
        raw = path.read_text()
        return Policy.model_validate_json(raw)
    except (OSError, ValidationError) as e:
        raise PolicyLoadError(f"cannot load policy from {path}") from e
