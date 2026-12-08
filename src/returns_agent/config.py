"""Settings for the real model, read from environment variables.

Run with `uv run --env-file .env ...` so the values in .env are loaded.
The API key is never written to code, logs or the repo.
"""
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_TIMEOUT_SECONDS = 30.0


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)  # repr=False: the key must not show up in logs or tracebacks
    model: str
    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Read settings from `env` (defaults to os.environ). Fails with every missing name at once."""
    source = os.environ if env is None else env

    def get(name: str) -> str:
        return source.get(name, "").strip()

    api_key = get("OPENROUTER_API_KEY")
    model = get("OPENROUTER_MODEL")
    missing = [name for name, value in (("OPENROUTER_API_KEY", api_key), ("OPENROUTER_MODEL", model)) if not value]
    if missing:
        raise ConfigError(f"missing environment variables: {', '.join(missing)} (see .env.example)")

    return Settings(
        api_key=api_key,
        model=model,
        base_url=get("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL,
        timeout_seconds=float(get("OPENROUTER_TIMEOUT_SECONDS") or DEFAULT_TIMEOUT_SECONDS),
    )
