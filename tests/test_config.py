import pytest

from returns_agent.config import DEFAULT_BASE_URL, ConfigError, load_settings

GOOD = {"OPENROUTER_API_KEY": "sk-or-test-123", "OPENROUTER_MODEL": "some/model"}


def test_loads_required_values_and_defaults() -> None:
    settings = load_settings(GOOD)

    assert settings.api_key == "sk-or-test-123"
    assert settings.model == "some/model"
    assert settings.base_url == DEFAULT_BASE_URL


def test_optional_values_can_be_overridden() -> None:
    settings = load_settings({**GOOD, "OPENROUTER_BASE_URL": "http://localhost:9/v1", "OPENROUTER_TIMEOUT_SECONDS": "5"})

    assert settings.base_url == "http://localhost:9/v1"
    assert settings.timeout_seconds == 5.0


def test_missing_values_are_all_named() -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_settings({})

    assert "OPENROUTER_API_KEY" in str(excinfo.value)
    assert "OPENROUTER_MODEL" in str(excinfo.value)


def test_blank_key_counts_as_missing() -> None:
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        load_settings({**GOOD, "OPENROUTER_API_KEY": "   "})


def test_key_is_not_in_repr() -> None:
    settings = load_settings(GOOD)

    assert "sk-or-test-123" not in repr(settings)
    assert "sk-or-test-123" not in str(settings)
