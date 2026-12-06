from pathlib import Path

import pytest

from returns_agent.policy.models import Policy, PolicyLoadError, load_policy


def test_policy_loads(policy: Policy) -> None:
    assert policy.categories["electronics"].window_days == 15


def test_missing_policy_file_raises_load_error(tmp_path: Path) -> None:
    with pytest.raises(PolicyLoadError):
        load_policy(tmp_path / "nope.json")
