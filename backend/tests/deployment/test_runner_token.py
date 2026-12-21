"""A deploy-runner token that is not ASCII is refused with a readable message (ISS-0388)."""

import pytest

from backend.core.features.deployment.deployer import DeploymentError, RunnerDeployer


def test_placeholder_token_is_refused_clearly() -> None:
    with pytest.raises(DeploymentError, match="outside ASCII"):
        RunnerDeployer("http://runner:8100", "…")


def test_ascii_token_is_accepted() -> None:
    assert RunnerDeployer("http://runner:8100/", "abc123").url == "http://runner:8100"
