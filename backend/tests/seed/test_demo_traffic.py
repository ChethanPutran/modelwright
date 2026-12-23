"""The deploy seed's demo traffic goes the way Try it goes, and a seed whose requests all fail says so (ISS-0353)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from backend.core.features.deployment.deployments import DeploymentRequestError
from backend.seed import deployment
from backend.seed.runs import SeedRunError


class FakeDeployments:
    """Answers ``try_request`` from a script: a status code, or an exception to raise."""

    def __init__(self, answers: list[int | Exception]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str, str | None, dict[str, Any]]] = []

    async def try_request(
        self, project_id: str, deployment_id: str, route: str | None, body: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls.append((project_id, deployment_id, route, body))
        answer = self.answers[(len(self.calls) - 1) % len(self.answers)]
        if isinstance(answer, Exception):
            raise answer
        return {"status_code": answer, "elapsed_ms": 1.0, "body": {}}


def _dataset(root: Path) -> Path:
    for label in ("circle", "square"):
        (root / label).mkdir(parents=True)
        (root / label / "0.png").write_bytes(label.encode())
    return root


def test_demo_traffic_goes_through_the_deployment_service(tmp_path: Path) -> None:
    fake = FakeDeployments([200, 200, 500, DeploymentRequestError("The model server did not answer")])
    sent = asyncio.run(deployment._send_traffic(fake, "p1", "dep1", str(_dataset(tmp_path))))  # type: ignore[arg-type]
    n = deployment.TRAFFIC_REQUESTS  # two of every four answers succeed
    assert len(fake.calls) == n and sent == 2 * (n // 4) + min(n % 4, 2)
    project, dep, route, body = fake.calls[0]
    assert (project, dep, route) == ("p1", "dep1", "/predict") and len(body["images"]) == 1


def test_a_seed_whose_demo_requests_all_fail_stops(tmp_path: Path) -> None:
    fake = FakeDeployments([DeploymentRequestError("Connection refused")])
    with pytest.raises(SeedRunError, match=r"None of the \d+ demo requests to deployment dep1 succeeded"):
        asyncio.run(deployment._send_traffic(fake, "p1", "dep1", str(_dataset(tmp_path))))  # type: ignore[arg-type]
