"""``seed --deploy`` trains, deploys, monitors and rolls out a real model in Docker.

It builds an image and trains twice, so it takes minutes: it runs only with SEED_DEPLOY_TEST=1 and a Docker daemon.
"""

from __future__ import annotations

import asyncio
import os

import docker
import pytest

from backend.seed import runner

LABEL = "llm-platform.deployment"


def _docker_client() -> docker.DockerClient | None:
    if os.environ.get("SEED_DEPLOY_TEST") != "1":
        return None
    try:
        client = docker.from_env()
        client.ping()
    except docker.errors.DockerException:
        return None
    return client


CLIENT = _docker_client()


@pytest.mark.skipif(CLIENT is None, reason="set SEED_DEPLOY_TEST=1 and start Docker to run the deploy seed")
def test_deploy_seeds_a_monitored_model_with_a_finished_rollout() -> None:
    assert CLIENT is not None
    report = asyncio.run(runner.seed_demo(deploy=True))
    ours = {"label": f"{LABEL}={report.deployment_id}"}
    try:
        assert report.deployment_id
        created = report.created
        assert created["runs"] == 2
        assert created["model_versions"] == 6  # 4 from the activity areas, 2 from --deploy
        assert created["predict_requests"] >= 50  # enough for a drift score
        assert created["alert_rules"] > 0
        assert created["rollouts"] == 1
        # The rollout was rolled back, so only the baseline container is left.
        containers = CLIENT.containers.list(all=True, filters=ours)
        assert len(containers) == 1
    finally:
        for container in CLIENT.containers.list(all=True, filters=ours):  # only this test's containers
            container.remove(force=True)
