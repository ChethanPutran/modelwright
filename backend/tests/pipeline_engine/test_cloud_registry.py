"""The core without the cloud plugin: its targets are listed with the plugin to install, a run with one is refused by
name, and a deployment made earlier is still a cloud deployment (never a Docker one that delete would forget)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from first_party_plugins import without_plugin_entries

from backend.core.engines.ml.serving.cloud import registry
from backend.core.engines.ml.serving.cloud.base import CloudConfigError
from backend.core.features.deployment.deployments import Deployments
from backend.core.pipeline.engine.stage_catalog import stage_catalog

DEPLOYMENT_ID = "0f9e8d7c-6b5a-4321-9876-543210fedcba"
IDS = {"aws_sagemaker", "azure_ml", "gcp_vertex_ai", "hf_inference_endpoints"}


@pytest.fixture(autouse=True)
def no_plugin() -> Iterator[None]:
    with without_plugin_entries("deployment_target"):
        yield


def test_the_form_lists_the_targets_with_the_plugin_to_install() -> None:
    stage = next(s for s in stage_catalog() if s["id"] == "deployment")
    options = {o["value"]: o for o in stage["fields"][1]["options"]}
    assert all(options[i]["disabled"] and "Clouds plugin" in options[i]["note"] for i in IDS)
    assert not options["local"].get("disabled") and not options["kubernetes"].get("disabled")


def test_a_target_of_the_missing_plugin_is_refused_by_name() -> None:
    assert all(registry.is_cloud_target(i) for i in IDS) and not registry.is_cloud_target("local")
    with pytest.raises(CloudConfigError, match="AWS SageMaker is not available: install or enable the Clouds plugin"):
        registry.get_target("aws_sagemaker")
    with pytest.raises(CloudConfigError, match="Unknown cloud target"):
        registry.get_target("ibm_watson")


class RunStore:
    def __init__(self) -> None:
        self.removed: list[str] = []

    async def deployment_policies(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {}

    async def steps(self, *_: Any, **__: Any) -> list[dict[str, Any]]:
        settings = {"deployment_target": "aws_sagemaker", "cloud_region": "eu-west-1"}
        return [{"job_id": DEPLOYMENT_ID, "status": "completed", "outputs": {}, "settings": settings}]

    async def mark_job_removed(self, job_id: str, project_id: str, kind: str) -> None:
        self.removed.append(job_id)


def test_deleting_an_earlier_cloud_deployment_is_refused_and_it_stays_listed() -> None:
    store = RunStore()
    with pytest.raises(CloudConfigError, match="Clouds plugin"):
        asyncio.run(Deployments(store, None).delete("proj", DEPLOYMENT_ID))  # type: ignore[arg-type]
    assert store.removed == []  # the endpoint still runs, and is billed, at the provider
