"""The registry accepts a model by its local folder or its object-store copy (ISS-0350)."""

from __future__ import annotations

from typing import Any

import pytest

from backend.core.features.registry.service import ModelRegistry, RegistryRequestError

LOCAL = "/app/var/models/training/abc"
STORED = "s3://bucket/runs/e1/training-1/model_path"
STEP = {
    "execution_id": "e1",
    "node_id": "training-1",
    "outputs": {"model_path": LOCAL},
    "artifacts": {"model_path": STORED},
}


class FakeRuns:
    async def artifact_steps(self, uri: str, project_id: str | None = None) -> list[dict[str, Any]]:
        return [STEP] if uri in (LOCAL, STORED) else []


def _registry() -> ModelRegistry:
    return ModelRegistry(FakeRuns(), None, None)  # type: ignore[arg-type]  # only the run store is read


@pytest.mark.asyncio
@pytest.mark.parametrize("uri", [LOCAL, STORED])
async def test_a_model_written_with_an_object_store_copy_is_found_by_either_path(uri: str) -> None:
    assert (await _registry()._source_step("p", uri))["node_id"] == "training-1"


@pytest.mark.asyncio
async def test_an_unknown_path_is_refused() -> None:
    with pytest.raises(RegistryRequestError, match="not a model written"):
        await _registry()._source_step("p", "/elsewhere")


def test_sizes_and_parameter_counts_use_a_unit_that_keeps_a_digit() -> None:
    from backend.core.features.registry.service import params_label, size_label

    assert params_label(19_586) == "19.6 k params" and params_label(11_200_000) == "11.2 M params"
    assert params_label(512) == "512 params"
    assert size_label(84_300) == "84.3 KB" and size_label(12_400_000) == "12.4 MB"
