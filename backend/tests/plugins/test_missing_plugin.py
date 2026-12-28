"""What moved to a first-party plugin names that plugin when it is not there (D27 §7)."""

from __future__ import annotations

from pathlib import Path

import pytest
from first_party_plugins import registered, without_plugin_entries

from backend.common.job_models import OptimizationJob
from backend.core.engines.ml.optimization.optimize import normalize_optimization_type
from backend.core.features.stages.optimization import OptimizationHandler
from backend.core.pipeline.engine.stage_catalog import stage_catalog


def _onnx_option() -> dict[str, object]:
    stage = next(s for s in stage_catalog() if s["id"] == "optimization")
    options = next(f for f in stage["fields"] if f["key"] == "optimization_type")["options"]
    [option] = [o for o in options if o["value"] == "onnx"]
    return option


def test_the_form_lists_it_and_says_which_plugin_to_install() -> None:
    with without_plugin_entries("optimization"):
        option = _onnx_option()
        assert option["disabled"] is True
        assert option["note"] == "install or enable the ONNX plugin on the Plugins screen"
        with registered("modelwright-onnx"):
            assert _onnx_option() == {"value": "onnx", "label": option["label"]}


@pytest.mark.asyncio
async def test_a_saved_pipeline_that_uses_it_fails_with_the_plugin_s_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.stages import optimization

    monkeypatch.setattr(optimization, "ensure_known", lambda **_: None)  # as when no installed plugin has it
    job = OptimizationJob(config={"input_model_path": str(tmp_path), "optimization_type": "onnx"})  # type: ignore[arg-type]
    with without_plugin_entries("optimization"), pytest.raises(ValueError, match="enable the ONNX plugin"):
        await OptimizationHandler().execute(job)
    with pytest.raises(ValueError, match="not supported"):
        normalize_optimization_type("no-such-method")
