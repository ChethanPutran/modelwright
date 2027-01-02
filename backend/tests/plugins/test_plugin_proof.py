"""D29 §7: a made-up file format and a new model, added as a plugin only, are trained, evaluated and deployed."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from ml.test_pipeline_server import _serve

import backend.core.features.plugins as plugins_module
from backend.core.engines.ml.components import COMPONENTS
from backend.core.engines.ml.serving.deploy import build_context
from backend.core.features.plugins.registry import PluginRegistry
from backend.core.features.stages.evaluation import EvaluationHandler
from backend.core.features.stages.training import TrainingHandler
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.platform.config import settings

PLUGIN = Path(__file__).parent / "rings"


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plugin installed the way a user installs a folder plugin, in an otherwise empty platform."""
    shutil.copytree(PLUGIN, tmp_path / "plugins" / "rings")
    registry = PluginRegistry(tmp_path / "plugins", allow_directory=True, entry_point_source=lambda: [])
    registry.startup()
    registry.update("rings", True, None)
    assert registry.get("rings").status == "loaded", registry.get("rings").error
    monkeypatch.setattr(plugins_module, "_registry", registry)
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path / "data")
    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path / "models")
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", str(tmp_path))
    yield
    registry.update("rings", False, None)
    assert "ring_net" not in COMPONENTS


def _write_rings(path: Path, trees: int = 120) -> str:
    """Oaks have even rings, pines alternate wide and narrow, yews are all thin; how many rings differs from tree to
    tree. Three species, which nothing but the file says."""
    lines = ["#rings 1 oak pine yew"]
    for i in range(trees):
        species = ("oak", "pine", "yew")[i % 3]
        rings = 5 + i % 7
        thin = {"oak": [2.0 + (i % 4) * 0.1] * 2, "pine": [1.0, 3.0], "yew": [0.3, 0.3]}[species]
        widths = [thin[r % 2] for r in range(rings)]
        lines.append(f"{species}: {' '.join(map(str, widths))}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def _run(handler: Any, job: Any) -> dict[str, Any]:
    return asyncio.run(handler.execute(job))


def test_a_plugin_alone_is_trained_evaluated_and_deployed(installed: None, tmp_path: Path) -> None:
    data = _write_rings(tmp_path / "trees.rings")

    training = build_job(
        "training",
        {
            "model_type": "components",
            "data_source": "rings_file",
            "preprocess_components": ["standard_widths"],
            "model_component": "ring_net",
            "metric_components": ["accuracy"],
            "num_epochs": 30,
            "batch_size": 16,
            "learning_rate": 0.05,
            "validation_split": 0.2,
            "device": "cpu",
        },
    )
    training.dataset_config.dataset_path = data
    trained = _run(TrainingHandler(), training)
    assert trained["success"] and trained["metrics"]["final_accuracy"] > 0.9

    evaluation = build_job("evaluation", {"criteria": "accuracy >= 0.9"})
    evaluation.config.model_path, evaluation.config.dataset_path = trained["model_path"], data
    evaluated = _run(EvaluationHandler(), evaluation)
    assert evaluated["criteria_passed"], evaluated["summary"]

    context = build_context(trained["model_path"], tmp_path / "context")
    served = _serve(
        context,
        [{"records": [{"widths": [2.0, 2.1, 2.0, 2.1, 2.0]}, {"widths": [1, 3, 1, 3, 1, 3, 1, 3]}], "top_k": 1}],
    )
    [[status, body]] = served["answers"]
    assert status == 200, body
    assert [answer[0]["class"] for answer in body["predictions"]] == ["oak", "pine"]
    assert served["outside"] == []
