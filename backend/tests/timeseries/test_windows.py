"""Time-series windows, the featurize stage and training a graph on the windows (CPU, a few seconds)."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest
from first_party_plugins import registered, use

from backend.core.engines.ml.modalities.data import DataError, load_dataset

use("modelwright-timeseries")
from modelwright_timeseries.windows import make_windows


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-timeseries"):
        yield


def _series(path: Path, rows: int = 200) -> Path:
    t = np.arange(rows)
    pd.DataFrame({"ts": t[::-1], "load": np.sin(t / 5.0) + 0.01 * t}).to_csv(path, index=False)  # rows in reverse time
    return path


def test_windows_predict_the_value_after_the_window(tmp_path: Path) -> None:
    result = make_windows(
        str(_series(tmp_path / "s.csv")), tmp_path / "out", time_column="ts", window_size=4, horizon=2
    )
    frame = pd.read_csv(result["output_path"])
    assert result["stats"]["rows"] == len(frame) == 200 - 4 - 2 + 1
    assert list(frame.columns) == ["load__t-3", "load__t-2", "load__t-1", "load__t-0", "target"]
    ordered = (np.sin(np.arange(200) / 5.0) + 0.01 * np.arange(200))[::-1]  # sorting by ts reverses the rows
    np.testing.assert_allclose(frame.iloc[0, :4].to_numpy(), ordered[:4], atol=1e-5)
    assert frame["target"].iloc[0] == pytest.approx(ordered[5], abs=1e-5)  # window ends at 3, horizon 2


def test_windows_reject_short_or_unreadable_series(tmp_path: Path) -> None:
    short = tmp_path / "short.csv"
    pd.DataFrame({"x": [1.0, 2.0, 3.0]}).to_csv(short, index=False)
    with pytest.raises(DataError, match="need at least"):
        make_windows(str(short), tmp_path / "o", window_size=4)
    with pytest.raises(DataError, match="not found"):
        make_windows(str(tmp_path / "nope.csv"), tmp_path / "o")
    with pytest.raises(DataError, match="Time column 'when'"):
        make_windows(str(_series(tmp_path / "s.csv")), tmp_path / "o", time_column="when")


def test_featurized_windows_train_a_graph_as_regression(tmp_path: Path) -> None:
    from backend.core.engines.model_studio.templates import get_template
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    out = make_windows(str(_series(tmp_path / "s.csv")), tmp_path / "w", time_column="ts", window_size=16)
    _, _, spec = load_dataset(Path(out["output_path"]), "", "auto", [None, 16])
    assert spec.task == "regression" and len(spec.features) == 16
    template = get_template("mlp_regressor")
    assert template is not None
    result = train_graph(
        GraphTrainingParams(
            package=copy.deepcopy(template["package"]),
            dataset_path=out["output_path"],
            output_dir=str(tmp_path / "model"),
            num_epochs=3,
        )
    )
    assert result["task"] == "regression"


@pytest.mark.asyncio
async def test_featurize_handler_writes_windows_and_reports_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.common.job_models import FeaturizeJob
    from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
    from backend.core.features.stages.featurize import FeaturizeHandler
    from backend.core.pipeline.engine.handlers import base_handler
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    monkeypatch.setattr(base_handler.manager, "broadcast_to_all_clients", AsyncMock())
    monkeypatch.setattr(base_handler.manager, "notify_job_update", AsyncMock())
    job = FeaturizeJob(config=FeaturizeConfig(dataset_path=str(_series(tmp_path / "s.csv")), window_size=8))
    result = await FeaturizeHandler().execute(job)
    assert Path(result["output_path"]).is_file() and result["dataset_path"] == result["output_path"]
    assert job.status.value == "completed" and "windows of 8 steps" in result["summary"]

    bad = FeaturizeJob(config=FeaturizeConfig(modality="tabular", dataset_path=str(tmp_path)))  # a folder, not a table
    with pytest.raises(ValueError, match="reads one table file"):
        await FeaturizeHandler().execute(bad)


def test_featurize_is_a_catalog_stage_wired_to_training() -> None:
    from backend.common.enums import NodeType
    from backend.core.pipeline.engine.artifact_resolver import INPUT_FIELDS, NODE_OUTPUTS
    from backend.core.pipeline.engine.job_builder import build_job
    from backend.core.pipeline.engine.stage_catalog import stage_catalog, stage_palette

    stage = next(s for s in stage_catalog() if s["id"] == "featurize")
    modality = next(f for f in stage["fields"] if f["key"] == "modality")
    enabled = {o["value"] for o in modality["options"] if not o.get("disabled")}
    assert {"timeseries", "image", "audio", "video"} <= enabled
    window = next(f for f in stage["fields"] if f["key"] == "window_size")
    assert window["showWhen"] == {"modality": ["timeseries"]}  # each featurizer's fields show for its modality only
    assert any(i["stage"] == "featurize" for g in stage_palette() for i in g["items"])
    assert NODE_OUTPUTS[NodeType.FEATURIZE.value]["data"] == "output_path"
    assert INPUT_FIELDS["featurize"][0][0] == "config.dataset_path"
    job = build_job("featurize", {"window_size": 12, "horizon": 3})
    assert job is not None and job.config.window_size == 12
    with pytest.raises(ValueError, match="invalid settings"):
        build_job("featurize", {"window_size": 1})
