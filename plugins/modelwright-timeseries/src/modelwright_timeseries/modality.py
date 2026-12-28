"""The time-series data type: a series becomes a table of windows."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from modelwright_timeseries.windows import make_windows


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for a time series: supervised windows (see `windows.py`)."""
    result = make_windows(
        dataset_path,
        output_dir,
        target_column=config.target_column,
        time_column=config.time_column,
        window_size=config.window_size,
        horizon=config.horizon,
        horizon_steps=config.horizon_steps,
        stride=config.stride,
        report=report,
    )
    st = result["stats"]
    ahead = str(st["horizon"])
    if st["horizon_steps"] > 1:
        ahead = f"{st['horizon_steps']} steps from {st['horizon']}"
    result["summary"] = f"{st['rows']} windows of {st['window_size']} steps, predicting {ahead} ahead"
    return result


TIMESERIES = Modality(name="timeseries", label="Time series", featurize=featurize)
