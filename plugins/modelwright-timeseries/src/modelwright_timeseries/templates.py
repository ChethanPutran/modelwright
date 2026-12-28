"""The Model Studio template of a forecaster: a static MGIR package, sized from the windows by ``instantiate``."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates import _chain

FORECAST_WINDOW = 24  # the featurize stage's default window_size, so an unsized forecaster fits default windows


def forecaster_templates() -> list[dict[str, Any]]:
    package = _chain(
        "tcn_forecaster",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", FORECAST_WINDOW]}}],
        "y",
        [
            ("seq", "core.tensor.reshape@1", {"shape": [1, FORECAST_WINDOW]}),
            ("tcn1", "pack.temporal.TCNBlock@1", {"in_channels": 1, "out_channels": 32, "kernel_size": 3}),
            (
                "tcn2",
                "pack.temporal.TCNBlock@1",
                {"in_channels": 32, "out_channels": 32, "kernel_size": 3, "dilation": 4},
            ),
            ("last", "core.tensor.select@1", {"dim": -1, "index": -1}),
            ("head", "core.nn.Linear@1", {"in_features": 32, "out_features": 1}),
        ],
        doc=(
            "Window features [B, C*L] (featurize: <column>__t-<k>) reshaped to [B, C, L], two causal TCN blocks "
            "(dilation 1 and 4: 21 steps of receptive field), the last time step and one output per forecast step."
        ),
    )
    return [
        {
            "id": "tcn_forecaster",
            "name": "TCN forecaster",
            "task": "Time-series forecasting",
            "modality": "time_series",
            "task_id": "forecasting",
            "description": "Window features into two causal TCN blocks and a head with one output per forecast step.",
            "rank": 2,
            "package": package,
        },
    ]
