"""Time series from components: trend, one seasonality, Gaussian noise and optional regime switches. Rows are
``series_id, t, value``; a run of N rows holds N / length series."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from pydantic import Field

from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext


class ComponentsSettings(KindSettings):
    length: int = Field(
        default=200,
        ge=2,
        le=100_000,
        description="Time steps per series",
        json_schema_extra={"label": "Series length", "type": "number"},
    )
    level: float = Field(default=10.0, ge=-1e9, le=1e9, json_schema_extra={"label": "Level", "type": "number"})
    trend: float = Field(
        default=0.05,
        ge=-1e6,
        le=1e6,
        description="Change per time step",
        json_schema_extra={"label": "Trend", "type": "number", "step": 0.01},
    )
    period: int = Field(
        default=24,
        ge=0,
        le=100_000,
        description="Steps per season; 0 for none",
        json_schema_extra={"label": "Season period", "type": "number"},
    )
    amplitude: float = Field(
        default=2.0, ge=0, le=1e9, json_schema_extra={"label": "Season amplitude", "type": "number", "step": 0.1}
    )
    noise: float = Field(
        default=0.5,
        ge=0,
        le=1e9,
        description="Standard deviation of the noise",
        json_schema_extra={"label": "Noise", "type": "number", "step": 0.1},
    )
    regime_switch_p: float = Field(
        default=0.0,
        ge=0,
        le=0.5,
        description="Chance per step that the level jumps",
        json_schema_extra={"label": "Regime switch probability", "type": "probability", "advanced": True},
    )
    regime_jump: float = Field(
        default=5.0, ge=0, le=1e9, json_schema_extra={"label": "Regime jump size", "type": "number", "advanced": True}
    )
    vary_series: float = Field(
        default=0.2,
        ge=0,
        le=10,
        description="How much level, trend and amplitude differ between series (relative)",
        json_schema_extra={"label": "Variation between series", "type": "number", "step": 0.05, "advanced": True},
    )


def generate_components(s: ComponentsSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    rng = np.random.default_rng(ctx.seed)
    produced = 0
    series = 0
    while produced < rows:
        ctx.checkpoint()
        steps = min(s.length, rows - produced)
        scale = 1 + rng.normal(0, s.vary_series, 3) if s.vary_series else np.ones(3)
        t = np.arange(steps)
        values = s.level * scale[0] + s.trend * scale[1] * t
        if s.period:
            phase = rng.uniform(0, 2 * np.pi)
            values = values + s.amplitude * scale[2] * np.sin(2 * np.pi * t / s.period + phase)
        if s.regime_switch_p:
            jumps = (rng.random(steps) < s.regime_switch_p) * rng.choice([-1.0, 1.0], steps) * s.regime_jump
            values = values + np.cumsum(jumps)
        values = values + rng.normal(0, s.noise, steps)
        for step in range(steps):
            yield GeneratedRecord({"series_id": f"s{series}", "t": step, "value": round(float(values[step]), 6)})
        produced += steps
        series += 1


KINDS = [
    GeneratorKind(
        id="timeseries.components",
        name="Trend, season and noise",
        modality="timeseries",
        description="Series made of a level, a trend, one seasonality, noise and optional regime switches.",
        settings=ComponentsSettings,
        output="table",
        generate=generate_components,
    ),
]
