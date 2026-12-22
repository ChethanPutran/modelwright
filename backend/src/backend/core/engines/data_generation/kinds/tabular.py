"""Table generators: scikit-learn's classification and regression problems (known ground truth) and a table built from
a column schema (a distribution per column). Every value comes from ``numpy.random.default_rng(seed)`` or sklearn's
``random_state=seed``, so the same settings, seed and row count give the same rows."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.core.engines.data_generation.config import MAX_TABLE_CELLS
from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError

CHECK_EVERY = 1_000  # rows between pause/stop checks while records are yielded


def _cells_ok(rows: int, columns: int) -> None:
    if rows * columns > MAX_TABLE_CELLS:
        raise GeneratorError(
            f"{rows:,} rows x {columns} columns is more than {MAX_TABLE_CELLS:,} cells; generate fewer rows per run"
        )


def _yield_rows(
    matrix: np.ndarray, names: list[str], extra: dict[str, np.ndarray], ctx: GenerationContext
) -> Iterator[GeneratedRecord]:
    for index in range(matrix.shape[0]):
        if index % CHECK_EVERY == 0:
            ctx.checkpoint()
        fields: dict[str, Any] = {name: round(float(matrix[index, j]), 6) for j, name in enumerate(names)}
        for name, values in extra.items():
            value = values[index]
            fields[name] = value.item() if hasattr(value, "item") else value
        yield GeneratedRecord(fields)


class ClassificationSettings(KindSettings):
    n_features: int = Field(default=8, ge=1, le=100, json_schema_extra={"label": "Features", "type": "number"})
    n_informative: int = Field(
        default=4,
        ge=1,
        le=100,
        description="Features that carry the label",
        json_schema_extra={"label": "Informative features", "type": "number"},
    )
    n_redundant: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Linear mixes of the informative ones",
        json_schema_extra={"label": "Redundant features", "type": "number", "advanced": True},
    )
    n_classes: int = Field(default=2, ge=2, le=50, json_schema_extra={"label": "Classes", "type": "number"})
    class_sep: float = Field(
        default=1.0,
        ge=0.01,
        le=10,
        description="Larger is easier to separate",
        json_schema_extra={"label": "Class separation", "type": "number", "step": 0.1},
    )
    flip_y: float = Field(
        default=0.01,
        ge=0,
        le=0.5,
        description="Share of labels assigned at random (label noise)",
        json_schema_extra={"label": "Label noise", "type": "probability", "advanced": True},
    )
    label_column: str = Field(
        default="label", min_length=1, json_schema_extra={"label": "Label column", "type": "text"}
    )
    feature_prefix: str = Field(
        default="f", json_schema_extra={"label": "Feature name prefix", "type": "text", "advanced": True}
    )

    @model_validator(mode="after")
    def _features_fit(self) -> ClassificationSettings:
        if self.n_informative + self.n_redundant > self.n_features:
            raise ValueError("informative plus redundant features cannot exceed the number of features")
        if self.n_classes > 2**self.n_informative:
            raise ValueError("too many classes for so few informative features (classes <= 2^informative)")
        return self


def generate_classification(s: ClassificationSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    from sklearn.datasets import make_classification

    _cells_ok(rows, s.n_features + 1)
    ctx.checkpoint()
    x, y = make_classification(
        n_samples=rows,
        n_features=s.n_features,
        n_informative=s.n_informative,
        n_redundant=s.n_redundant,
        n_classes=s.n_classes,
        class_sep=s.class_sep,
        flip_y=s.flip_y,
        random_state=ctx.seed,
    )
    names = [f"{s.feature_prefix}{j}" for j in range(s.n_features)]
    yield from _yield_rows(x, names, {s.label_column: y.astype(int)}, ctx)


class RegressionSettings(KindSettings):
    n_features: int = Field(default=8, ge=1, le=100, json_schema_extra={"label": "Features", "type": "number"})
    n_informative: int = Field(
        default=4,
        ge=1,
        le=100,
        description="Features the target depends on",
        json_schema_extra={"label": "Informative features", "type": "number"},
    )
    noise: float = Field(
        default=1.0,
        ge=0,
        le=1000,
        description="Standard deviation of the noise added to the target",
        json_schema_extra={"label": "Noise", "type": "number", "step": 0.1},
    )
    target_column: str = Field(
        default="target", min_length=1, json_schema_extra={"label": "Target column", "type": "text"}
    )
    feature_prefix: str = Field(
        default="f", json_schema_extra={"label": "Feature name prefix", "type": "text", "advanced": True}
    )

    @model_validator(mode="after")
    def _features_fit(self) -> RegressionSettings:
        if self.n_informative > self.n_features:
            raise ValueError("informative features cannot exceed the number of features")
        return self


def generate_regression(s: RegressionSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    from sklearn.datasets import make_regression

    _cells_ok(rows, s.n_features + 1)
    ctx.checkpoint()
    x, y = make_regression(
        n_samples=rows, n_features=s.n_features, n_informative=s.n_informative, noise=s.noise, random_state=ctx.seed
    )
    names = [f"{s.feature_prefix}{j}" for j in range(s.n_features)]
    yield from _yield_rows(x, names, {s.target_column: np.round(y, 6)}, ctx)


Distribution = Literal["normal", "uniform", "integer", "category", "boolean"]
DISTRIBUTION_OPTIONS: list[Any] = [
    {"value": "normal", "label": "Normal (mean, std)"},
    {"value": "uniform", "label": "Uniform (low, high)"},
    {"value": "integer", "label": "Integer (low, high)"},
    {"value": "category", "label": "Category (values)"},
    {"value": "boolean", "label": "Boolean (p of true)"},
]
COLUMN_FIELDS: list[Any] = [
    {"key": "name", "label": "Column", "type": "text"},
    {
        "key": "distribution",
        "label": "Distribution",
        "type": "select",
        "options": DISTRIBUTION_OPTIONS,
        "default": "normal",
    },
    {"key": "a", "label": "Mean / low / p", "type": "number", "default": 0},
    {"key": "b", "label": "Std / high", "type": "number", "default": 1},
    {"key": "values", "label": "Values", "type": "tags"},
]


class ColumnSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    distribution: Distribution = "normal"
    a: float = 0.0
    b: float = 1.0
    values: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _parameters_fit(self) -> ColumnSpec:
        if self.distribution == "normal" and self.b < 0:
            raise ValueError(f"column {self.name}: the standard deviation cannot be negative")
        if self.distribution in ("uniform", "integer") and self.b < self.a:
            raise ValueError(f"column {self.name}: high must be at least low")
        if self.distribution == "category" and not self.values:
            raise ValueError(f"column {self.name}: a category column needs values")
        if self.distribution == "boolean" and not 0 <= self.a <= 1:
            raise ValueError(f"column {self.name}: p must be between 0 and 1")
        return self


DEFAULT_COLUMNS = [
    {"name": "age", "distribution": "integer", "a": 18, "b": 80, "values": []},
    {"name": "income", "distribution": "normal", "a": 50000, "b": 15000, "values": []},
    {"name": "plan", "distribution": "category", "a": 0, "b": 1, "values": ["basic", "pro", "team"]},
    {"name": "churned", "distribution": "boolean", "a": 0.2, "b": 1, "values": []},
]


class SchemaSettings(KindSettings):
    columns: list[ColumnSpec] = Field(
        default_factory=lambda: [ColumnSpec.model_validate(c) for c in DEFAULT_COLUMNS],
        min_length=1,
        max_length=100,
        description="One row per column; values are independent of each other",
        json_schema_extra={"label": "Columns", "type": "rows", "item_fields": COLUMN_FIELDS},
    )

    @model_validator(mode="after")
    def _unique_names(self) -> SchemaSettings:
        names = [c.name for c in self.columns]
        if len(set(names)) != len(names):
            raise ValueError("column names must be unique")
        return self


def generate_schema(s: SchemaSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    _cells_ok(rows, len(s.columns))
    rng = np.random.default_rng(ctx.seed)
    columns: dict[str, np.ndarray] = {}
    for column in s.columns:
        ctx.checkpoint()
        if column.distribution == "normal":
            columns[column.name] = np.round(rng.normal(column.a, column.b, rows), 6)
        elif column.distribution == "uniform":
            columns[column.name] = np.round(rng.uniform(column.a, column.b, rows), 6)
        elif column.distribution == "integer":
            columns[column.name] = rng.integers(int(column.a), int(column.b), rows, endpoint=True)
        elif column.distribution == "category":
            columns[column.name] = rng.choice(np.array(column.values, dtype=object), rows)
        else:
            columns[column.name] = rng.random(rows) < column.a
    yield from _yield_rows(np.empty((rows, 0)), [], columns, ctx)


KINDS = [
    GeneratorKind(
        id="tabular.classification",
        name="Classification table",
        modality="tabular",
        description="Numeric features and a class label with a known, tunable difficulty (scikit-learn make_classification).",
        settings=ClassificationSettings,
        output="table",
        label_field="label_column",
        generate=generate_classification,
    ),
    GeneratorKind(
        id="tabular.regression",
        name="Regression table",
        modality="tabular",
        description="Numeric features and a target that depends linearly on some of them, plus noise (make_regression).",
        settings=RegressionSettings,
        output="table",
        generate=generate_regression,
    ),
    GeneratorKind(
        id="tabular.schema",
        name="Table from a column schema",
        modality="tabular",
        description="Columns you describe one by one: normal, uniform, integer, category or boolean values.",
        settings=SchemaSettings,
        output="table",
        generate=generate_schema,
    ),
    GeneratorKind(
        id="tabular.ctgan",
        name="Learned from a real table (CTGAN)",
        modality="tabular",
        description="A generative model fitted to one of your tables, keeping its column relations.",
        settings=KindSettings,
        output="table",
        disabled_note="Coming soon (D25 phase 4)",
    ),
]
