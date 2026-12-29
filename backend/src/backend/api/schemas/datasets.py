"""Request and response models of the datasets routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract

# Every kind the dataset store assigns (store.KIND_LABELS) and every modality of the explorer (explorer.MODALITY)
DatasetKind = Literal[
    "table",
    "time_series",
    "text",
    "image_folder",
    "image_text",
    "video_text",
    "audio_text",
    "multimodal",
    "image_annotation",
    "audio_folder",
    "video_folder",
    "episodes",
    "demonstrations",
    "folder",
    "file",
]
DatasetModality = Literal[
    "image", "video", "text", "table", "audio", "image_text", "video_text", "audio_text", "multimodal", "image_annotation", "episodes", "other"
]


class ClassCount(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "Mild", "count": 2443, "share": 0.07}
    name: str
    count: int
    share: float = Field(description="0..1")
    short_label: str | None = Field(None, description="shorter name under a narrow bar ('Prolif.')")


class DatasetProducer(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "6b1c0e5e-6f0a-4c7b-9a43-1f0f2d1f6a10",
        "pipeline_name": "fundus-prep",
        "pipeline_id": "dp_fundus_prep",
        "revision": "3",
    }
    execution_id: str
    pipeline_name: str
    pipeline_id: str | None = Field(None, description="saved data pipeline id, for 'Open data pipeline'")
    revision: str | None = Field(None)
    kind: Literal["data_pipeline", "data_generator", "pipeline_run"] | None = Field(
        None,
        description="'data_generator' when a generator run wrote it, 'pipeline_run' when a step of a run kept it "
        "(pipeline_name is then the step's); null on datasets built before this field",
    )
    synthetic_rows: int | None = Field(
        None, description="rows a generator or the Synthetic step made; null on datasets built before this field"
    )


class DatasetQualityCheck(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "near_duplicates",
        "title": "Near-duplicates",
        "method": "perceptual hash distance ≤ 4",
        "status": "review",
        "count": 14,
        "summary": "14 near-duplicates",
        "has_items": True,
    }
    id: str = Field(description="e.g. 'near_duplicates'")
    title: str
    method: str = Field(description="how it was checked")
    status: Literal["good", "review", "failed", "computing", "skipped"]
    count: int | None = Field(None, description="affected items")
    summary: str = Field(description="e.g. '14 near-duplicates'")
    has_items: bool = Field(description="whether /items lists them")
    value_label: str | None = Field(None, description="the figure shown instead of count when it is a rate ('3.1%')")


class DatasetSampleRef(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "sample_id": "s_04812",
        "path": "Moderate/IMG_04812.jpg",
        "label": "Moderate",
        "note": "duplicate of Moderate/IMG_00812.jpg (distance 2)",
        "content_url": "/api/v1/datasets/ds_8f21/samples/s_04812/content",
    }
    sample_id: str
    path: str = Field(description="relative path in the dataset")
    label: str | None = Field(None)
    note: str | None = Field(None, description="e.g. 'duplicate of IMG_00812.jpg (distance 2)'")
    content_url: str = Field(description="/api/v1/datasets/{id}/samples/{sample_id}/content")


class EpisodeRow(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "episode": 0,
        "length": 31,
        "total_return": 0.69,
        "finished": True,
        "instruction": "push the red block onto the circle",
    }
    episode: int = Field(description="its number in the dataset, from 0")
    length: int = Field(description="steps")
    total_return: float | None = Field(None, description="sum of the rewards; null when none were recorded")
    finished: bool | None = Field(None, description="reached the end or succeeded; null when not known")
    instruction: str | None = Field(None, description="the task in words, for demonstrations")


class DatasetEpisodes(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "environment": "block_pusher",
        "source": "simulation:block_pusher",
        "cameras": ["top", "wrist"],
        "items": [EpisodeRow.EXAMPLE],
        "next_cursor": None,
    }
    environment: str = Field(description="the environment or robot")
    source: str = Field(description="who acted or where the episodes come from ('scripted policy')")
    cameras: list[str] = Field(description="the cameras of each frame, left to right")
    items: list[EpisodeRow]
    next_cursor: str | None = Field(None)


class EpisodeReplayStep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "action": [0.4, -0.1],
        "reward": -0.01,
        "observation": [0.2, 0.7],
        "frame_url": "/api/v1/datasets/ds_8f21/episodes/0/frames/0",
    }
    action: str | float | list[float]
    reward: float
    observation: list[float] = Field(description="its first numbers, before the action")
    frame_url: str | None = Field(None, description="a PNG of the step; null when none was kept")


class DatasetEpisode(EpisodeRow):
    EXAMPLE: ClassVar[dict[str, Any]] = {**EpisodeRow.EXAMPLE, "steps": [EpisodeReplayStep.EXAMPLE]}
    steps: list[EpisodeReplayStep] = Field(description="its steps, at most 2000 (`length` counts them all)")


class DatasetSplits(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "items": [{"name": "train", "count": 28100, "share": 0.8}],
        "strategy": "Stratified by class · grouped by patient_id",
    }
    items: list[ClassCount] = Field(description="name is the split name")
    strategy: str | None = Field(None, description="readable description of how the split was made")


def _histogram(hid: str, title: str, unit: str, note: str, lo: float, hi: float, counts: list[int]) -> dict[str, Any]:
    """A histogram example with equal bins from lo to hi."""
    width = (hi - lo) / len(counts)
    bins = [
        {"lo": round(lo + i * width, 2), "hi": round(lo + (i + 1) * width, 2), "count": c} for i, c in enumerate(counts)
    ]
    return {"id": hid, "title": title, "unit": unit, "note": note, "bins": bins}


class DatasetStatistics(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "version": "v3",
        "state": "ready",
        "error": None,
        "classes": [
            {"name": "No DR", "count": 4206, "share": 0.5},
            {"name": "Mild", "count": 1094, "share": 0.13},
            {"name": "Moderate", "count": 1935, "share": 0.23},
            {"name": "Severe", "count": 663, "share": 0.079},
            {"name": "Proliferative", "count": 514, "share": 0.061, "short_label": "Prolif."},
        ],
        "imbalance_ratio": 8.2,
        "warnings": [],
        "balance_note": "the Split step oversamples Proliferative in train",
        "splits": {
            "items": [
                {"name": "train", "count": 6730, "share": 0.8},
                {"name": "validation", "count": 841, "share": 0.1},
                {"name": "test", "count": 841, "share": 0.1},
            ],
            "strategy": "Stratified by class · grouped by patient_id",
        },
        "image": {"median_width": 2592, "median_height": 1944, "min_width": 433, "min_height": 289, "channels": "RGB"},
        "histograms": [
            _histogram(
                "longest_side",
                "Image size",
                "px",
                "longest side, px",
                400,
                4000,
                [40, 220, 610, 1450, 2100, 1700, 1020, 640, 330, 160, 80, 40, 12, 6, 3, 1],
            ),
            _histogram(
                "brightness",
                "Brightness",
                "",
                "mean pixel value, 0–255",
                0,
                255,
                [30, 120, 380, 820, 1300, 1620, 1500, 1110, 720, 430, 220, 100, 40, 15, 5, 2],
            ),
        ],
    }
    version: str
    state: Literal["ready", "computing", "failed"]
    error: str | None = Field(None)
    classes: list[ClassCount] = Field(description="empty for unlabelled data")
    imbalance_ratio: float | None = Field(None, description="largest / smallest class")
    balance_note: str | None = Field(None, description="how the data pipeline handles the imbalance, after the ratio")
    warnings: list[str] = Field(
        description="e.g. 'Imbalanced: \"No DR\" is 73%. Consider class weights or resampling.'"
    )
    splits: DatasetSplits | None = Field(None)
    image: ImageStats | None = Field(None, description="only for image data")
    histograms: list[Histogram]


class DatasetSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "ds_8f21",
        "name": "fundus-2025-clean",
        "path": "/app/var/data/datasets/ds_8f21/fundus-2025-clean",
        "kind": "image_folder",
        "size_bytes": 2108674211,
        "files": 8412,
        "created_at": 1765703520.0,
        "project_id": "retina",
        "modality": "image",
        "item_count": 8412,
        "class_count": 5,
        "class_noun": "grades",
        "current_version": "v3",
        "produced_by": {
            "execution_id": "6b1c0e5e-6f0a-4c7b-9a43-1f0f2d1f6a10",
            "pipeline_name": "fundus-prep",
            "pipeline_id": "dp_fundus_prep",
            "revision": "3",
        },
    }
    id: str
    name: str
    path: str = Field(description="server path a stage reads")
    kind: DatasetKind
    size_bytes: int
    files: int
    created_at: float = Field(description="epoch seconds (existing field)")
    project_id: str
    modality: DatasetModality | None = Field(None)
    item_count: int | None = Field(None, description="images or rows")
    class_count: int | None = Field(None)
    class_noun: str = Field("classes", description="what the classes are called ('5 grades')")
    target: TargetSetting | None = Field(None, description="the column to predict, once set on a table")
    current_version: str | None = Field(None, description="version id, e.g. 'v3'")
    produced_by: DatasetProducer | None = Field(None, description="null for uploads")
    used_by_runs: int | None = Field(None, description="runs that read any version of it, from lineage")


class DatasetVersion(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "version": "v3",
        "created_at": "2026-12-14T09:12:00Z",
        "item_count": 8412,
        "note": "current",
        "is_current": True,
        "produced_by": {
            "execution_id": "6b1c0e5e-6f0a-4c7b-9a43-1f0f2d1f6a10",
            "pipeline_name": "fundus-prep",
            "pipeline_id": "dp_fundus_prep",
            "revision": "3",
        },
        "sha256": "c07e5a12b4d9...",
        "parent_version": "v2",
    }
    version: str = Field(description="e.g. 'v3'")
    created_at: datetime
    item_count: int
    note: str = Field(description="e.g. 'bad files removed'")
    is_current: bool
    produced_by: DatasetProducer | None = Field(None)
    sha256: str = Field(description="content hash of the manifest")
    parent_version: str | None = Field(None)


class DatasetVersionDiff(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "from_version": "v2",
        "to_version": "v3",
        "rows_added": 1204,
        "rows_removed": 36,
        "rows_changed": 0,
        "schema_changes": [{"change": "added", "column": "camera", "type": "string"}],
    }
    from_version: str
    to_version: str
    rows_added: int
    rows_removed: int
    rows_changed: int
    schema_changes: list[DatasetVersionDiffSchemaChangesItem]


class DatasetVersionDiffSchemaChangesItem(Contract):
    change: Literal["added", "removed", "type_changed"]
    column: str
    type_: str = Field(alias="type")


class Histogram(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "brightness",
        "title": "Brightness",
        "unit": "",
        "note": "mean pixel value, 0–255",
        "bins": [{"lo": 0, "hi": 16, "count": 30}],
    }
    id: str
    title: str
    unit: str
    note: str
    bins: list[HistogramBinsItem]


class HistogramBinsItem(Contract):
    lo: float
    hi: float
    count: int


class ImageStats(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "median_width": 2592,
        "median_height": 1944,
        "min_width": 433,
        "min_height": 289,
        "channels": "RGB",
    }
    median_width: int
    median_height: int
    min_width: int
    min_height: int
    channels: str = Field(description="e.g. 'RGB', 'mixed'")


# ---------------------------------------------------------------- profile (statistics of tables, time series, text)


class TargetSetting(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"column": "churned", "task": "auto"}
    column: str | None = Field(None, description="the column to predict; null clears the setting")
    task: Literal["auto", "classification", "regression"] = Field(
        "auto", description="auto picks classification for categories and few whole numbers, else regression"
    )


class NumericSummary(Contract):
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    q1: float | None = None
    q3: float | None = None
    skew: float | None = None
    zeros: int = 0
    negatives: int = 0
    outliers: int = Field(0, description="values beyond 1.5 x IQR from the quartiles")
    histogram: list[HistogramBinsItem] = Field(default_factory=list)


class CategoryValue(Contract):
    value: str
    count: int
    share: float


class CategorySummary(Contract):
    top_values: list[CategoryValue]
    rare_values: int = Field(description="values that occur once")


class ColumnProfile(Contract):
    name: str
    kind: Literal["numeric", "boolean", "datetime", "categorical", "id", "text"]
    dtype: str
    missing: int
    missing_share: float
    distinct: int
    numeric: NumericSummary | None = None
    categories: CategorySummary | None = None


class CorrelationPair(Contract):
    a: str
    b: str
    value: float


class Correlations(Contract):
    columns: list[str] = Field(description="the columns of the matrix (at most 12)")
    matrix: list[list[float | None]]
    top_pairs: list[CorrelationPair] = Field(description="the most correlated pairs among at most 30 numeric columns")
    high_pairs: int = Field(description="pairs with |r| >= 0.95")


class Stationarity(Contract):
    statistic: float
    lags: int
    critical_5pct: float
    stationary: bool = Field(description="the unit root is rejected at 5% (augmented Dickey-Fuller, with a constant)")


class SeriesProfile(Contract):
    name: str
    missing: int
    trend_per_step: float | None = None
    trend_strength: float | None = Field(None, description="share of the variance a straight line explains")
    seasonal_period: int | None = Field(None, description="steps; the natural period with the strongest autocorrelation")
    seasonal_strength: float | None = Field(None, description="autocorrelation of the detrended series at that period")
    stationarity: Stationarity | None = None
    anomalies: int = Field(0, description="points more than 4 robust deviations from a rolling median")


class TimeSeriesProfile(Contract):
    time_column: str
    start: str
    end: str
    points: int
    unparseable: int
    is_sorted: bool
    duplicate_timestamps: int
    median_step_seconds: float | None = None
    irregular_share: float | None = Field(None, description="share of steps that differ from the median step")
    gaps: int = Field(description="steps longer than 1.5 x the median step")
    missing_intervals: int
    largest_gap_seconds: float | None = None
    largest_gap_after: str | None = Field(None, description="the timestamp before the largest gap")
    series: list[SeriesProfile]


class TargetBaseline(Contract):
    metric: Literal["accuracy", "r2"]
    score: float | None
    reference: float | None
    reference_label: str
    rows: int
    split: Literal["random", "chronological"]


class FeatureImportance(Contract):
    feature: str
    importance: float


class LeakageSuspect(Contract):
    feature: str
    score: float
    metric: Literal["accuracy", "r2"]


class TargetProfile(Contract):
    column: str
    task: Literal["classification", "regression"]
    missing: int
    classes: list[ClassCount]
    imbalance_ratio: float | None = None
    numeric: NumericSummary | None = None
    warnings: list[str]
    baseline: TargetBaseline | None = None
    importance: list[FeatureImportance]
    leakage: list[LeakageSuspect]


class TableProfile(Contract):
    rows: int
    rows_total: int | None = Field(None, description="null when only the first rows were read")
    sampled: bool
    columns: list[ColumnProfile]
    duplicate_rows: int
    constant_columns: list[str]
    correlations: Correlations
    time_series: TimeSeriesProfile | None = None
    target: TargetProfile | None = Field(None, description="only when a target column is set")
    warnings: list[str]


class LengthSummary(Contract):
    min: int | None = None
    median: float | None = None
    mean: float | None = None
    p95: float | None = None
    max: int | None = None
    histogram: list[HistogramBinsItem] = Field(default_factory=list)


class TokenEstimate(Contract):
    total: int
    per_record: LengthSummary
    records_over: dict[str, int] = Field(description="records longer than each context length (tokens)")
    note: str


class TextField(Contract):
    name: str
    records: int


class ScriptShare(Contract):
    script: str
    share: float


class Term(Contract):
    term: str
    count: int


class Vocabulary(Contract):
    size: int
    words: int
    type_token_ratio: float
    top_terms: list[Term]


class TextProfile(Contract):
    records: int
    sampled: bool
    text_field: str
    fields: list[TextField]
    missing_text: int
    empty: int
    characters: LengthSummary
    words: LengthSummary
    estimated_tokens: TokenEstimate
    distinct: int
    duplicates: int
    near_duplicates: int = Field(description="distinct texts almost identical to an earlier one (MinHash, 0.8)")
    near_duplicates_sampled: bool
    non_ascii_share: float
    scripts: list[ScriptShare]
    language_guess: str | None = Field(None, description="a stop-word guess for Latin script; else the script's name")
    vocabulary: Vocabulary
    warnings: list[str]


class DatasetProfile(Contract):
    kind: Literal["table", "time_series", "text"]
    version: str
    target_setting: TargetSetting | None = Field(None, description="the target column set on this version, if any")
    table: TableProfile | None = Field(None, description="tables and time series")
    text: TextProfile | None = Field(None, description="text data")


class DatasetRowsColumn(Contract):
    name: str
    dtype: str


class DatasetRows(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "columns": [{"name": "age", "dtype": "int64"}, {"name": "city", "dtype": "object"}],
        "rows": [[34, "Pune"], [None, "Delhi"]],
        "message": None,
    }
    columns: list[DatasetRowsColumn]
    rows: list[list[Any]] = Field(description="one list per row, in column order; missing values are null")
    message: str | None = Field(None, description="why there are no rows (not a table)")


class EdaChart(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "dist:age",
        "title": "Distribution of age",
        "type": "bar",
        "why": "The shape of a feature: a long tail suggests a log transform.",
        "data": [{"label": "18–30", "value": 120}, {"label": "30–42", "value": 340}],
        "x_label": None,
        "y_label": "rows",
    }
    id: str
    title: str
    type: Literal["bar", "box", "scatter", "line"] = Field(
        description="bar: data [{label, value}]; box: [{label, min, q1, median, q3, max, outliers}]; "
        "scatter: [{x, y}]; line: [{name, points: [{x, y}]}]"
    )
    why: str = Field(description="what to look for, in a sentence")
    data: list[dict[str, Any]]
    x_label: str | None = None
    y_label: str | None = None


class DatasetEda(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"kind": "table", "charts": [EdaChart.EXAMPLE], "note": None}
    kind: str
    charts: list[EdaChart]
    note: str | None = Field(None, description="why there are no charts (a kind with none yet)")
