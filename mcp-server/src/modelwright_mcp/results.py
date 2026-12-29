"""The typed results of the tools. Every one is a JSON object, says whether something was cut, and stays under 50 KB.

Server paths and step settings are left out: they are not needed in a chat, and settings can be large.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Self

from pydantic import BaseModel, BeforeValidator, Field

# The answer carries a result twice (as text and as structured content); 48,000 leaves room for the envelope.
MAX_RESULT_BYTES = 48_000
MAX_TEXT_CHARS = 2_000
SHRINK = 0.8


def _short(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_TEXT_CHARS:
        return value[:MAX_TEXT_CHARS] + "… (cut)"
    return value


Text = Annotated[str, BeforeValidator(_short)]


class Result(BaseModel):
    """Base of every result; ``note`` tells the reader what was left out."""

    truncated: bool = Field(default=False, description="true when something was left out to keep the answer small")
    note: str | None = Field(default=None, description="what was left out, or what to do next")


class Listing(Result):
    count: int = Field(default=0, description="how many entries are in this answer")


class Item(BaseModel):
    """Part of a result, read from an object of the API; ``api_names`` maps our field names to the API's."""

    api_names: ClassVar[dict[str, str]] = {}

    @classmethod
    def read(cls, raw: Mapping[str, Any]) -> Self:
        return cls.model_validate(
            {**raw, **{ours: raw[theirs] for ours, theirs in cls.api_names.items() if theirs in raw}}
        )


class PipelineItem(Item):
    api_names = {"steps": "nodes"}

    id: str
    name: Text
    steps: int
    updated_at: str | None = None
    last_run_id: str | None = None
    last_run_status: str | None = None

    @classmethod
    def read(cls, raw: Mapping[str, Any]) -> Self:
        last = raw.get("last_run") or {}
        return super().read({**raw, "last_run_id": last.get("execution_id"), "last_run_status": last.get("status")})


class Pipelines(Listing):
    pipelines: list[PipelineItem]


class RunItem(Item):
    api_names = {"run_id": "execution_id", "number": "run_number", "pipeline": "pipeline_name"}

    run_id: str
    number: int | None = None
    pipeline: Text | None = None
    status: str
    started_at: str | None = None
    ended_at: str | None = None


class Runs(Listing):
    runs: list[RunItem]


class Step(Item):
    node_id: str
    name: Text
    type: str
    status: str
    progress: float | None = Field(default=None, description="0 to 100")
    message: Text | None = None
    error: Text | None = None
    started_at: str | None = None
    ended_at: str | None = None
    epoch: int | None = None
    epochs_total: int | None = None
    eta_seconds: int | None = None


class Run(Result):
    run_id: str
    number: int | None
    pipeline: Text
    status: str
    control: str | None = Field(description="'paused' while the run is held, else null")
    progress: float = Field(description="0 to 100, the average over the steps")
    started_at: str | None
    ended_at: str | None
    error: Text | None
    steps: list[Step]


class Logs(Listing):
    run_id: str
    node_id: str | None
    lines: list[Text] = Field(description="oldest first; the end of the log")


class Fix(Item):
    title: Text
    description: Text


class FailureLine(Item):
    level: str | None = None
    message: Text


class Failure(Result):
    run_id: str
    node_id: str
    error_type: str
    title: Text
    message: Text
    explanation: Text | None
    failed_at_epoch: int | None
    failed_at_step: int | None
    log_lines: list[FailureLine] = Field(description="last lines of the failed step, oldest first")
    suggested_fixes: list[Fix]


class Metric(BaseModel):
    node_id: str
    name: str
    points: int = Field(description="how many points were recorded")
    last: float | None
    lowest: float | None
    highest: float | None
    series: list[tuple[float, float | None]] = Field(description="[step, value] pairs, evenly thinned")


class Metrics(Listing):
    run_id: str
    metrics: list[Metric]


class DatasetItem(Item):
    id: str
    name: Text
    kind: str | None = None
    size_bytes: int | None = None
    files: int | None = None


class Datasets(Listing):
    datasets: list[DatasetItem]


class ModelItem(Item):
    api_names = {"task": "task_label", "versions": "version_count"}

    name: str
    task: str | None = None
    versions: int
    latest_version: int | None = None
    production_version: int | None = None
    staging_version: int | None = None
    updated_at: str | None = None


class Models(Listing):
    models: list[ModelItem]


class ModelVersion(Item):
    version: int
    stage: str | None = None
    description: Text | None = None
    size_bytes: int | None = None
    created_at: str | None = None
    metrics: dict[str, float] | None = None
    metrics_provisional: bool | None = None
    optimization: str | None = None


class Model(Result, Item):
    api_names = {"task": "task_label"}

    name: str
    task: str | None = None
    description: Text | None = None
    classes: list[str] | None = None
    updated_at: str | None = None
    versions: list[ModelVersion] = Field(description="newest first")


class DeploymentItem(Item):
    api_names = {"model": "model_name"}

    deployment_id: str
    model: str | None = None
    model_version: int | None = None
    target: str
    status: str
    replicas_ready: int | None = None
    replicas_desired: int | None = None
    endpoint: str | None = None
    started_at: str | None = None
    error: Text | None = None


class Deployments(Listing):
    deployments: list[DeploymentItem]


class Started(Result):
    run_id: str
    pipeline_id: str
    pipeline: Text
    status: str


class Controlled(Result):
    run_id: str
    action: str
    accepted: bool


def answer_bytes(result: BaseModel) -> int:
    """Size of the result inside an MCP answer: the structured content plus the same JSON again as a text block."""
    data = result.model_dump(mode="json")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    return len(json.dumps(data).encode()) + len(json.dumps(text).encode())


def fit[R: Result](result: R, items: str, keep_end: bool = False) -> R:
    """``result`` small enough to send: its list ``items`` loses entries (from the start for a log) until it is."""
    values: list[Any] = getattr(result, items)
    before = len(values)
    while values and answer_bytes(result) > MAX_RESULT_BYTES:
        kept = int(len(values) * SHRINK)
        values = values[len(values) - kept :] if keep_end else values[:kept]
        setattr(result, items, values)
    if len(values) < before:
        result.truncated = True
        cut = (
            f"Only {'the last' if keep_end else 'the first'} {len(values)} {items.replace('_', ' ')} fit in one answer."
        )
        result.note = f"{result.note} {cut}" if result.note else cut
    if isinstance(result, Listing):
        result.count = len(values)
    return result
