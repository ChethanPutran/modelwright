"""Configs of the data jobs started from the data screens (ISS-0200): a Hub or storage-connection import, scoring a labeling task's items
with its suggestion model, and saving a labeling task's labels as a new dataset version.

Each runs as a one-step orchestrator run (handlers in ``core/features/stages/data_jobs.py``), so the config is
everything a shared-memory worker needs to do the work: ids and names, never a secret's value.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HubImportConfig(BaseModel):
    """Import one config and the chosen splits of a Hugging Face dataset into the project's datasets."""

    project_id: str = Field(default="")
    provider_id: str = Field(default="huggingface")
    ref: str = Field(default="", description="the Hub dataset, owner/name")
    config: str | None = Field(default=None, description="the dataset config; None = the first one")
    splits: list[str] = Field(default_factory=list, description="the splits to import; empty = all")
    name: str = Field(default="", description="the dataset's name (an existing name adds a version)")
    token_secret: str | None = Field(
        default=None, description="name of the project secret holding a Hugging Face token (read when the job runs)"
    )
    caption_column: str | None = Field(
        default=None, description="import the image column with this text column as an image-text dataset (D24)"
    )
    license: str | None = Field(default=None, description="the dataset's licence, written into every image-text row")
    import_id: str = Field(default="", description="the dataset_imports row this job finishes")
    connection_id: str | None = Field(
        default=None, description="a storage connection to import from; then `ref` is its root and `paths` the picks"
    )
    paths: list[str] = Field(
        default_factory=list, description="files and folders picked on the connection, relative to its root"
    )
    results: dict[str, Any] | None = Field(default=None, description="set when the import finished")


class LabelingSuggestionsConfig(BaseModel):
    """Score every item of a labeling task with the task's suggestion model."""

    project_id: str = Field(default="")
    task_id: str = Field(default="")
    task_name: str = Field(default="")
    results: dict[str, Any] | None = Field(default=None, description="set when the scoring finished")


class LabelingVersionConfig(BaseModel):
    """Write a labeling task's labelled items as the next version of its dataset."""

    project_id: str = Field(default="")
    task_id: str = Field(default="")
    task_name: str = Field(default="")
    note: str = Field(default="")
    rule: str = Field(default="exclude", description="how conflicting labels are resolved (agreement.resolve)")
    results: dict[str, Any] | None = Field(default=None, description="set when the version was written")


class WaitForLabelsConfig(BaseModel):
    """Hold the run until a labeling task has enough labels, then write them as a version of its dataset (D29 §11)."""

    task_id: str = Field(default="", description="The labeling task people work through")
    wait_until: Literal["all_labeled", "new_labels"] = Field(
        default="all_labeled", description="Every item of the task, or more items than the last version saved from it had"
    )
    new_labels: int = Field(default=50, ge=1, description="How many more labeled items make the next version")
    rule: Literal["exclude", "majority", "first"] = Field(default="exclude", description="When labelers disagree")
    results: dict[str, Any] | None = Field(default=None, description="set when the version was written")
