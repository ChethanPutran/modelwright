"""Labeling contracts (d21 "Labeling"): tasks, the queue, items with suggestions, annotations, disagreements and
saving labels as a dataset version. Served by ``api/routes/labeling.py``."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import radial_bands, svg_data_url


class Annotation(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "an_78",
        "item_id": "s_04812",
        "user_id": "u_asha",
        "user_name": "Asha",
        "label": "Moderate",
        "boxes": [],
        "created_at": "2026-12-18T10:05:00Z",
    }
    id: str
    item_id: str
    user_id: str
    user_name: str
    label: str
    boxes: list[AnnotationBoxesItem] = Field(description="pixel coordinates")
    created_at: datetime


class AnnotationBoxesItem(Contract):
    x: int
    y: int
    w: int
    h: int
    note: str | None = Field(None)


class AnnotationCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"label": "Moderate", "boxes": []}
    label: str
    boxes: list[AnnotationCreateBoxesItem]


class AnnotationCreateBoxesItem(Contract):
    x: int
    y: int
    w: int
    h: int
    note: str | None = Field(None)


class LabelingDisagreement(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "item_id": "s_03190",
        "file_name": "IMG_03190.jpg",
        "labels": [{"user_name": "Ravi", "label": "Mild"}, {"user_name": "Asha", "label": "Moderate"}],
    }
    item_id: str
    file_name: str
    labels: list[LabelingDisagreementLabelsItem]


class LabelingDisagreementLabelsItem(Contract):
    user_name: str
    label: str


def _fundus_image() -> str:
    """The example fundus photograph: a 4:3 frame with the retina as a disc, optic disc on the right."""
    cx, cy = 70 + 0.62 * 420, 0.48 * 420
    r = math.hypot(max(cx - 70, 490 - cx), max(cy, 420 - cy))
    bands = [("#F6E0B5", 0, 7), ("#E2A26F", 8, 14), ("#C26B45", 15, 55), ("#8E3F28", 56, 70), ("#1C1C1E", 71, 100)]
    return svg_data_url(
        '<svg xmlns="http://www.w3.org/2000/svg" width="560" height="420" viewBox="0 0 560 420">'
        f'<defs>{radial_bands(cx, cy, r, bands)}</defs><rect width="560" height="420" fill="#1C1C1E"/>'
        '<circle cx="280" cy="210" r="210" fill="url(#g)"/></svg>'
    )


def _fundus_thumb(n: int) -> str:
    """A queue thumbnail of example item n: a small fundus with its own colour and disc position."""
    cx, cy = (0.45 + (n % 4) * 0.05) * 52, (0.45 + (n % 3) * 0.04) * 40
    r = math.hypot(max(cx, 52 - cx), max(cy, 40 - cy))
    tone = ["#C98A6B", "#B5735A", "#D49A7A", "#A86B52", "#C27E60"][n % 5]
    bands = [("#F2D3A8", 0, 10), (tone, 11, 60), ("#1D1D1F", 61, 100)]
    return svg_data_url(
        '<svg xmlns="http://www.w3.org/2000/svg" width="52" height="40" viewBox="0 0 52 40">'
        f'<defs>{radial_bands(cx, cy, r, bands)}</defs><rect width="52" height="40" fill="url(#g)"/></svg>'
    )


class LabelingItem(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "item_id": "s_04812",
        "file_name": "IMG_04812.jpg",
        "width": 2048,
        "height": 1536,
        "metadata": {"camera": "Canon"},
        "content_url": _fundus_image(),
        "position": 1241,
        "total": 2000,
        "suggestion": {
            "label": "Moderate",
            "confidence": 0.54,
            "scores": [
                {"label": "No DR", "score": 0.04},
                {"label": "Mild", "score": 0.21},
                {"label": "Moderate", "score": 0.54},
                {"label": "Severe", "score": 0.18},
                {"label": "Proliferative", "short_label": "Prolif.", "score": 0.03},
            ],
            "reason": "Low confidence, so it is early in the queue (active learning).",
        },
        "annotations": [
            {
                "id": "an_77",
                "item_id": "s_04812",
                "user_id": "u_ravi",
                "user_name": "Ravi",
                "label": "Moderate",
                "boxes": [{"x": 768, "y": 878, "w": 183, "h": 146, "note": "Hemorrhage region"}],
                "created_at": "2026-12-18T10:02:00Z",
            }
        ],
    }
    item_id: str
    file_name: str
    width: int | None = Field(None, description="pixels; null for a table row or an unreadable image")
    height: int | None = Field(None, description="pixels; null for a table row or an unreadable image")
    metadata: dict[str, str] = Field(description="e.g. camera; a table row's column values")
    content_url: str = Field(
        description="/api/v1/datasets/{id}/samples/{sample_id}/content; any image URL (the example inlines a drawing)"
    )
    position: int
    total: int
    suggestion: LabelingItemSuggestion | None = Field(None)
    annotations: list[Annotation]


class LabelingItemSuggestion(Contract):
    label: str
    confidence: float
    scores: list[LabelingItemSuggestionScoresItem]
    reason: str


class LabelingItemSuggestionScoresItem(Contract):
    label: str
    short_label: str | None = Field(None, description="Shorter class name for the narrow score list ('Prolif.')")
    score: float


class LabelingQueueItem(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "item_id": "s_04812",
        "position": 1241,
        "state": "current",
        "model_confidence": 0.54,
        "thumbnail_url": "/api/v1/datasets/ds_9a10/samples/s_04812/content?thumb=96",
    }
    item_id: str
    position: int = Field(description="1-based")
    state: Literal["labelled", "current", "pending", "skipped"]
    model_confidence: float | None = Field(None)
    thumbnail_url: str | None = Field(None, description="null for a table row, which has no picture")


def _queued(n: int, state: str, confidence: float | None) -> dict[str, Any]:
    """One item of the labeling queue example."""
    item = f"s_{4810 + n:05d}"
    return {
        "item_id": item,
        "position": 1239 + n,
        "state": state,
        "model_confidence": confidence,
        "thumbnail_url": _fundus_thumb(n),
    }


# The queue strip: two labelled items, the current one, and the next seven by rising model confidence.
LABELING_QUEUE_EXAMPLE = {
    "items": [
        _queued(0, "labelled", None),
        _queued(1, "labelled", None),
        _queued(2, "current", 0.54),
        *[_queued(i, "pending", round(0.4 + i * 0.04, 2)) for i in range(3, 10)],
    ],
    "next_cursor": "q_1250",
}


class LabelingSaveVersionRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"note": "1,240 graded images", "resolve_disagreements": "exclude"}
    note: str
    resolve_disagreements: Literal["exclude", "majority", "first"] = Field(
        description="how items with conflicting labels are written"
    )


class LabelingTask(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "lt_21",
        "name": "fundus-unlabelled",
        "dataset_id": "ds_9a10",
        "dataset_version": "v1",
        "task_label": "DR grade",
        "classes": [
            {"name": "No DR", "key": "1"},
            {"name": "Mild", "key": "2"},
            {"name": "Moderate", "key": "3"},
            {"name": "Severe", "key": "4"},
            {"name": "Proliferative", "key": "5"},
        ],
        "tools": ["class", "box"],
        "tool_keys": {"box": "B"},
        "class_noun": "grade",
        "queue_order": "uncertainty",
        "labelled": 1240,
        "total": 2000,
        "labelers": [
            {"user_id": "u_ravi", "name": "Ravi", "initials": "RV", "labelled": 712},
            {"user_id": "u_asha", "name": "Asha", "initials": "AK", "labelled": 528},
        ],
        "agreement": {"metric": "cohen_kappa", "value": 0.82, "rating": "excellent"},
        "disagreements": 17,
        "export_formats": [{"value": "label_studio", "label": "Label Studio"}],
        "created_at": "2026-12-10T08:00:00Z",
    }
    id: str
    name: str
    dataset_id: str
    dataset_version: str
    task_label: str = Field(description="e.g. 'DR grade'")
    classes: list[LabelingTaskClassesItem] = Field(description="keyboard keys come from the backend")
    tools: list[Literal["class", "box"]]
    tool_keys: dict[str, str] = Field(
        default_factory=dict, description="Keyboard key of each drawing tool ('box': 'B')"
    )
    class_noun: str | None = Field(None, description="What a class is called in shortcuts ('1–5 grade')")
    queue_order: Literal["uncertainty", "random", "sequential"]
    labelled: int
    total: int
    labelers: list[LabelingTaskLabelersItem]
    agreement: LabelingTaskAgreement | None = Field(None)
    disagreements: int
    export_formats: list[LabelingTaskExportFormatsItem]
    created_at: datetime


class LabelingTaskAgreement(Contract):
    """Mean pairwise Cohen's kappa over items labelled by both labelers; rating on Cicchetti's scale (< 0.40 poor,
    < 0.60 fair, < 0.75 good, else excellent)."""

    metric: Literal["cohen_kappa"]
    value: float
    rating: Literal["poor", "fair", "good", "excellent"]


class LabelingTaskClassesItem(Contract):
    name: str
    key: str


class LabelingTaskCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "fundus-unlabelled",
        "dataset_id": "ds_9a10",
        "dataset_version": None,
        "task_label": "DR grade",
        "classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative"],
        "tools": ["class", "box"],
        "queue_order": "uncertainty",
        "suggestion_model": "/app/var/models/run-11/model",
    }
    name: str
    dataset_id: str
    dataset_version: str | None = Field(None)
    task_label: str
    classes: list[str]
    tools: list[Literal["class", "box"]]
    queue_order: Literal["uncertainty", "random", "sequential"]
    suggestion_model: str | None = Field(None, description="model artifact uri used for suggestions and uncertainty")


class LabelingTaskUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "fundus-batch-2", "classes": ["No DR", "Mild", "Moderate", "Severe", "Proliferative", "Unsure"]}
    name: str | None = Field(None, min_length=1, max_length=255)
    task_label: str | None = Field(None, min_length=1, max_length=128, description="the question the labeler answers")
    classes: list[str] | None = Field(
        None, description="the full list; classes are append-only: existing ones keep their name and order"
    )


class LabelingTaskExportFormatsItem(Contract):
    value: str
    label: str


class LabelingTaskLabelersItem(Contract):
    user_id: str
    name: str
    initials: str
    labelled: int


LabelingDisagreement.model_rebuild()


LabelingDisagreementLabelsItem.model_rebuild()


Annotation.model_rebuild()
AnnotationBoxesItem.model_rebuild()
AnnotationCreate.model_rebuild()
AnnotationCreateBoxesItem.model_rebuild()
LabelingDisagreement.model_rebuild()
LabelingDisagreementLabelsItem.model_rebuild()
LabelingItem.model_rebuild()
LabelingItemSuggestion.model_rebuild()
LabelingItemSuggestionScoresItem.model_rebuild()
LabelingQueueItem.model_rebuild()
LabelingSaveVersionRequest.model_rebuild()
LabelingTask.model_rebuild()
LabelingTaskAgreement.model_rebuild()
LabelingTaskClassesItem.model_rebuild()
LabelingTaskCreate.model_rebuild()
LabelingTaskExportFormatsItem.model_rebuild()
LabelingTaskLabelersItem.model_rebuild()
