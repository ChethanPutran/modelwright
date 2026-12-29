"""API shapes of labeling rows (``LabelingTask``, ``LabelingItem``, ``Annotation``, queue entries)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from modelwright_labeling import agreement, export, suggestions
from modelwright_labeling.items import public_metadata
from backend.core.features.labeling.models import AnnotationRow, LabelingItemRow, LabelingTaskRow
from backend.core.features.labeling.store import aware
from backend.core.platform.config import settings

THUMB_PX = 96
INITIALS_WORDS = 2


def content_url(task_id: str, item_id: str, thumb: int | None = None) -> str:
    """The labeling route that serves an item's file (an image, or a table row as JSON)."""
    url = f"{settings.API_V1_PREFIX}/labeling-tasks/{task_id}/items/{item_id}/content"
    return f"{url}?thumb={thumb}" if thumb else url


def initials(name: str) -> str:
    words = [w for w in name.replace(".", " ").split() if w]
    if len(words) >= INITIALS_WORDS:
        return (words[0][0] + words[1][0]).upper()
    return (words[0][:2] if words else "?").upper()


def annotation(row: AnnotationRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "item_id": row.item_id,
        "user_id": row.user_id,
        "user_name": row.user_name,
        "label": row.label,
        "boxes": list(row.boxes or []),
        "created_at": aware(row.created_at),
    }


def task(row: LabelingTaskRow, total: int, notes: Sequence[AnnotationRow]) -> dict[str, Any]:
    """``LabelingTask``: progress, labelers, agreement and disagreements computed from the annotations."""
    labels = agreement.labels_by_item((a.item_id, a.user_id, a.label) for a in notes)
    per_user = Counter(a.user_id for a in notes)
    names = {a.user_id: a.user_name for a in notes}
    labelers = [
        {"user_id": user, "name": names[user], "initials": initials(names[user]), "labelled": count}
        for user, count in per_user.most_common()
    ]
    return {
        "id": row.id,
        "name": row.name,
        "dataset_id": row.dataset_id,
        "dataset_version": row.dataset_version,
        "task_label": row.task_label,
        "classes": list(row.classes),
        "tools": list(row.tools),
        "tool_keys": dict(row.tool_keys or {}),
        "class_noun": row.class_noun,
        "queue_order": row.queue_order,
        "labelled": len(labels),
        "total": total,
        "labelers": labelers,
        "agreement": agreement.agreement(labels),
        "disagreements": len(agreement.disagreeing_items(labels)),
        "export_formats": export.formats_for(row.tools),
        "created_at": aware(row.created_at),
    }


def item(row: LabelingItemRow, task_row: LabelingTaskRow, total: int, notes: Sequence[AnnotationRow]) -> dict[str, Any]:
    """``LabelingItem`` with its suggestion and every labeler's annotation."""
    return {
        "item_id": row.item_id,
        "file_name": row.file_name,
        "width": row.width,
        "height": row.height,
        "metadata": public_metadata(row.meta),
        "content_url": content_url(task_row.id, row.item_id),
        "position": row.position,
        "total": total,
        "suggestion": suggestions.view(row.suggestion, task_row.queue_order == "uncertainty"),
        "annotations": [annotation(a) for a in notes],
    }


def queue_entry(task_id: str, row: LabelingItemRow, state: str) -> dict[str, Any]:
    confidence = (row.suggestion or {}).get("confidence")
    return {
        "item_id": row.item_id,
        "position": row.position,
        "state": state,
        "model_confidence": float(confidence) if confidence is not None else None,
        "thumbnail_url": content_url(task_id, row.item_id, THUMB_PX) if row.width else None,  # a table row has none
    }


def export_item(row: LabelingItemRow) -> dict[str, Any]:
    """What the exporters read of an item."""
    return {
        "item_id": row.item_id,
        "file_name": row.file_name,
        "position": row.position,
        "width": row.width,
        "height": row.height,
        "path": row.meta.get("_path"),
        "metadata": public_metadata(row.meta),
    }
