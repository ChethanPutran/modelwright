"""Annotations of a labeling task in external formats: Label Studio JSON, CSV and COCO.

- **label_studio**: one task per labelled item with each labeler's annotation: a ``choices`` result for the class and
  a ``rectanglelabels`` result per box (Label Studio stores boxes in percent of the image size).
- **csv**: one row per annotation (item, file, labeler, label, boxes as JSON, time).
- **coco**: images, categories (the task's classes) and one annotation per box. COCO has no image-level labels, so it
  is offered only for tasks with the box tool.

Plain module: builds the file in memory from rows the service read.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from typing import Any

from backend.core.features.labeling.models import LabelingError

FORMATS = {"label_studio": "Label Studio", "csv": "CSV", "coco": "COCO"}
FROM_NAME, TO_NAME = "label", "item"


def formats_for(tools: Sequence[str]) -> list[dict[str, str]]:
    """The export formats a task offers (COCO only with the box tool)."""
    return [{"value": k, "label": v} for k, v in FORMATS.items() if k != "coco" or "box" in tools]


def _iso(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _label_studio(items: Sequence[dict[str, Any]], annotations: Sequence[dict[str, Any]]) -> bytes:
    by_item: dict[str, list[dict[str, Any]]] = {}
    for a in annotations:
        by_item.setdefault(a["item_id"], []).append(a)
    tasks = []
    for item in items:
        notes = by_item.get(item["item_id"])
        if not notes:
            continue
        width, height = item.get("width"), item.get("height")
        exported = []
        for a in notes:
            result: list[dict[str, Any]] = [
                {"type": "choices", "from_name": FROM_NAME, "to_name": TO_NAME, "value": {"choices": [a["label"]]}}
            ]
            for box in a["boxes"]:
                if not width or not height:
                    continue
                result.append(
                    {
                        "type": "rectanglelabels",
                        "from_name": "box",
                        "to_name": TO_NAME,
                        "original_width": width,
                        "original_height": height,
                        "value": {
                            "x": 100 * box["x"] / width,
                            "y": 100 * box["y"] / height,
                            "width": 100 * box["w"] / width,
                            "height": 100 * box["h"] / height,
                            "rectanglelabels": [a["label"]],
                        },
                    }
                )
            exported.append({"completed_by": a["user_name"], "created_at": _iso(a["created_at"]), "result": result})
        data = {"item_id": item["item_id"], "file_name": item["file_name"], **item.get("metadata", {})}
        tasks.append({"id": item["position"], "data": data, "annotations": exported})
    return json.dumps(tasks, indent=2).encode("utf-8")


def _csv(items: Sequence[dict[str, Any]], annotations: Sequence[dict[str, Any]]) -> bytes:
    names = {i["item_id"]: i["file_name"] for i in items}
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["item_id", "file_name", "user_id", "user_name", "label", "boxes", "created_at"])
    for a in annotations:
        writer.writerow(
            [
                a["item_id"],
                names.get(a["item_id"], ""),
                a["user_id"],
                a["user_name"],
                a["label"],
                json.dumps(a["boxes"]),
                _iso(a["created_at"]),
            ]
        )
    return out.getvalue().encode("utf-8")


def _coco(classes: Sequence[str], items: Sequence[dict[str, Any]], annotations: Sequence[dict[str, Any]]) -> bytes:
    category = {name: index + 1 for index, name in enumerate(classes)}
    image_id = {i["item_id"]: i["position"] for i in items}
    images = [
        {
            "id": i["position"],
            "file_name": i.get("path") or i["file_name"],
            "width": i.get("width"),
            "height": i.get("height"),
        }
        for i in items
    ]
    out: list[dict[str, Any]] = []
    for a in annotations:
        for box in a["boxes"]:
            if a["label"] not in category:
                continue
            out.append(
                {
                    "id": len(out) + 1,
                    "image_id": image_id[a["item_id"]],
                    "category_id": category[a["label"]],
                    "bbox": [box["x"], box["y"], box["w"], box["h"]],
                    "area": box["w"] * box["h"],
                    "iscrowd": 0,
                    "attributes": {"labeler": a["user_name"], "note": box.get("note")},
                }
            )
    document = {
        "images": images,
        "categories": [{"id": i, "name": n} for n, i in category.items()],
        "annotations": out,
    }
    return json.dumps(document, indent=2).encode("utf-8")


def export(
    fmt: str,
    task: dict[str, Any],
    items: Sequence[dict[str, Any]],
    annotations: Sequence[dict[str, Any]],
) -> tuple[bytes, str, str]:
    """(content, media type, file name) of the task's annotations in ``fmt``."""
    offered = {f["value"] for f in formats_for(task["tools"])}
    if fmt not in offered:
        raise LabelingError(f"This task exports as {', '.join(sorted(offered))}, not {fmt!r}")
    stem = f"labels-{task['id']}"
    if fmt == "csv":
        return _csv(items, annotations), "text/csv", f"{stem}.csv"
    if fmt == "coco":
        return _coco([c["name"] for c in task["classes"]], items, annotations), "application/json", f"{stem}-coco.json"
    return _label_studio(items, annotations), "application/json", f"{stem}-label-studio.json"
