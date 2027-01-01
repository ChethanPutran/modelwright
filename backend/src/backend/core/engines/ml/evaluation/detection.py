"""Box detection scores through ``pycocotools``, COCO's reference scorer.

Boxes are ``[x, y, width, height]`` (the platform's annotation format). ``box_map`` is COCO's mean average precision
over the IoU thresholds 0.5 to 0.95, ``box_map_50`` the one at 0.5 (at most 100 boxes an image, as COCO counts), and
``box_iou`` the mean overlap of the boxes COCO matches at 0.5.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

AT_HALF = 0  # the position of IoU 0.5 among COCO's thresholds


def _coco(images: int, labels: list[str], boxes: list[dict[str, Any]]) -> Any:
    from pycocotools.coco import COCO

    coco = COCO()
    coco.dataset = {
        "images": [{"id": i} for i in range(1, images + 1)],
        "categories": [{"id": i, "name": name} for i, name in enumerate(labels, 1)],
        "annotations": [{"id": i, **box} for i, box in enumerate(boxes, 1)],
    }
    coco.createIndex()
    return coco


def _annotations(rows: Sequence[Sequence[dict[str, Any]]], labels: list[str], scored: bool) -> list[dict[str, Any]]:
    index = {name: i for i, name in enumerate(labels, 1)}
    found = []
    for image, boxes in enumerate(rows, 1):
        for box in boxes:
            if str(box["label"]) not in index:  # a predicted class no image holds has no average precision
                continue
            bbox = [float(v) for v in box["bbox"]]
            found.append(
                {
                    "image_id": image,
                    "category_id": index[str(box["label"])],
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                    **({"score": float(box.get("score", 1.0))} if scored else {}),
                }
            )
    return found


def _matched_overlaps(evaluation: Any) -> list[float]:
    from pycocotools import mask

    overlaps = []
    every_size = evaluation.params.areaRng[0]
    for item in evaluation.evalImgs:
        if item is None or item["aRng"] != every_size:
            continue
        for detection, truth in zip(item["dtIds"], item["dtMatches"][AT_HALF], strict=True):
            if truth:
                pair = mask.iou(
                    [evaluation.cocoDt.anns[detection]["bbox"]], [evaluation.cocoGt.anns[int(truth)]["bbox"]], [0]
                )
                overlaps.append(float(pair[0][0]))
    return overlaps


def detection_metrics(
    predictions: Sequence[Sequence[dict[str, Any]]], references: Sequence[Sequence[dict[str, Any]]]
) -> tuple[dict[str, float], dict[str, float]]:
    """(scores, average precision of each class at 0.5:0.95) for one list of boxes per image. A predicted box without a
    ``score`` counts as certain. Classes with no true box are left out."""
    from pycocotools.cocoeval import COCOeval

    if len(predictions) != len(references):
        raise ValueError("Each image needs its predicted and its true boxes")
    labels = sorted({str(box["label"]) for boxes in references for box in boxes})
    if not labels:
        raise ValueError("No image has a true box")
    truth = _coco(len(references), labels, _annotations(references, labels, scored=False))
    made = _coco(len(references), labels, _annotations(predictions, labels, scored=True))
    evaluation = COCOeval(truth, made, "bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    # [IoU threshold, recall point, class, area (0 = all), detections kept (last = 100)]; -1 = not measured
    precision = evaluation.eval["precision"][:, :, :, 0, -1]
    per_class = {name: float(precision[:, :, i].mean()) for i, name in enumerate(labels)}
    overlaps = _matched_overlaps(evaluation)
    return {
        "box_map": float(precision.mean()),
        "box_map_50": float(precision[AT_HALF].mean()),
        "box_iou": float(np.mean(overlaps)) if overlaps else 0.0,
    }, per_class
