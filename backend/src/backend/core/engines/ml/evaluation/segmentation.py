"""Segmentation scores of predicted class masks against true ones: mean IoU, Dice and pixel accuracy.

A mask is a 2-D array of class numbers, counted with scikit-learn's confusion matrix. Pixels whose true class is ``IGNORED`` are not scored. IoU and Dice are counted
over all pixels of all images per class, then averaged over the classes that appear.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

IGNORED = 255
CLASSES = 256


def segmentation_metrics(pairs: Iterable[tuple[np.ndarray, np.ndarray]]) -> tuple[dict[str, float], dict[str, float]]:
    """(scores, IoU of each class) for (predicted, true) mask pairs, read one at a time."""
    from sklearn.metrics import confusion_matrix

    confusion = np.zeros((CLASSES, CLASSES), dtype=np.int64)  # [true, predicted]
    for predicted, true in pairs:
        if predicted.shape != true.shape:
            raise ValueError(f"A predicted mask is {predicted.shape} but the true one is {true.shape}")
        kept = true != IGNORED
        if kept.any():
            confusion += confusion_matrix(true[kept], predicted[kept], labels=np.arange(CLASSES))
    right = np.diag(confusion).astype(np.float64)
    both = (confusion.sum(0) + confusion.sum(1)).astype(np.float64)
    present = np.flatnonzero(both)
    iou = right[present] / (both[present] - right[present])
    return {
        "mean_iou": float(iou.mean()) if len(present) else 0.0,
        "dice": float((2 * right[present] / both[present]).mean()) if len(present) else 0.0,
        "pixel_accuracy": float(right.sum()) / max(float(confusion.sum()), 1.0),
    }, {str(c): float(v) for c, v in zip(present, iou, strict=True)}
