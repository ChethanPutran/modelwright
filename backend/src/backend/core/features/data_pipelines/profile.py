"""What the rows at one step look like: their schema, column statistics and the warnings worth showing.

Used by previews (on the sample) and written into a built dataset's manifest (on every row).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from PIL import UnidentifiedImageError

from backend.core.features.data_pipelines.config import RARE_CLASS_SHARE
from backend.core.features.data_pipelines.rows import Row, output_size

TOP_COUNTS = 20
# A string column with more distinct values than this (and than half its rows) is free text, not categories.
MAX_CATEGORIES = 50
LABEL_COLUMN = "label"
MAX_CODES = 10
MIN_CLASSES = 2  # one label cannot be imbalanced


def dtype_of(values: list[Any]) -> str:
    present = [v for v in values if v is not None]
    if present and all(isinstance(v, bool) for v in present):
        return "bool"
    if present and all(isinstance(v, int) and not isinstance(v, bool) for v in present):
        return "int64"
    if present and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        return "float64"
    return "string"


def columns(rows: list[Row]) -> list[str]:
    """Field names in order of first appearance."""
    seen: dict[str, None] = {}
    for row in rows:
        for key in row.fields:
            seen.setdefault(key, None)
    return list(seen)


def image_sizes(rows: list[Row]) -> Counter[tuple[int, int]]:
    """(width, height) of the rows' images after their operations; unreadable files are left out."""
    sizes: Counter[tuple[int, int]] = Counter()
    for row in rows:
        if row.image is None:
            continue
        try:
            sizes[output_size(row.image)] += 1
        except (OSError, UnidentifiedImageError):
            continue
    return sizes


def schema(rows: list[Row], sizes: Counter[tuple[int, int]]) -> list[dict[str, Any]]:
    """``DatasetField`` list: the image (input), the label and the other columns."""
    out: list[dict[str, Any]] = []
    images = [row.image for row in rows if row.image is not None]
    if images:
        shape: list[int | str] = [3, "H", "W"]
        if len(sizes) == 1:
            ((width, height),) = sizes
            shape = [3, height, width]
        normalised = images[0].normalisation() is not None
        out.append({"name": "image", "role": "input", "dtype": "float32" if normalised else "uint8", "shape": shape})
    for name in columns(rows):
        values = [row.fields.get(name) for row in rows]
        role = "label" if name == LABEL_COLUMN else ("input" if not images and name != "split" else "other")
        out.append({"name": name, "role": role, "dtype": dtype_of(values), "shape": []})
    return out


def _column_stats(name: str, values: list[Any]) -> dict[str, Any]:
    present = [v for v in values if v is not None and v != ""]
    stats: dict[str, Any] = {"name": name, "missing": len(values) - len(present)}
    numbers = [v for v in present if isinstance(v, (int, float)) and not isinstance(v, bool)]
    # Numbers are numeric, except a label and whole numbers with few values (class ids): those are categories.
    few_codes = all(isinstance(v, int) for v in numbers) and len(set(numbers)) <= MAX_CODES
    if present and len(numbers) == len(present) and name != LABEL_COLUMN and not few_codes:
        stats.update(
            {
                "kind": "numeric",
                "min": float(min(numbers)),
                "max": float(max(numbers)),
                "mean": round(sum(numbers) / len(numbers), 4),
            }
        )
        return stats
    distinct = Counter(str(v) for v in present)
    if len(distinct) > MAX_CATEGORIES and len(distinct) > len(present) // 2:
        stats["kind"] = "text"
        return stats
    stats.update({"kind": "categorical", "counts": dict(distinct.most_common(TOP_COUNTS))})
    return stats


def column_stats(rows: list[Row]) -> list[dict[str, Any]]:
    """``DataColumnStats`` of each column, and of the images (how many rows lack one)."""
    out = []
    if any(row.image is not None for row in rows):
        out.append({"name": "image", "kind": "image", "missing": sum(1 for row in rows if row.image is None)})
    for name in columns(rows):
        out.append(_column_stats(name, [row.fields.get(name) for row in rows]))
    return out


def label_warning(node_id: str, rows: list[Row]) -> dict[str, Any] | None:
    """A warning when one label is rare next to the most common one."""
    counts = Counter(str(row.fields[LABEL_COLUMN]) for row in rows if row.fields.get(LABEL_COLUMN) not in (None, ""))
    if len(counts) < MIN_CLASSES:
        return None
    (common, most), (rare, fewest) = counts.most_common(1)[0], counts.most_common()[-1]
    if fewest >= most * RARE_CLASS_SHARE:
        return None
    return {
        "node_id": node_id,
        "severity": "warning",
        "message": f'Class "{rare}" has {fewest} rows here against {most} of "{common}". '
        "Consider collecting more, or stratifying the Split step.",
        "field": None,
    }


def size_warning(node_id: str, sizes: Counter[tuple[int, int]]) -> dict[str, Any] | None:
    """A warning when images of several sizes reach the output: a model takes one input size."""
    if len(sizes) <= 1:
        return None
    return {
        "node_id": node_id,
        "severity": "warning",
        "message": f"The images have {len(sizes)} different sizes; add a 'Resize + normalise' step before the output.",
        "field": None,
    }
