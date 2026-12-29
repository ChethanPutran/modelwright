"""The items of a labeling task, read from a dataset version of ``core/engines/datasets``.

Two kinds of datasets can be labelled:

- **Images**: an image folder (class sub-folders) or a plain folder of images. Each image is one item; its id is the
  dataset explorer's sample id, so ``/datasets/{id}/samples/{sample_id}/content`` and the labeling content route
  serve the same file.
- **Tables**: a CSV or Parquet file (or a folder of them). Each row is one item (``r_<n>``, 0-based over the files in
  name order); its column values are the item's metadata.

Keys of an item's stored metadata that start with ``_`` locate it in the dataset (``_path``, ``_row``) and are not
shown. Plain module: no FastAPI, no database; callers run it off the event loop.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from backend.core.engines.datasets.explorer import sample_id
from backend.core.engines.datasets.store import IMAGE_SUFFIXES
from backend.core.features.labeling.models import LabelingError, LabelingNotFoundError, SourceItem

logger = logging.getLogger(__name__)

MAX_ITEMS = 100_000
MAX_SHOWN_COLUMNS = 12
MAX_VALUE_CHARS = 200
IMAGE_KINDS = {"image_folder", "folder"}
TABLE_KINDS = {"table", "time_series"}
TABLE_FILE_SUFFIXES = {".csv", ".parquet"}
PATH_KEY = "_path"
ROW_KEY = "_row"
FOLDER_KEY = "folder"


def _files(root: Path, suffixes: set[str]) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in suffixes else []
    return sorted(
        f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in suffixes and not f.name.startswith(".")
    )


def is_image_dataset(meta: dict[str, Any]) -> bool:
    """True for a dataset whose items are images (an image folder, or a folder holding images)."""
    root = Path(meta["path"])
    return meta.get("kind") in IMAGE_KINDS and root.is_dir() and bool(_files(root, IMAGE_SUFFIXES))


def _image_size(file: Path) -> tuple[int | None, int | None]:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(file) as image:  # reads the header only
            return int(image.width), int(image.height)
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        logger.warning("Cannot read the size of %s: %s", file, exc)
        return None, None


def _image_items(root: Path) -> list[SourceItem]:
    out = []
    for file in _files(root, IMAGE_SUFFIXES):
        relative = file.relative_to(root)
        width, height = _image_size(file)
        metadata: dict[str, Any] = {PATH_KEY: str(relative)}
        if len(relative.parts) > 1:
            metadata[FOLDER_KEY] = relative.parts[0]
        out.append(SourceItem(sample_id(str(relative)), file.name, width, height, metadata))
    return out


def _shown(value: Any) -> str:
    if isinstance(value, bytes | bytearray):
        return f"<{len(value)} bytes>"
    if isinstance(value, dict | list):
        value = json.dumps(value, default=str)
    text = "" if value is None else str(value)
    return text if len(text) <= MAX_VALUE_CHARS else text[: MAX_VALUE_CHARS - 1] + "…"


def table_files(root: Path) -> list[Path]:
    """The CSV and Parquet files of a table dataset, in name order."""
    return _files(root, TABLE_FILE_SUFFIXES)


def table_rows(root: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    """(file, row) of every row of the table files under ``root``, in file-name order."""
    for file in _files(root, TABLE_FILE_SUFFIXES):
        if file.suffix.lower() == ".csv":
            with file.open(encoding="utf-8", errors="replace", newline="") as handle:
                for row in csv.DictReader(handle):
                    yield file, dict(row)
        else:
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(file).iter_batches(batch_size=1024):
                yield from ((file, row) for row in batch.to_pylist())


def _table_items(root: Path) -> list[SourceItem]:
    out = []
    for index, (file, row) in enumerate(table_rows(root)):
        if index >= MAX_ITEMS:
            break
        shown = {str(k): _shown(v) for k, v in list(row.items())[:MAX_SHOWN_COLUMNS]}
        out.append(SourceItem(f"r_{index}", f"{file.name} row {index + 1}", None, None, {**shown, ROW_KEY: index}))
    return out


def read_items(meta: dict[str, Any]) -> list[SourceItem]:
    """The items of a dataset version, in dataset order; LabelingError for a dataset that cannot be labelled."""
    root = Path(meta["path"])
    if is_image_dataset(meta):
        items = _image_items(root)
    elif meta.get("kind") in TABLE_KINDS and _files(root, TABLE_FILE_SUFFIXES):
        items = _table_items(root)
    else:
        raise LabelingError(
            f"A {meta.get('kind')} dataset cannot be labelled; use an image folder or a CSV/Parquet table"
        )
    if not items:
        raise LabelingError("The dataset version has no items to label")
    if len(items) > MAX_ITEMS:
        raise LabelingError(f"The dataset has {len(items)} items; a labeling task takes at most {MAX_ITEMS}")
    return items


def public_metadata(metadata: dict[str, Any]) -> dict[str, str]:
    """The metadata shown with an item (keys that locate it in the dataset are left out)."""
    return {k: str(v) for k, v in metadata.items() if not k.startswith("_")}


def image_file(meta: dict[str, Any], metadata: dict[str, Any]) -> Path:
    """The image file of an item, which must lie inside the dataset version's folder."""
    root = Path(meta["path"]).resolve()
    relative = metadata.get(PATH_KEY)
    if not relative:
        raise LabelingNotFoundError("This item is a table row, not a file")
    file = (root / str(relative)).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        raise LabelingNotFoundError("The item's file is no longer in the dataset")
    return file


def table_row(meta: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """The full row of a table item, values as shown strings."""
    wanted = metadata.get(ROW_KEY)
    if not isinstance(wanted, int):
        raise LabelingNotFoundError("This item is a file, not a table row")
    for index, (_, row) in enumerate(table_rows(Path(meta["path"]))):
        if index == wanted:
            return {str(k): _shown(v) for k, v in row.items()}
    raise LabelingNotFoundError("The item's row is no longer in the dataset")
