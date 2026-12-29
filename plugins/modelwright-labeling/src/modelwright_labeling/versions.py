"""Writing a labeling task's labels as a new version of its source dataset.

Only labelled items are written. Items with conflicting labels are resolved by the request's rule
(``agreement.resolve``): excluded, majority or first label.

- **Images** become an image folder ``<label>/<file>`` (the class sub-folder layout the trainers read). Boxes, when
  any were drawn, go to ``boxes.jsonl`` beside the class folders (file, label, x, y, w, h, note, labeler).
- **Table rows** keep every column and gain a label column (``label``, or ``label_2``... when the table has one):
  a CSV source gives a CSV, a Parquet source a Parquet file.

The new folder is stored with ``DatasetStore.create`` under the source dataset's name, so it becomes its next version.
Plain module: runs in a worker thread.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from backend.core.engines.datasets.store import DatasetStore, safe_filename
from modelwright_labeling import items as item_source
from backend.core.features.labeling.models import LabelingError

logger = logging.getLogger(__name__)

BOXES_FILE = "boxes.jsonl"


def _label_column(columns: Sequence[str]) -> str:
    name, n = "label", 1
    while name in columns:
        n += 1
        name = f"label_{n}"
    return name


def _write_images(
    target: Path,
    dataset_meta: dict[str, Any],
    chosen: Mapping[str, str],
    stored: Mapping[str, dict[str, Any]],
    boxes: Sequence[dict[str, Any]],
    report: Callable[[float, str], None],
) -> None:
    target.mkdir(parents=True)
    for done, (item_id, label) in enumerate(chosen.items(), start=1):
        source = item_source.image_file(dataset_meta, stored[item_id])
        relative = str(stored[item_id][item_source.PATH_KEY]).replace("/", "__")
        folder = target / safe_filename(label)
        folder.mkdir(exist_ok=True)
        shutil.copy2(source, folder / safe_filename(relative))
        if done % 200 == 0:
            report(100.0 * done / len(chosen), f"Copied {done}/{len(chosen)} images")
    kept = [b for b in boxes if b["item_id"] in chosen]
    if kept:
        with (target / BOXES_FILE).open("w", encoding="utf-8") as out:
            for box in kept:
                out.write(json.dumps({**box, "file": stored[box["item_id"]][item_source.PATH_KEY]}) + "\n")


def _write_table(target: Path, dataset_meta: dict[str, Any], chosen: Mapping[str, str]) -> None:
    rows: list[tuple[dict[str, Any], str]] = []
    columns: list[str] = []
    for index, (_, row) in enumerate(item_source.table_rows(Path(dataset_meta["path"]))):
        for key in row:
            if str(key) not in columns:
                columns.append(str(key))
        label = chosen.get(f"r_{index}")
        if label is not None:
            rows.append((row, label))
    column = _label_column(columns)
    if target.suffix.lower() == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist([{**row, column: label} for row, label in rows]), target)
        return
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*columns, column], extrasaction="ignore")
        writer.writeheader()
        for row, label in rows:
            writer.writerow({**row, column: label})


def _table_target(folder: Path, dataset_meta: dict[str, Any]) -> Path:
    """Where the labelled table goes: a file named like the source file, or ``labelled.<suffix>`` in a folder named
    like a source folder."""
    source = Path(dataset_meta["path"])
    files = item_source.table_files(source)
    suffix = ".parquet" if all(f.suffix.lower() == ".parquet" for f in files) else ".csv"
    if source.is_file():
        return folder / f"{Path(safe_filename(source.name)).stem}{suffix}"
    target = folder / safe_filename(source.name)
    target.mkdir()
    return target / f"labelled{suffix}"


def build_version(
    store: DatasetStore,
    dataset_meta: dict[str, Any],
    chosen: Mapping[str, str],
    stored: Mapping[str, dict[str, Any]],
    boxes: Sequence[dict[str, Any]],
    provenance: dict[str, Any],
    report: Callable[[float, str], None],
) -> dict[str, Any]:
    """Store the labelled items (``chosen``: item id -> label) as the next version of the source dataset; returns
    the new dataset's metadata (with ``version``)."""
    if not chosen:
        raise LabelingError("No labelled items to save (after resolving disagreements)")
    images = item_source.is_image_dataset(dataset_meta)

    def build(folder: Path) -> Path:
        if images:
            target = folder / safe_filename(Path(str(dataset_meta["name"])).stem)
            _write_images(target, dataset_meta, chosen, stored, boxes, report)
            return target
        target = _table_target(folder, dataset_meta)
        _write_table(target, dataset_meta, chosen)
        return target if Path(dataset_meta["path"]).is_file() else target.parent

    # The source's name makes the result the next version of the same dataset.
    return store.create(
        str(dataset_meta["name"]), str(dataset_meta["project_id"]), build, {"produced_by_labeling": provenance}
    )
