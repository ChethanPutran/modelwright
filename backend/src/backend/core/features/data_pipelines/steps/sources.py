"""Source steps: an image folder or a table file, from an uploaded dataset or a folder steps may read.

A preview reads a fixed random sample of ``RunContext.sample_rows`` rows (the same rows every time); a build reads all.
"""

from __future__ import annotations

import csv
import heapq
import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import Field

from backend.core.engines.datasets.store import IMAGE_SUFFIXES
from backend.core.features.data_pipelines.rows import ImageRef, Row, RunContext, StepError, seeded
from backend.core.features.data_pipelines.steps.base import COMING_SOON, StepDef, StepResult, StepSettings

TABLE_FILE_SUFFIXES = {".csv", ".jsonl", ".json", ".parquet"}


def parquet_available() -> bool:
    """Parquet needs pyarrow, which is not a dependency of the platform."""
    return importlib.util.find_spec("pyarrow") is not None


class SourceSettings(StepSettings):
    dataset_id: str = Field(
        default="",
        description="An uploaded dataset of this project",
        json_schema_extra={"label": "Dataset", "type": "select"},
    )
    path: str = Field(
        default="",
        description="Or a folder/file under the runtime folder or INPUT_PATH_ROOTS",
        json_schema_extra={"label": "Path", "type": "text"},
    )


def source_path(node_id: str, settings: SourceSettings, ctx: RunContext) -> Path:
    if settings.dataset_id:
        return ctx.dataset_path(settings.dataset_id)
    if settings.path:
        return ctx.check_path(settings.path)
    raise StepError("Choose a dataset or enter a path", node_id, "dataset_id")


def _sampled_indexes(total: int, ctx: RunContext, node_id: str) -> list[int]:
    if ctx.sample_rows is None or total <= ctx.sample_rows:
        return list(range(total))
    return sorted(seeded("sample", node_id, ctx.seed).sample(range(total), ctx.sample_rows))


def run_image_folder(node_id: str, settings: SourceSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    root = source_path(node_id, settings, ctx)
    if not root.is_dir():
        raise StepError(f"{root.name} is not a folder of images", node_id, "path")
    files = sorted(f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise StepError(f"No images ({', '.join(sorted(IMAGE_SUFFIXES))}) under {root.name}", node_id, "path")
    out = []
    for index in _sampled_indexes(len(files), ctx, node_id):
        ctx.checkpoint()
        file = files[index]
        relative = file.relative_to(root)
        fields: dict[str, Any] = {"file": relative.as_posix()}
        if len(relative.parts) > 1:  # images in class sub-folders: the folder is the label
            fields["label"] = relative.parts[0]
        out.append(Row(id=relative.as_posix(), fields=fields, image=ImageRef(str(file), str(root))))
    return StepResult(out)


def _number(text: str) -> Any:
    """A CSV cell as int, float, None (empty) or the text."""
    value = text.strip()
    if value == "":
        return None
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return text


def _records(path: Path, node_id: str) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            with path.open(encoding="utf-8", errors="replace", newline="") as f:
                for record in csv.DictReader(f):
                    yield {str(k): _number(v or "") for k, v in record.items() if k is not None}
        elif suffix == ".jsonl":
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        yield item if isinstance(item, dict) else {"value": item}
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            for item in data if isinstance(data, list) else [data]:
                yield item if isinstance(item, dict) else {"value": item}
        elif suffix == ".parquet":
            if not parquet_available():
                raise StepError("Reading Parquet needs pyarrow, which is not installed", node_id, "path")
            import pyarrow.parquet as pq

            yield from pq.read_table(path).to_pylist()
        else:
            raise StepError(f"{path.name}: use one of {', '.join(sorted(TABLE_FILE_SUFFIXES))}", node_id, "path")
    except (OSError, ValueError) as exc:
        if isinstance(exc, StepError):
            raise
        raise StepError(f"Cannot read {path.name}: {exc}", node_id, "path") from exc


def _table_file(path: Path, node_id: str) -> Path:
    if path.is_file():
        return path
    files = sorted(f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in TABLE_FILE_SUFFIXES)
    if len(files) != 1:
        found = "no table file" if not files else f"{len(files)} table files"
        raise StepError(f"{path.name} holds {found}; enter the path of one file", node_id, "path")
    return files[0]


def run_table_file(node_id: str, settings: SourceSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    path = _table_file(source_path(node_id, settings, ctx), node_id)
    if ctx.sample_rows is None:
        records = list(enumerate(_records(path, node_id)))
    else:  # a fixed random sample without holding the whole file: keep the rows with the smallest keys
        rng = seeded("sample", node_id, ctx.seed)
        keyed = ((rng.random(), index, record) for index, record in enumerate(_records(path, node_id)))
        records = sorted((index, record) for _, index, record in heapq.nsmallest(ctx.sample_rows, keyed))
    out = []
    for index, record in records:
        ctx.checkpoint()
        out.append(Row(id=f"r{index}", fields=dict(record)))
    if not out:
        raise StepError(f"{path.name} has no rows", node_id, "path")
    return StepResult(out)


def _summary(settings: SourceSettings) -> str:
    return settings.path or settings.dataset_id or "not set"


class HubDatasetSettings(StepSettings):
    repo_id: str = Field(default="", json_schema_extra={"label": "Hub dataset", "type": "text"})


STEPS = [
    StepDef(
        id="image_folder",
        name="Image folder",
        category="source",
        icon="imageFrame",
        description="Images in class sub-folders (the folder is the label), or a flat folder with a labels file.",
        settings=SourceSettings,
        run=run_image_folder,
        modalities=("image",),
        summary=_summary,
    ),
    StepDef(
        id="table_file",
        name="Table file",
        category="source",
        icon="tableGrid",
        description="Rows of a CSV, JSON Lines or JSON file" + (", or Parquet" if parquet_available() else "") + ".",
        settings=SourceSettings,
        run=run_table_file,
        modalities=("tabular", "text"),  # a table, or texts in a column
        summary=_summary,
    ),
    StepDef(
        id="hub_dataset",
        name="Hugging Face dataset",
        category="source",
        icon="sources",
        description="A dataset from the Hugging Face Hub",
        settings=HubDatasetSettings,
        disabled_note=COMING_SOON,
    ),
]
