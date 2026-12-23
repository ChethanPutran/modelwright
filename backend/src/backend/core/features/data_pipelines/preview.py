"""A preview: the graph run on a sample up to one step, as before/after samples, schema, statistics and diagnostics.

Sample pictures are written to the preview's own folder (``<id>_before.png`` / ``<id>_after.png``); the files route
serves only the names recorded in the result. Each sample also carries a small inline thumbnail.
"""

from __future__ import annotations

import base64
import io
import logging
import shutil
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.core.features.data_pipelines import engine, profile
from backend.core.features.data_pipelines.config import PREVIEW_FILE_MAX_SIDE, PREVIEW_SAMPLES_SHOWN, THUMBNAIL_SIZE
from backend.core.features.data_pipelines.rows import PreviewTimeout, Row, RunContext, materialise

logger = logging.getLogger(__name__)


def deadline_checkpoint(seconds: float) -> Callable[[], None]:
    """A checkpoint that raises PreviewTimeout once ``seconds`` have passed."""
    ends = time.monotonic() + seconds

    def check() -> None:
        if time.monotonic() > ends:
            raise PreviewTimeout(f"The preview took longer than {seconds:g} s; preview fewer rows or an earlier step")

    return check


def _shown(rows: list[Row]) -> list[Row]:
    """Rows to show: each augmented copy next to its original when the step augments, else rows spread evenly."""
    if any(row.variant == "augmented" for row in rows):
        by_id = {row.id: row for row in rows}
        picked: list[Row] = []
        for row in rows:
            if row.variant != "augmented" or row.id.rsplit("~", 1)[0] in {p.id for p in picked}:
                continue
            original = by_id.get(row.id.rsplit("~", 1)[0])
            picked += [r for r in (original, row) if r is not None]
            if len(picked) >= PREVIEW_SAMPLES_SHOWN:
                break
        return picked[:PREVIEW_SAMPLES_SHOWN]
    if len(rows) <= PREVIEW_SAMPLES_SHOWN:
        return rows
    step = len(rows) / PREVIEW_SAMPLES_SHOWN
    return [rows[int(i * step)] for i in range(PREVIEW_SAMPLES_SHOWN)]


def _thumbnail_url(img: Image.Image) -> str:
    small = ImageOps.fit(img, THUMBNAIL_SIZE)
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _save(img: Image.Image, path: Path) -> None:
    copy = img.copy()
    copy.thumbnail((PREVIEW_FILE_MAX_SIDE, PREVIEW_FILE_MAX_SIDE))
    copy.save(path, format="PNG")


def _sample(
    index: int, row: Row, before: Row | None, files_dir: Path, diagnostics: list[dict[str, Any]], node_id: str
) -> dict[str, Any]:
    sample_id = f"s{index}"
    sample: dict[str, Any] = {
        "id": sample_id,
        "label": row.variant,
        "before_file": None,
        "after_file": None,
        "thumbnail_url": None,
        "audio_file": None,
        "fields": {k: v for k, v in row.fields.items() if v is not None},
    }
    if row.audio is not None and Path(row.audio).is_file():
        name = f"{sample_id}.wav"
        shutil.copyfile(row.audio, files_dir / name)
        sample["audio_file"] = name
    for which, version in (("before", before), ("after", row)):
        if version is None or version.image is None:
            continue
        try:
            img = materialise(version.image)
        except (OSError, UnidentifiedImageError) as exc:
            diagnostics.append(
                {
                    "node_id": node_id,
                    "severity": "warning",
                    "message": f"{Path(version.image.path).name} does not decode ({exc}); add 'Remove bad files'",
                    "field": None,
                }
            )
            continue
        name = f"{sample_id}_{which}.png"
        _save(img, files_dir / name)
        sample[f"{which}_file"] = name
        if which == "after":
            sample["thumbnail_url"] = _thumbnail_url(img)
    return sample


def _diagnostics(run: engine.GraphRun, node_id: str) -> list[dict[str, Any]]:
    out = []
    for upstream_id, node_run in run.runs.items():
        for message, field in node_run.result.warnings:
            out.append({"node_id": upstream_id, "severity": "warning", "message": message, "field": field})
        if node_run.rows_in and not node_run.result.rows:
            out.append(
                {
                    "node_id": upstream_id,
                    "severity": "warning",
                    "message": "No rows are left after this step",
                    "field": None,
                }
            )
    if run.error is not None:
        out.append(
            {"node_id": run.error.node_id, "severity": "error", "message": str(run.error), "field": run.error.field}
        )
    return out


def build_preview(
    document: dict[str, Any],
    node_id: str,
    ctx: RunContext,
    files_dir: Path,
    preview_id: str,
    now: datetime,
) -> dict[str, Any]:
    """The ``DataPreview`` of ``node_id`` on ``ctx.sample_rows`` source rows; pictures go to ``files_dir``."""
    run = engine.run_graph(document, node_id, ctx)
    diagnostics = _diagnostics(run, node_id)
    result: dict[str, Any] = {
        "preview_id": preview_id,
        "node_id": node_id,
        "sampled_rows": engine.sampled_rows(run),
        "samples": [],
        "schema": [],
        "stats": [],
        "node_stats": engine.node_stats(run, now),
        "diagnostics": diagnostics,
    }
    if node_id not in run.runs:
        return result
    node_run = run.runs[node_id]
    rows = node_run.result.rows
    files_dir.mkdir(parents=True, exist_ok=True)
    before_by_id = {row.id: row for row in node_run.rows_in or []}
    for index, row in enumerate(_shown(rows), start=1):
        ctx.checkpoint()
        before = before_by_id.get(row.id.rsplit("~", 1)[0]) if node_run.rows_in is not None else None
        result["samples"].append(_sample(index, row, before, files_dir, diagnostics, node_id))
    sizes = profile.image_sizes(rows)
    result["schema"] = profile.schema(rows, sizes)
    result["stats"] = profile.column_stats(rows)
    warnings = [profile.label_warning(node_id, rows)]
    if node_run.step.category == "output":  # sizes matter where the dataset is written
        warnings.append(profile.size_warning(node_id, sizes))
    diagnostics.extend(w for w in warnings if w is not None)
    return result


def recorded_files(result: dict[str, Any]) -> set[str]:
    """The file names a preview wrote, the only ones its files route may serve."""
    names: set[str] = set()
    for sample in result.get("samples") or []:
        names.update(
            name for name in (sample.get("before_file"), sample.get("after_file"), sample.get("audio_file")) if name
        )
    return names
