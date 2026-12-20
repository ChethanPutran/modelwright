"""What the Artifacts tab shows of a stored step output: its files, a preview of its first records, and a download.

Callers pass a path the run store recorded (``RunStore.artifact_uri``), never one taken from a request.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAX_LISTED_FILES = 200
PREVIEW_LINES = 5
PREVIEW_CHARS = 4000
# Downloads are zipped on the server first; larger artifacts are refused rather than filling the temp folder.
MAX_DOWNLOAD_BYTES = 4 * 1024**3
# Files whose first lines make a useful preview, in order of preference.
PREVIEW_SUFFIXES = (".jsonl", ".csv", ".tsv", ".parquet", ".txt", ".md", ".json")
SKIPPED_DIRS = {"__pycache__", ".git", "checkpoints"}


class ArtifactTooLarge(ValueError):
    """The artifact is over ``MAX_DOWNLOAD_BYTES``."""


def _files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    found: list[Path] = []
    for folder, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS)
        found.extend(Path(folder) / name for name in sorted(names))
    return [f for f in found if f.is_file() and not f.is_symlink()]


def _preview_file(files: list[Path]) -> Path | None:
    for suffix in PREVIEW_SUFFIXES:
        for file in files:
            if file.suffix.lower() == suffix and file.stat().st_size > 0:
                return file
    return None


def _parquet_preview(file: Path, root: Path) -> dict[str, Any]:
    """First rows of a Parquet file as JSON lines, with its column list (a Hub import writes Parquet, ISS-0243)."""
    from backend.core.engines.datasets import explorer

    rows = explorer.parquet_head(file, PREVIEW_LINES + 1)
    lines = [json.dumps(row, ensure_ascii=False)[:PREVIEW_CHARS] for row in rows[:PREVIEW_LINES]]
    name = file.name if file == root else str(file.relative_to(root))
    columns = [{"name": n, "type": t} for n, t in explorer.parquet_columns(file).items()]
    return {"file": name, "lines": lines, "truncated": len(rows) > PREVIEW_LINES, "columns": columns}


def _preview(file: Path, root: Path) -> dict[str, Any]:
    if file.suffix.lower() == ".parquet":
        return _parquet_preview(file, root)
    lines: list[str] = []
    used = 0
    truncated = False
    with file.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if len(lines) >= PREVIEW_LINES or used >= PREVIEW_CHARS:
                truncated = True
                break
            text = line.rstrip("\n")[: PREVIEW_CHARS - used]
            used += len(text)
            lines.append(text)
    name = file.name if file == root else str(file.relative_to(root))
    return {"file": name, "lines": lines, "truncated": truncated}


def describe(path: str) -> dict[str, Any]:
    """Size, file list and a preview of the artifact at ``path`` (a file or a folder)."""
    root = Path(path)
    if not root.exists():
        return {"exists": False, "is_dir": False, "size_bytes": 0, "file_count": 0, "files": [], "preview": None}
    files = _files(root)
    sizes = [f.stat().st_size for f in files]
    preview_file = _preview_file(files)
    listed = [
        {"path": f.name if f == root else str(f.relative_to(root)), "size_bytes": size}
        for f, size in zip(files[:MAX_LISTED_FILES], sizes[:MAX_LISTED_FILES], strict=True)
    ]
    return {
        "exists": True,
        "is_dir": root.is_dir(),
        "size_bytes": sum(sizes),
        "file_count": len(files),
        "files": listed,
        "files_truncated": len(files) > MAX_LISTED_FILES,
        "preview": _preview(preview_file, root) if preview_file else None,
    }


def zip_artifact(path: str) -> Path:
    """A temporary zip of the folder at ``path``; the caller deletes it. Raises ``ArtifactTooLarge``."""
    root = Path(path)
    files = _files(root)
    total = sum(f.stat().st_size for f in files)
    if total > MAX_DOWNLOAD_BYTES:
        raise ArtifactTooLarge(
            f"{root.name} is {total / 1024**3:.1f} GB; downloads are limited to {MAX_DOWNLOAD_BYTES / 1024**3:.0f} GB"
        )
    handle, name = tempfile.mkstemp(prefix="artifact-", suffix=".zip")
    os.close(handle)
    target = Path(name)
    try:
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for file in files:
                archive.write(file, arcname=str(Path(root.name) / file.relative_to(root)))
    except OSError:
        target.unlink(missing_ok=True)
        raise
    logger.info("Zipped artifact %s (%d files, %d bytes)", root, len(files), total)
    return target
