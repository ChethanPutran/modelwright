"""Uploaded datasets under ``DATA_STORAGE_PATH/uploads/<id>/``.

An upload is written to disk in chunks with a size cap (``Settings.MAX_UPLOAD_MB``), never held in memory. A ``.zip`` is
unpacked (an image folder ``<class>/<image>`` or several data files) with checks against path traversal, links and
zip bombs (the unpacked size is capped too). Each dataset folder holds ``meta.json``; ``path`` in it is what a pipeline
stage takes as input.

Plain module: no FastAPI imports. The API streams chunks into a ``DatasetWriter``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import time
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.datasets import demonstrations, episode_steps
from backend.core.tenancy.projects import DEFAULT_PROJECT, project_of

ALLOWED_SUFFIXES = {".jsonl", ".json", ".csv", ".parquet", ".txt", ".zip"}
TABLE_SUFFIXES = {".csv", ".parquet"}
TEXT_SUFFIXES = {".jsonl", ".json", ".txt"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".webm"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
META_FILE = "meta.json"
MAX_ZIP_MEMBERS = 200_000
ID_RE = re.compile(r"^[0-9a-f]{12}$")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class DatasetError(ValueError):
    """A rejected upload or an unknown dataset."""


class DatasetTooLargeError(DatasetError):
    pass


def safe_filename(name: str) -> str:
    """The base name with anything but letters, digits, ``._-`` replaced; never empty or hidden."""
    base = SAFE_NAME_RE.sub("_", Path(name or "").name).strip("._") or "upload"
    return base[:120]


KIND_LABELS = {
    "table": "Table",
    "time_series": "Time series",
    "text": "Text",
    "image_folder": "Image folder",
    "image_text": "Image-text pairs",
    "video_text": "Video-text pairs",
    "audio_text": "Audio-text pairs",
    "multimodal": "Multimodal examples",
    "image_annotation": "Annotated images",
    "audio_folder": "Audio folder",
    "video_folder": "Video folder",
    "episodes": "Episodes",
    "demonstrations": "Demonstrations",
    "folder": "Folder",
    "file": "File",
}
# The kind in a word, for lists that put it beside the version ("Images · v3").
KIND_SHORT_LABELS = {**KIND_LABELS, "image_folder": "Images"}
# A CSV whose first column has one of these names is a time series (sensor readings, metrics over time).
TIME_COLUMNS = {"timestamp", "time", "datetime", "ts", "date"}


def _first_column(path: Path) -> str:
    """The first header name of a CSV file, lower-cased ('' when unreadable)."""
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            header = f.readline()
    except OSError:
        return ""
    return header.split(",", 1)[0].strip().strip('"').lower()


def _kind(path: Path) -> str:
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".csv" and _first_column(path) in TIME_COLUMNS:
            return "time_series"
        return "table" if suffix in TABLE_SUFFIXES else "text" if suffix in TEXT_SUFFIXES else "file"
    if (path / episode_steps.META_FILE).is_file() and (path / episode_steps.STEPS_FILE).is_file():
        return episode_steps.KIND
    if (path / demonstrations.META_FILE).is_file() and (path / demonstrations.EPISODES_DIR).is_dir():
        return demonstrations.KIND
    if (path / "multimodal.jsonl").is_file():
        return "multimodal"
    if (path / "manifest.jsonl").is_file() and (path / "images").is_dir():
        return "image_text"
    if (path / "manifest.jsonl").is_file() and (path / "videos").is_dir():
        return "video_text"
    if (path / "manifest.jsonl").is_file() and (path / "audio").is_dir():
        return "audio_text"
    if (path / "annotations.jsonl").is_file() and (path / "images").is_dir():
        return "image_annotation"
    subdirs = [d for d in path.iterdir() if d.is_dir()]
    if subdirs and all(any(f.suffix.lower() in IMAGE_SUFFIXES for f in d.rglob("*")) for d in subdirs):
        return "image_folder"
    if subdirs and all(any(f.suffix.lower() == ".wav" for f in d.rglob("*")) for d in subdirs):
        return "audio_folder"  # <class>/<clip>.wav: what the audio modality reads
    if subdirs and all(any(f.suffix.lower() in VIDEO_SUFFIXES for f in d.rglob("*")) for d in subdirs):
        return "video_folder"  # <class>/<clip>.mp4: what the video modality reads
    suffixes = {f.suffix.lower() for f in path.rglob("*") if f.is_file()}
    if suffixes and suffixes <= TABLE_SUFFIXES:
        return "table"
    return "text" if suffixes & TEXT_SUFFIXES else "folder"


def _size(path: Path) -> tuple[int, int]:
    if path.is_file():
        return path.stat().st_size, 1
    files = [f for f in path.rglob("*") if f.is_file()]
    return sum(f.stat().st_size for f in files), len(files)


def _extract(archive: Path, target: Path, max_bytes: int) -> None:
    """Unpack ``archive`` into ``target``, refusing traversal, links and oversized content."""
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        if len(members) > MAX_ZIP_MEMBERS:
            raise DatasetError(f"The archive has {len(members)} entries; at most {MAX_ZIP_MEMBERS} are allowed")
        if sum(m.file_size for m in members) > max_bytes:
            raise DatasetTooLargeError(f"The archive unpacks to more than {max_bytes // 2**20} MB")
        root = target.resolve()
        for m in members:
            name = m.filename
            if stat.S_ISLNK(m.external_attr >> 16):
                raise DatasetError(f"The archive contains a link ({name}); links are not allowed")
            dest = (target / name).resolve()
            if not dest.is_relative_to(root) or name.startswith("/") or "\\" in name:
                raise DatasetError(f"The archive entry {name!r} points outside the dataset folder")
            if name.startswith("__MACOSX/") or Path(name).name.startswith("."):
                continue
            if m.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            written = 0
            with zf.open(m) as src, dest.open("wb") as out:
                while chunk := src.read(1 << 20):
                    written += len(chunk)
                    if written > m.file_size:  # the header lied about the size
                        raise DatasetTooLargeError(f"{name} is larger than the archive says")
                    out.write(chunk)


class DatasetWriter:
    """Receives one upload in chunks; ``finish()`` stores it and returns the dataset's metadata."""

    def __init__(self, store: DatasetStore, filename: str, project_id: str = DEFAULT_PROJECT) -> None:
        self.store = store
        self.project_id = project_id
        self.name = safe_filename(filename)
        suffix = Path(self.name).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise DatasetError(
                f"{suffix or 'Files without an extension'} cannot be uploaded; use one of "
                f"{', '.join(sorted(ALLOWED_SUFFIXES))} (zip an image folder)"
            )
        self.id = uuid.uuid4().hex[:12]
        self.dir = store.root / self.id
        self.dir.mkdir(parents=True)
        self.part = self.dir / f"{self.name}.part"
        self._out = self.part.open("wb")
        self.size = 0

    def write(self, chunk: bytes) -> None:
        self.size += len(chunk)
        if self.size > self.store.max_bytes:
            self.abort()
            raise DatasetTooLargeError(f"The upload is larger than the {self.store.max_bytes // 2**20} MB limit")
        self._out.write(chunk)

    def abort(self) -> None:
        if not self._out.closed:
            self._out.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def finish(self) -> dict[str, Any]:
        self._out.close()
        if self.size == 0:
            self.abort()
            raise DatasetError("The upload is empty")
        try:
            final = self.dir / self.name
            self.part.rename(final)
            if final.suffix.lower() == ".zip":
                target = self.dir / Path(self.name).stem
                try:
                    _extract(final, target, self.store.max_bytes)
                except zipfile.BadZipFile as exc:
                    raise DatasetError(f"{self.name} is not a valid zip archive") from exc
                final.unlink()
                entries = [p for p in target.iterdir() if not p.name.startswith(".")]
                final = entries[0] if len(entries) == 1 and entries[0].is_dir() else target
                if not any(final.rglob("*")):
                    raise DatasetError("The archive is empty")
            size, files = _size(final)
            meta = {
                "id": self.id,
                "name": self.name,
                "path": str(final.resolve()),
                "kind": _kind(final),
                "size_bytes": size,
                "files": files,
                "created_at": time.time(),
                "project_id": self.project_id,
            }
            (self.dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return meta
        except Exception:
            self.abort()
            raise


class DatasetStore:
    def __init__(self, root: Path, max_bytes: int) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    def writer(self, filename: str, project_id: str = DEFAULT_PROJECT) -> DatasetWriter:
        return DatasetWriter(self, filename, project_id)

    def create(
        self, name: str, project_id: str, build: Callable[[Path], Path], extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Store data made by the platform (a Hub import, labels saved from a labeling task) as a dataset.

        ``build`` writes into the empty folder it is given and returns the file or folder inside it that holds the
        data. With a ``name`` the project already has, the result is the next version of that dataset. ``extra`` is
        kept in the metadata (provenance). The size cap of uploads applies. Returns the metadata with ``version``.
        """
        dataset_id = uuid.uuid4().hex[:12]
        folder = self.root / dataset_id
        folder.mkdir(parents=True)
        try:
            data = build(folder).resolve()
            if not data.is_relative_to(folder.resolve()) or data == folder.resolve() or not data.exists():
                raise DatasetError("The new dataset's data must be a file or folder inside its own folder")
            size, files = _size(data)
            if size > self.max_bytes:
                raise DatasetTooLargeError(f"The data is larger than the {self.max_bytes // 2**20} MB limit")
            if files == 0:
                raise DatasetError("The new dataset has no files")
            meta = {
                "id": dataset_id,
                "name": safe_filename(name),
                "path": str(data),
                "kind": _kind(data),
                "size_bytes": size,
                "files": files,
                "created_at": time.time(),
                "project_id": project_id,
                **(extra or {}),
            }
            (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        version = next((m.get("version") for m in self.list(project_id) if m["id"] == dataset_id), None)
        return {**meta, "version": version}

    def adopt(self, name: str, source: Path, project_id: str) -> dict[str, Any]:
        """Store an already unpacked and checked file or folder (a bundle import) as a new dataset named ``name``;
        ``source`` is moved into the store. A name the project has makes the next version, as with uploads."""
        dataset_id = uuid.uuid4().hex[:12]
        folder = self.root / dataset_id
        folder.mkdir(parents=True)
        safe = safe_filename(name)
        base = os.path.realpath(folder)
        target = os.path.realpath(os.path.join(base, safe if source.is_file() else Path(safe).stem or "dataset"))
        if not target.startswith(base + os.sep):  # safe_filename already leaves one name; checked again at the sink
            shutil.rmtree(folder, ignore_errors=True)
            raise DatasetError("The dataset name does not make a file inside its own folder")
        final = Path(target)
        try:
            shutil.move(str(source), final)
            size, files = _size(final)
            if size > self.max_bytes:
                raise DatasetTooLargeError(f"The dataset is larger than the {self.max_bytes // 2**20} MB limit")
            meta = {
                "id": dataset_id,
                "name": safe,
                "path": str(final.resolve()),
                "kind": _kind(final),
                "size_bytes": size,
                "files": files,
                "created_at": time.time(),
                "project_id": project_id,
            }
            (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return meta

    def _dir(self, dataset_id: str) -> Path:
        if not ID_RE.match(dataset_id) or not (self.root / dataset_id / META_FILE).is_file():
            raise DatasetError(f"Unknown dataset {dataset_id!r}")
        return self.root / dataset_id

    def get(self, dataset_id: str) -> dict[str, Any]:
        meta: dict[str, Any] = json.loads((self._dir(dataset_id) / META_FILE).read_text(encoding="utf-8"))
        return meta

    def list(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """Dataset metadata, newest first; ``project_id`` keeps one project's."""
        out = []
        for meta_file in self.root.glob(f"*/{META_FILE}"):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # a half-written or damaged entry is skipped, not fatal
            meta["project_id"] = project_of(meta)
            if project_id is None or meta["project_id"] == project_id:
                out.append(meta)
        # Uploading a file with a name the project already has makes the next version of that dataset.
        count: dict[tuple[str, str], int] = {}
        for meta in sorted(out, key=lambda m: m.get("created_at", 0)):
            key = (meta["project_id"], str(meta.get("name", "")))
            count[key] = count.get(key, 0) + 1
            meta["version"] = f"v{count[key]}"
        return sorted(out, key=lambda m: m.get("created_at", 0), reverse=True)

    def set_target(self, dataset_id: str, target: dict[str, str] | None) -> dict[str, Any]:
        """Keep (or, with None, clear) the column a model should predict in the dataset's metadata."""
        meta_file = self._dir(dataset_id) / META_FILE
        meta: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8"))
        if target is None:
            meta.pop("target", None)
        else:
            meta["target"] = target
        tmp = meta_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(meta_file)  # a reader never sees a half-written file
        return meta

    def find_by_path(self, path: str) -> dict[str, Any] | None:
        """The dataset (with its ``version``) whose folder holds ``path``, or None for a path outside the store."""
        try:
            relative = Path(path).resolve().relative_to(self.root.resolve())
        except (OSError, ValueError):
            return None
        if not relative.parts:
            return None
        try:
            meta = self.get(relative.parts[0])
        except (DatasetError, OSError, ValueError):
            return None
        same = (m for m in self.list(project_of(meta)) if m["id"] == meta["id"])
        return {**meta, "version": next((m.get("version") for m in same), None)}

    def delete(self, dataset_id: str) -> None:
        shutil.rmtree(self._dir(dataset_id))

    # --- datasets the platform writes (a data-pipeline build, core/features/data_pipelines) ------------------------------------

    def new_folder(self) -> tuple[str, Path]:
        """A new dataset id and its empty folder. It is not listed until ``register`` writes its metadata."""
        dataset_id = uuid.uuid4().hex[:12]
        folder = self.root / dataset_id
        folder.mkdir(parents=True)
        return dataset_id, folder

    def register(
        self, dataset_id: str, name: str, path: Path, project_id: str, produced_by: dict[str, Any]
    ) -> dict[str, Any]:
        """Record content written under ``new_folder``; a dataset of the same name in the project gets a new version."""
        folder = self.root / dataset_id
        if not ID_RE.match(dataset_id) or not path.resolve().is_relative_to(folder.resolve()):
            raise DatasetError(f"{path} is not inside the folder of dataset {dataset_id!r}")
        size, files = _size(path)
        meta = {
            "id": dataset_id,
            "name": name,
            "path": str(path.resolve()),
            "kind": _kind(path),
            "size_bytes": size,
            "files": files,
            "created_at": time.time(),
            "project_id": project_id,
            "produced_by": produced_by,
        }
        (folder / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def discard(self, dataset_id: str) -> None:
        """Remove a folder from ``new_folder`` that was never registered (a stopped or failed build)."""
        folder = self.root / dataset_id
        if ID_RE.match(dataset_id) and not (folder / META_FILE).exists():
            shutil.rmtree(folder, ignore_errors=True)


def default_dataset_store() -> DatasetStore:
    """The uploads store under ``DATA_STORAGE_PATH/uploads`` with the configured size cap."""
    from backend.core.platform.config import settings

    return DatasetStore(Path(settings.DATA_STORAGE_PATH) / "uploads", settings.MAX_UPLOAD_MB * 2**20)
