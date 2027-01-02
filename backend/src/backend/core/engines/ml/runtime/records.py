"""Read and write record files (json, jsonl, parquet, csv, txt, folders of them) in the formats the stages exchange.

Modality-neutral: a record is a dict; which field holds the text, pixels or features is the modality adapter's business."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

SPLIT_FILES = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}
DATA_SUFFIXES = {".json", ".jsonl", ".parquet", ".csv", ".txt"}


class CorpusError(ValueError):
    pass


def _read_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("documents", "data", "records", "items"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]
    if not isinstance(data, list):
        raise CorpusError(f"{path} does not contain a list of documents")
    return [d if isinstance(d, dict) else {"content": str(d)} for d in data]


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                yield item if isinstance(item, dict) else {"content": str(item)}


def _read_parquet(path: Path) -> Iterator[dict[str, Any]]:
    """A row group at a time where pyarrow reads it, so a large file is not held whole."""
    try:
        from pyarrow import parquet
    except ImportError:  # pandas has another engine for it
        import pandas as pd

        yield from cast(list[dict[str, Any]], pd.read_parquet(path).to_dict(orient="records"))
        return
    for batch in parquet.ParquetFile(path).iter_batches():
        yield from batch.to_pandas().to_dict(orient="records")


def _read_csv(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _read_txt(path: Path) -> Iterator[dict[str, Any]]:
    # Blank-line separated paragraphs become documents.
    lines: list[str] = []

    def document() -> Iterator[dict[str, Any]]:
        if block := "".join(lines).strip():
            yield {"content": block, "source": path.name}
        lines.clear()

    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line == "\n":
                yield from document()
            else:
                lines.append(line)
    yield from document()


def _read_file(path: Path) -> Iterable[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _read_json(path)
    if suffix == ".jsonl":
        return _read_jsonl(path)
    if suffix == ".parquet":
        return _read_parquet(path)
    if suffix == ".csv":
        return _read_csv(path)
    if suffix == ".txt":
        return _read_txt(path)
    raise CorpusError(f"Unsupported data file: {path}")


def resolve_split(path: str | Path, split: str) -> Path | None:
    """The file for `split` inside a preprocessed dataset directory, if any."""
    p = Path(path)
    if p.is_dir() and (p / SPLIT_FILES[split]).exists():
        return p / SPLIT_FILES[split]
    return None


def data_files(path: str | Path, split: str | None = None) -> list[Path]:
    """The data files of a local file or directory, in the order ``load_records`` reads them. For a preprocessed
    dataset directory, ``split`` picks train/validation (default: all splits)."""
    p = Path(path)
    if not p.exists():
        raise CorpusError(f"Input data not found: {p}")
    if not p.is_dir():
        return [p]
    files: list[Path]
    if split and (split_file := resolve_split(p, split)):
        files = [split_file]
    elif resolve_split(p, "train"):
        files = [f for s in SPLIT_FILES if (f := resolve_split(p, s))]
    else:
        files = sorted(
            f
            for f in p.rglob("*")
            if f.is_file()
            and f.suffix.lower() in DATA_SUFFIXES
            and not f.name.startswith(("_", "."))
            and f.name != "stats.json"
        )
    if not files:
        raise CorpusError(f"No data files in {p}")
    return files


def iter_records(path: str | Path, split: str | None = None) -> Iterator[dict[str, Any]]:
    """The records ``load_records`` would give, one at a time and without its limit on a streamed path."""
    if not str(path):
        raise CorpusError("No input data given")
    if str(path).startswith(("s3://", "hf://")):
        from backend.core.engines.ml.runtime import streaming

        yield from streaming.open_stream(str(path), split) or ()
        return
    for f in data_files(path, split):
        yield from _read_file(f)


def load_records(path: str | Path, split: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    """
    Load records from a file or directory. For a preprocessed dataset
    directory, `split` picks train/validation (default: all splits).
    """
    if not str(path):
        raise CorpusError("No input data given")
    if str(path).startswith(("s3://", "hf://")):  # streamed, never copied whole to disk (streaming.py)
        from backend.core.engines.ml.runtime import streaming

        stream = streaming.open_stream(str(path), split)
        return streaming.take(stream, limit) if stream is not None else []
    records: list[dict[str, Any]] = []
    for record in iter_records(path, split):
        records.append(record)
        if limit and len(records) >= limit:
            break
    return records


def write_jsonl(records: Iterable[dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def image_opener(dataset_path: str | Path) -> Callable[[Any], Any]:
    """Opens an image file a record names, that many frames of a video file, or a WAV file as a sample of the shape
    ``sound``, relative to the dataset's folder and
    never outside it (records models)."""
    from PIL import Image, UnidentifiedImageError

    path = Path(dataset_path)
    root = os.path.realpath(path if path.is_dir() else path.parent)

    def open_image(name: Any, frames: int = 0, sound: Sequence[int] | None = None) -> Any:
        real = os.path.realpath(os.path.join(root, str(name)))  # links and ".." followed, then checked
        if not real.startswith(os.path.join(root, "")) or not os.path.isfile(real):
            kind = "Recording" if sound else "Video" if frames else "Image"
            raise CorpusError(f"{kind} {name!r} is not a file under the dataset folder")
        found = Path(real)
        if sound:
            from backend.core.engines.ml.modalities.audio.mel import AudioError, read_wav, sound_array

            try:
                return sound_array(*read_wav(found), sound)
            except AudioError as exc:
                raise CorpusError(str(exc)) from exc
        if frames:
            from backend.core.engines.ml.modalities.data import DataError
            from backend.core.engines.ml.modalities.video.frames import read_frames

            try:
                return read_frames(found, frames)
            except DataError as exc:
                raise CorpusError(str(exc)) from exc
        try:
            with Image.open(found) as img:
                img.load()
                return img.copy()
        except (UnidentifiedImageError, OSError) as exc:
            raise CorpusError(f"Image {name!r} cannot be read: {exc}") from exc

    return open_image
