"""What the Datasets and Dataset Explorer screens show of an uploaded dataset (d21 "Datasets", "DatasetExplorer").

Uploads of the same file name in a project are the versions of one dataset (``DatasetStore.list`` numbers them); each
version is its own upload folder. This module reads those folders: items and classes (an image folder's class
sub-folders, a text or table file's records), image sizes and brightness, quality checks that can be computed exactly
(byte-identical duplicates, unreadable images, duplicate and empty records), samples and their bytes, and the
difference between two versions.

Image statistics read at most ``IMAGE_SAMPLE_LIMIT`` images, spread over the folder; the histogram notes say when a
sample was used. Plain module: no FastAPI imports; callers run it off the event loop.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import statistics
from collections import Counter
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any

from backend.core.engines.datasets import episode_sets, variants
from backend.core.engines.datasets import profile as profiler
from backend.core.engines.datasets.store import IMAGE_SUFFIXES, VIDEO_SUFFIXES, DatasetError, DatasetStore

logger = logging.getLogger(__name__)

IMAGE_SAMPLE_LIMIT = 2000
HISTOGRAM_BINS = 16
BRIGHTNESS_MAX = 255
BRIGHTNESS_SIDE_PX = 64  # images are shrunk to this before their mean pixel value is taken
IMBALANCE_WARNING_RATIO = profiler.IMBALANCE_WARNING_RATIO
LONG_RECORD_TOKENS = 2048  # a text record longer than this (estimated) is flagged as too long for most contexts
MAX_THUMB_PX = 1024
TEXT_RECORD_SUFFIXES = {".jsonl", ".txt"}
TABLE_RECORD_SUFFIXES = {".csv"}
PREVIEW_FRAMES, PREVIEW_FRAME_MS = 8, 200  # a video's thumbnail is a short loop of these
PREVIEW_DECODE_LIMIT = 240  # frames read of a video for its thumbnail: a long one shows its start
FOLDER_SUFFIXES = {"image_folder": IMAGE_SUFFIXES, "video_folder": VIDEO_SUFFIXES}  # <class>/<file> uploads
MODALITY = {"image_folder": "image", "video_folder": "video", "audio_folder": "audio", "image_text": "image_text", "video_text": "video_text", "audio_text": "audio_text", "multimodal": "multimodal", "image_annotation": "image_annotation", "text": "text", "table": "table", "time_series": "table"} | dict.fromkeys(episode_sets.KINDS, "episodes")
DUPLICATES_CHECK = "exact_duplicates"
EPISODE_SAMPLE_LIMIT = 2000  # episodes whose rewards or steps are read for the statistics and checks
UNREADABLE_CHECK = "unreadable_files"
SAMPLE_ID_CHARS = 12


class SampleNotFoundError(LookupError):
    """No sample with that id in the dataset version."""


# ---------------------------------------------------------------- versions


def family(store: DatasetStore, dataset_id: str, project_id: str) -> list[dict[str, Any]]:
    """All versions of the dataset ``dataset_id`` belongs to, newest first; DatasetError when it is not in the
    project."""
    uploads = store.list(project_id)
    meta = next((m for m in uploads if m["id"] == dataset_id), None)
    if meta is None:
        raise DatasetError(f"Unknown dataset {dataset_id!r}")
    return [m for m in uploads if m.get("name") == meta.get("name")]


def pick_version(versions: list[dict[str, Any]], dataset_id: str, version: str | None) -> dict[str, Any]:
    """The upload of ``version`` (default: the one ``dataset_id`` names)."""
    if not version:
        return next(m for m in versions if m["id"] == dataset_id)
    found = next((m for m in versions if m.get("version") == version), None)
    if found is None:
        raise DatasetError(f"The dataset has no version {version!r}")
    return found


def _files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(f for f in root.rglob("*") if f.is_file() and not f.name.startswith("."))


def _relative(file: Path, root: Path) -> str:
    return file.name if root.is_file() else str(file.relative_to(root))


def _records(path: Path) -> list[str]:
    """Record lines of a text or CSV file (or of each such file in a folder); CSV headers are not records."""
    out: list[str] = []
    for file in _files(path):
        suffix = file.suffix.lower()
        if suffix not in TEXT_RECORD_SUFFIXES | TABLE_RECORD_SUFFIXES:
            continue
        lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
        out += lines[1:] if suffix in TABLE_RECORD_SUFFIXES else lines
    return out


def parquet_columns(file: Path) -> dict[str, str]:
    """Column name -> Arrow type of a Parquet file's schema (read from its footer); {} when unreadable."""
    import pyarrow.parquet as pq

    try:
        schema = pq.ParquetFile(file).schema_arrow
    except (OSError, ValueError) as exc:  # pyarrow.ArrowInvalid is a ValueError
        logger.warning("Could not read the Parquet schema of %s: %s", file, exc)
        return {}
    return {field.name: str(field.type) for field in schema}


def parquet_head(file: Path, limit: int) -> list[dict[str, Any]]:
    """The first ``limit`` rows of a Parquet file as plain dicts (values that are not JSON are shown as text)."""
    import pyarrow.parquet as pq

    try:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=limit):
            return [
                {k: v if isinstance(v, str | int | float | bool | type(None)) else str(v) for k, v in row.items()}
                for row in batch.to_pylist()[:limit]
            ]
    except (OSError, ValueError) as exc:
        logger.warning("Could not read rows of %s: %s", file, exc)
    return []


def columns(path: Path) -> dict[str, str]:
    """Column name -> type of the first CSV, Parquet or JSONL table under ``path`` ({} when there is none)."""
    return _columns(path)


def _columns(path: Path) -> dict[str, str]:
    """Column name -> type of the first CSV header, Parquet schema or JSONL record ('string' for CSV, the Arrow type
    for Parquet, the JSON type for JSONL)."""
    for file in _files(path):
        suffix = file.suffix.lower()
        if suffix == ".parquet":
            return parquet_columns(file)
        if suffix in TABLE_RECORD_SUFFIXES:
            with file.open(encoding="utf-8", errors="replace") as handle:
                header = next(csv.reader(handle), [])
            return {name.strip(): "string" for name in header if name.strip()}
        if suffix == ".jsonl":
            with file.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(record, dict):
                        return {str(k): type(v).__name__ for k, v in record.items()}
    return {}


def _images(meta: dict[str, Any]) -> list[tuple[Path, str | None]]:
    """(file, class) of each image of an image-folder upload."""
    return _labelled_files(meta) if meta.get("kind") == "image_folder" else []


def _labelled_files(meta: dict[str, Any]) -> list[tuple[Path, str | None]]:
    """(file, class) of each image or video of a folder upload; the class is its top-level sub-folder."""
    root = Path(meta["path"])
    suffixes = FOLDER_SUFFIXES.get(str(meta.get("kind")))
    if suffixes is None or not root.is_dir():
        return []
    out = []
    for file in _files(root):
        if file.suffix.lower() in suffixes:
            parts = file.relative_to(root).parts
            out.append((file, parts[0] if len(parts) > 1 else None))
    return out


def _parquet_rows(path: Path) -> int | None:
    """Rows of the Parquet files under ``path``, read from their footers (a Hub import writes Parquet); None if none."""
    files = [f for f in _files(path) if f.suffix.lower() == ".parquet"]
    if not files:
        return None
    import pyarrow.parquet as pq  # a dependency of ``datasets``; only needed for Parquet

    try:
        return sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    except (OSError, ValueError) as exc:  # pyarrow.ArrowInvalid is a ValueError
        logger.warning("Could not read the Parquet footer under %s: %s", path, exc)
        return None


# kind -> (manifest file, key of the media file, key of the text) of the datasets of paired media (D24 §3)
PAIRED_KINDS = {
    "image_text": ("manifest.jsonl", "image", "caption"),
    "video_text": ("manifest.jsonl", "video", "caption"),
    "audio_text": ("manifest.jsonl", "audio", "transcript"),
    "multimodal": ("multimodal.jsonl", "parts", "target"),
    "image_annotation": ("annotations.jsonl", "image", "annotations"),
}


def _multimodal_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """A multimodal example as one preview row: its first image (else first audio clip) and "text parts -> target"."""
    parts = [p for p in row.get("parts") or [] if isinstance(p, dict)]
    files = [p for p in parts if isinstance(p.get("file"), str)]
    media = next((p for p in files if p.get("type") == "image"), None) or next(iter(files), None)
    target = row.get("target")
    if media is None or not isinstance(target, str):
        return None
    asked = " ".join(str(p["text"]) for p in parts if p.get("type") == "text" and isinstance(p.get("text"), str))
    kinds = "+".join(sorted({str(p.get("type")) for p in parts}))
    return {"image": media["file"], "caption": f"[{kinds}] " + (f"{asked} -> {target}" if asked else target), "split": row.get("split")}


def _boxes_text(boxes: list[Any]) -> str:
    labels = sorted({str(b.get("label")).strip() for b in boxes if isinstance(b, dict) and str(b.get("label") or "").strip()})
    return f"{len(boxes)} box{'es' if len(boxes) != 1 else ''}: {', '.join(labels)}" if boxes else "no boxes"


def _pairs(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """The rows of a paired-media dataset's manifest that name a file and a text (D24 §3), as ``{"image": <the media
    file>, "caption": <the text, or a summary of the boxes>, "split": ...}``."""
    spec = PAIRED_KINDS.get(str(meta.get("kind")))
    manifest = Path(meta["path"]) / spec[0] if spec else None
    if spec is None or manifest is None or not manifest.is_file():
        return []
    _, file_key, text_key = spec
    rows = []
    with manifest.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and file_key == "parts":
                preview = _multimodal_row(row)
                if preview:
                    rows.append(preview)
                continue
            if not isinstance(row, dict) or not isinstance(row.get(file_key), str):
                continue
            text = row.get(text_key)
            if text_key == "annotations" and isinstance(text, list):
                text = _boxes_text(text)
            if isinstance(text, str):
                if isinstance(row.get("question"), str):
                    text = f"{row['question']} {text}"
                rows.append({"image": row[file_key], "caption": text, "split": row.get("split")})
    return rows


def item_count(meta: dict[str, Any]) -> int | None:
    path = Path(meta["path"])
    if meta.get("kind") in episode_sets.KINDS:
        try:
            return len(episode_sets.overview(meta)["episodes"])
        except DatasetError as exc:  # the list must not fail for one damaged upload; its statistics say what is wrong
            logger.warning("Dataset %s: %s", meta.get("id"), exc)
            return None
    if meta.get("kind") in PAIRED_KINDS:
        return len(_pairs(meta))
    if meta.get("kind") in FOLDER_SUFFIXES:
        return len(_labelled_files(meta))
    if meta.get("kind") in ("text", "table", "time_series"):
        records = _records(path)
        if records:
            return len(records)
        return _parquet_rows(path)  # JSON files are not counted (no record lines) (ISS-0243)
    return None


def _manifest_hash(meta: dict[str, Any]) -> str:
    """sha256 over the sorted (relative path, size) of every file: the manifest of the version."""
    root = Path(meta["path"])
    digest = hashlib.sha256()
    for file in _files(root):
        digest.update(f"{_relative(file, root)}\t{file.stat().st_size}\n".encode())
    return digest.hexdigest()


def _created(meta: dict[str, Any]) -> str:
    return datetime.fromtimestamp(float(meta.get("created_at") or 0), UTC).isoformat()


def summary(versions: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    """``DatasetSummary`` of one upload, with its family's current (newest) version."""
    classes = {c for _, c in _labelled_files(meta) if c}
    target = meta.get("target")
    target_classes = _profile_statistics(meta)[0] if target else []
    return {
        "id": meta["id"],
        "name": meta["name"],
        "path": meta["path"],
        "kind": meta["kind"],
        "size_bytes": meta["size_bytes"],
        "files": meta["files"],
        "created_at": meta["created_at"],
        "project_id": meta["project_id"],
        "modality": MODALITY.get(str(meta.get("kind")), "other"),
        "item_count": item_count(meta),
        "class_count": len(classes) if meta.get("kind") in FOLDER_SUFFIXES else (len(target_classes) or None),
        "target": target,
        "class_noun": "classes",
        "current_version": versions[0].get("version") if versions else meta.get("version"),
        "produced_by": meta.get("produced_by"),  # set by a data-pipeline build; None for uploads
        "used_by_runs": None,  # not counted yet (ISS-0095)
    }


def version_list(versions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``DatasetVersion`` rows, newest first; each version's parent is the one uploaded before it."""
    out = []
    for index, meta in enumerate(versions):
        parent = versions[index + 1] if index + 1 < len(versions) else None
        out.append(
            {
                "version": meta.get("version") or "v1",
                "created_at": _created(meta),
                "item_count": item_count(meta) or 0,
                "note": "current" if index == 0 else "",
                "is_current": index == 0,
                "produced_by": meta.get("produced_by"),
                "sha256": _manifest_hash(meta),
                "parent_version": parent.get("version") if parent else None,
            }
        )
    return out


# ---------------------------------------------------------------- statistics


def _histogram(hid: str, title: str, unit: str, note: str, values: list[float], lo: float, hi: float) -> dict[str, Any]:
    width = (hi - lo) / HISTOGRAM_BINS or 1.0
    counts = [0] * HISTOGRAM_BINS
    for value in values:
        counts[min(HISTOGRAM_BINS - 1, max(0, int((value - lo) / width)))] += 1
    bins = [
        {"lo": round(lo + i * width, 2), "hi": round(lo + (i + 1) * width, 2), "count": c} for i, c in enumerate(counts)
    ]
    return {"id": hid, "title": title, "unit": unit, "note": note, "bins": bins}


def _spread(items: list[Any], limit: int) -> list[Any]:
    """At most ``limit`` items, evenly spread over the list."""
    if len(items) <= limit:
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def _image_stats(files: list[Path]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    from PIL import Image, UnidentifiedImageError

    sample = _spread(files, IMAGE_SAMPLE_LIMIT)
    widths, heights, longest, brightness, modes = [], [], [], [], set()
    for file in sample:
        try:
            with Image.open(file) as image:
                widths.append(image.width)
                heights.append(image.height)
                longest.append(float(max(image.size)))
                modes.add(image.mode)
                gray = image.convert("L")
                gray.thumbnail((BRIGHTNESS_SIDE_PX, BRIGHTNESS_SIDE_PX))
                pixels = list(gray.getdata())
                brightness.append(sum(pixels) / max(1, len(pixels)))
        except (OSError, UnidentifiedImageError, ValueError):
            continue  # counted by the unreadable-files check
    if not widths:
        return None, []
    sampled = f" · {len(sample)} of {len(files)} images" if len(sample) < len(files) else ""
    stats = {
        "median_width": int(statistics.median(widths)),
        "median_height": int(statistics.median(heights)),
        "min_width": min(widths),
        "min_height": min(heights),
        "channels": next(iter(modes)) if len(modes) == 1 else "mixed",
    }
    histograms = [
        _histogram("longest_side", "Image size", "px", f"longest side, px{sampled}", longest, 0, max(longest)),
        _histogram("brightness", "Brightness", "", f"mean pixel value, 0–255{sampled}", brightness, 0, BRIGHTNESS_MAX),
    ]
    return stats, histograms


def _profile_of(meta: dict[str, Any]) -> dict[str, Any] | None:
    """The profile of a table, time series or text version; None for other kinds and for data that cannot be read
    (logged: the statistics then show what they can)."""
    try:
        return profiler.profile(meta)
    except profiler.ProfileError as exc:
        logger.warning("Dataset %s cannot be profiled: %s", meta.get("id"), exc)
        return None


def _profile_statistics(
    meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], float | None, list[str], list[dict[str, Any]]]:
    """Classes, imbalance, warnings and histograms of a table (from its target column) or a text dataset (record
    lengths)."""
    result = _profile_of(meta)
    if result is None:
        return [], None, [], []
    if result["text"] is not None:
        lengths = result["text"]["characters"]
        bins = lengths.get("histogram", [])
        hist = [{"id": "record_length", "title": "Record length", "unit": "chars", "note": "characters per record", "bins": bins}]
        return [], None, list(result["text"]["warnings"]), hist if bins else []
    target = result["table"]["target"]
    if target is None:
        return [], None, list(result["table"]["warnings"]), []
    hist = []
    if target["numeric"] and target["numeric"]["histogram"]:
        hist = [{"id": "target", "title": f"Target: {target['column']}", "unit": "", "note": "distribution of the target", "bins": target["numeric"]["histogram"]}]
    return target["classes"], target["imbalance_ratio"], list(target["warnings"]), hist


def _episode_statistics(meta: dict[str, Any]) -> dict[str, Any]:
    episodes = episode_sets.overview(meta)["episodes"]
    sample = episode_sets.with_returns(meta, _spread(episodes, EPISODE_SAMPLE_LIMIT))
    sampled = f" · {len(sample)} of {len(episodes)} episodes" if len(sample) < len(episodes) else ""
    returns = [e["total_return"] for e in sample if e["total_return"] is not None]
    lengths = [float(e["length"]) for e in episodes]
    histograms = []
    if returns:
        lo, hi = min(returns), max(returns)
        histograms.append(_histogram("return", "Return", "", f"sum of an episode's rewards{sampled}", returns, lo, hi))
    if lengths:
        histograms.append(_histogram("length", "Length", "steps", "steps per episode", lengths, 0, max(lengths)))
    ended = [e["finished"] for e in episodes if e["finished"] is not None]
    warnings = ["No episode reached the end or succeeded."] if ended and not any(ended) else []
    return {
        "version": meta.get("version") or "v1",
        "state": "ready",
        "error": None,
        "classes": [],
        "imbalance_ratio": None,
        "balance_note": None,
        "warnings": warnings,
        "splits": None,
        "image": None,
        "histograms": histograms,
    }


def _episode_checks(meta: dict[str, Any]) -> list[dict[str, Any]]:
    episodes = episode_sets.overview(meta)["episodes"]
    numbers = [e["episode"] for e in _spread(episodes, EPISODE_SAMPLE_LIMIT)]
    copies = len(numbers) - len(set(episode_sets.fingerprints(meta, numbers)))
    unfinished = sum(1 for e in episodes if e["finished"] is False)
    empty = sum(1 for e in episodes if e["length"] == 0)
    return [
        _check("unfinished_episodes", "Unfinished episodes", "cut by the step limit, or not successful", unfinished, "unfinished episodes", False),
        _check("duplicate_episodes", "Duplicate episodes", "identical observations and actions", copies, "duplicates", False),
        _check("empty_episodes", "Empty episodes", "no steps", empty, "empty episodes", False),
    ]


def dataset_statistics(meta: dict[str, Any]) -> dict[str, Any]:
    """``DatasetStatistics`` of one version: class balance of an image or video folder and image statistics; for a table with a
    target column the target's class balance or distribution, for text the record lengths (the full profile is
    ``profiler.profile``), for episodes their returns and lengths."""
    if meta.get("kind") in episode_sets.KINDS:
        return _episode_statistics(meta)
    images = _images(meta)
    files = _labelled_files(meta)
    counts = Counter(c for _, c in files if c)
    total = sum(counts.values())
    classes = [{"name": n, "count": c, "share": round(c / total, 4)} for n, c in sorted(counts.items())]
    ratio = round(max(counts.values()) / min(counts.values()), 2) if counts else None
    warnings = []
    if ratio is not None and ratio >= IMBALANCE_WARNING_RATIO:
        top, top_count = counts.most_common(1)[0]
        warnings.append(f'Imbalanced: "{top}" is {top_count / total:.0%}. Consider class weights or resampling.')
    image, histograms = _image_stats([f for f, _ in images]) if images else (None, [])
    if not files:
        classes, ratio, warnings, histograms = _profile_statistics(meta)
    return {
        "version": meta.get("version") or "v1",
        "state": "ready",
        "error": None,
        "classes": classes,
        "imbalance_ratio": ratio,
        "balance_note": None,
        "warnings": warnings,
        "splits": None,  # uploads are not split; the pipeline's steps split them (ISS-0095)
        "image": image,
        "histograms": histograms,
    }


# ---------------------------------------------------------------- quality checks and samples


def sample_id(relative_path: str) -> str:
    return "s_" + hashlib.sha1(relative_path.encode("utf-8"), usedforsecurity=False).hexdigest()[:SAMPLE_ID_CHARS]


def _file_hash(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _duplicate_files(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Files whose bytes equal an earlier file's (the earlier one is named in the note)."""
    root = Path(meta["path"])
    first: dict[str, str] = {}
    out = []
    for file, label in _images(meta):
        digest = _file_hash(file)
        relative = _relative(file, root)
        if digest in first:
            out.append(_ref(meta, relative, label, f"same bytes as {first[digest]}"))
        else:
            first[digest] = relative
    return out


def _unreadable_files(meta: dict[str, Any]) -> list[dict[str, Any]]:
    from PIL import Image, UnidentifiedImageError

    root = Path(meta["path"])
    out = []
    for file, label in _images(meta):
        try:
            with Image.open(file) as image:
                image.verify()
        except (OSError, UnidentifiedImageError, ValueError, SyntaxError) as exc:
            out.append(_ref(meta, _relative(file, root), label, f"cannot be decoded: {type(exc).__name__}"))
    return out


def _check(cid: str, title: str, method: str, count: int, noun: str, has_items: bool) -> dict[str, Any]:
    return {
        "id": cid,
        "title": title,
        "method": method,
        "status": "good" if count == 0 else "review",
        "count": count,
        "summary": f"{count} {noun}" if count else f"no {noun}",
        "has_items": has_items and count > 0,
        "value_label": None,
    }


def quality_checks(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """The checks that can be computed exactly for the dataset's kind; label noise needs a model and is not run (ISS-0095);
    train/test leakage of image folders with a split column is."""
    if meta.get("kind") in episode_sets.KINDS:
        return _episode_checks(meta)
    if meta.get("kind") == "image_folder":
        unlabelled = sum(1 for _, label in _images(meta) if label is None)
        return [
            _check(
                DUPLICATES_CHECK,
                "Exact duplicates",
                "identical file bytes (sha256)",
                len(_duplicate_files(meta)),
                "duplicates",
                True,
            ),
            _check(
                UNREADABLE_CHECK, "Unreadable files", "image decoder check", len(_unreadable_files(meta)), "files", True
            ),
            _check(
                "missing_labels", "Missing labels", "images outside a class folder", unlabelled, "unlabelled", False
            ),
            *_split_leakage_checks(meta),
        ]
    records = _records(Path(meta["path"]))
    checks: list[dict[str, Any]] = []
    if records:
        counts = Counter(r for r in records if r.strip())
        duplicates = sum(c - 1 for c in counts.values() if c > 1)
        empty = sum(1 for r in records if not r.strip())
        checks = [
            _check("duplicate_records", "Duplicate records", "identical record lines", duplicates, "duplicates", False),
            _check("empty_records", "Empty records", "blank record lines", empty, "empty records", False),
        ]
    return checks + _profile_checks(meta)


def _split_leakage_checks(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Train/test leakage of an image folder whose ``manifest.csv`` has a ``train`` and a ``test`` split: test images
    with an identical or perceptually near twin (dHash, Hamming <= 4) in train, or a patient/subject on both sides.
    Folders without that split column have nothing to compare."""
    from backend.core.engines.ml.evaluation import diagnostics, leakage

    root = Path(meta["path"])
    rows = diagnostics.read_manifest(root)
    train = [f for f, r in rows.items() if r.get("split") == "train"][: diagnostics.MAX_HASHED]
    test = [f for f, r in rows.items() if r.get("split") == "test"]
    if not train or not test:
        return []
    overlap = leakage.hash_overlap([leakage.dhash(root / f) for f in train], [leakage.dhash(root / f) for f in test])
    group = leakage.group_column(sorted({c for r in rows.values() for c in r}))
    shared = leakage.group_overlap([rows[f].get(group) for f in train], [rows[f].get(group) for f in test]) if group else []
    count = len(overlap["exact"]) + len(overlap["near"]) + len(shared)
    return [
        _check(
            "split_leakage",
            "Train/test leakage",
            f"test images with a twin in train (dHash, Hamming <= {leakage.HAMMING_MAX}) or a shared {group or 'group'}",
            count,
            "leaking test samples",
            False,
        )
    ]


def _profile_checks(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Checks read off the profile: missing values, constant columns, correlated columns, outliers, time gaps,
    target leakage; near-duplicate and over-long text records."""
    result = _profile_of(meta)
    if result is None:
        return []
    if result["text"] is not None:
        text = result["text"]
        return [
            _check("duplicate_texts", "Duplicate texts", "identical text field", text["duplicates"], "duplicate texts", False),
            _check("near_duplicates", "Near-duplicates", "MinHash over word 3-grams, similarity >= 0.8", text["near_duplicates"], "near-duplicates", False),
            _check("long_records", "Long records", f"estimated tokens > {LONG_RECORD_TOKENS}", text["estimated_tokens"]["records_over"][str(LONG_RECORD_TOKENS)], f"records over {LONG_RECORD_TOKENS} tokens", False),
        ]
    table = result["table"]
    columns = table["columns"]
    with_missing = sum(1 for c in columns if c["missing"])
    with_outliers = sum(
        1
        for c in columns
        if c["numeric"] and c["numeric"]["outliers"] > profiler.OUTLIER_SHARE_WARNING * max(1, table["rows"] - c["missing"])
    )
    checks = [
        _check("missing_values", "Missing values", "empty cells per column", with_missing, "columns with missing values", False),
        _check("constant_columns", "Constant columns", "one distinct value", len(table["constant_columns"]), "constant columns", False),
        _check("high_correlation", "Correlated columns", "|r| >= 0.95 between numeric columns", table["correlations"]["high_pairs"], "highly correlated column pairs", False),
        _check("outliers", "Outliers", "beyond 1.5 x IQR in over 1% of a column", with_outliers, "columns with outliers", False),
    ]
    series = table["time_series"]
    if series:
        checks += [
            _check("time_gaps", "Time gaps", "steps longer than 1.5 x the median step", series["gaps"], "time gaps", False),
            _check("duplicate_timestamps", "Duplicate timestamps", "the same time twice", series["duplicate_timestamps"], "duplicate timestamps", False),
            _check("unsorted_time", "Unsorted time", "timestamps out of order", 0 if series["is_sorted"] else 1, "unsorted time column", False),
        ]
    if table["target"]:
        checks.append(
            _check("target_leakage", "Possible target leakage", "one column alone predicts the target (score >= 0.99)", len(table["target"]["leakage"]), "columns that may leak the target", False)
        )
    return checks


def check_items(meta: dict[str, Any], check_id: str) -> list[dict[str, Any]]:
    if check_id == DUPLICATES_CHECK:
        return _duplicate_files(meta)
    if check_id == UNREADABLE_CHECK:
        return _unreadable_files(meta)
    raise DatasetError(f"The check {check_id!r} does not list items")


def _ref(meta: dict[str, Any], relative: str, label: str | None, note: str | None = None) -> dict[str, Any]:
    sid = sample_id(relative)
    return {
        "sample_id": sid,
        "path": relative,
        "label": label,
        "note": note,
        "content_url": f"/api/v1/datasets/{meta['id']}/samples/{sid}/content",
    }


def samples(meta: dict[str, Any], label: str | None, variant: variants.Variant | None = None) -> list[dict[str, Any]]:
    """Every sample of the version (images or videos of a class folder, else its files), optionally of one label and of one
    variant: the synthetic or the original images of a build (``variants``; without marks every image is original)."""
    if variant is not None:
        marks = variants.read(meta) or variants.SyntheticMarks(frozenset(), frozenset())
        return [s for s in samples(meta, label) if marks.keeps(variant, file=s["path"])]
    root = Path(meta["path"])
    if meta.get("kind") in PAIRED_KINDS:  # one sample per file, its first text as the note
        if label is not None:
            return []
        by_image: dict[str, list[dict[str, Any]]] = {}
        for row in _pairs(meta):
            by_image.setdefault(row["image"], []).append(row)
        return [
            _ref(
                meta,
                image,
                str(rows[0].get("split") or "") or None,
                rows[0]["caption"] + (f" (+{len(rows) - 1} more)" if len(rows) > 1 else ""),
            )
            for image, rows in by_image.items()
        ]
    if meta.get("kind") in FOLDER_SUFFIXES:
        return [_ref(meta, _relative(f, root), c) for f, c in _labelled_files(meta) if label is None or c == label]
    if label is not None:
        return []
    return [_ref(meta, _relative(f, root), None) for f in _files(root)]


def sample_file(meta: dict[str, Any], wanted: str) -> Path:
    """The file of sample ``wanted``, which lies inside the version's folder."""
    root = Path(meta["path"])
    base = root.resolve()
    for file in _files(root):
        if sample_id(_relative(file, root)) == wanted:
            real = file.resolve()
            if root.is_dir() and not real.is_relative_to(base):
                break  # a link out of the dataset is never served
            return real
    raise SampleNotFoundError(wanted)


def _video_loop(file: Path, side: int) -> bytes:
    """Evenly spaced frames of a video's first ``PREVIEW_DECODE_LIMIT`` as a looping animation, which every browser
    shows; many cannot play the video itself."""
    import av

    frames = []
    try:
        with av.open(str(file)) as container:
            for frame in islice(container.decode(video=0), PREVIEW_DECODE_LIMIT):
                image = frame.to_image()
                image.thumbnail((side, side))
                frames.append(image)
    except (av.FFmpegError, IndexError, OSError) as exc:  # IndexError: the file has no video stream
        raise DatasetError(f"{file.name} is not a video that can be shown") from exc
    if not frames:
        raise DatasetError(f"{file.name} has no frames")
    first, *others = _spread(frames, PREVIEW_FRAMES)
    out = io.BytesIO()
    first.save(out, format="WEBP", save_all=True, append_images=others, duration=PREVIEW_FRAME_MS, loop=0)
    return out.getvalue()


def thumbnail(file: Path, longest_side: int) -> tuple[bytes, str]:
    """A PNG of the image no longer than ``longest_side`` px on its longest side; of a video, a short loop (WebP)."""
    from PIL import Image, UnidentifiedImageError

    side = max(1, min(longest_side, MAX_THUMB_PX))
    if file.suffix.lower() in VIDEO_SUFFIXES:
        return _video_loop(file, side), "image/webp"
    try:
        with Image.open(file) as image:
            image.thumbnail((side, side))
            out = io.BytesIO()
            image.convert("RGB").save(out, format="PNG")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise DatasetError(f"{file.name} is not an image that can be shrunk") from exc
    return out.getvalue(), "image/png"


# ---------------------------------------------------------------- version diff


def _rows(meta: dict[str, Any]) -> tuple[Counter[str], dict[str, str]]:
    """The version's rows: record lines of text/table data, episodes, else (relative path, file hash) of each file."""
    path = Path(meta["path"])
    if meta.get("kind") in episode_sets.KINDS:
        numbers = [e["episode"] for e in episode_sets.overview(meta)["episodes"]]
        return Counter(episode_sets.fingerprints(meta, numbers)), {}
    records = _records(path)
    if records:
        return Counter(records), {}
    hashes = {_relative(f, path): _file_hash(f) for f in _files(path)}
    return Counter(hashes), hashes


def version_diff(newer: dict[str, Any], older: dict[str, Any]) -> dict[str, Any]:
    """``DatasetVersionDiff``: rows (records, or files for folders) added, removed and changed, and column
    changes."""
    new_rows, new_hashes = _rows(newer)
    old_rows, old_hashes = _rows(older)
    if new_hashes or old_hashes:
        added = len(set(new_hashes) - set(old_hashes))
        removed = len(set(old_hashes) - set(new_hashes))
        changed = sum(1 for k in set(new_hashes) & set(old_hashes) if new_hashes[k] != old_hashes[k])
    else:
        added = sum((new_rows - old_rows).values())
        removed = sum((old_rows - new_rows).values())
        changed = 0  # records have no identity across versions, so an edit counts as one removed and one added
    new_cols, old_cols = _columns(Path(newer["path"])), _columns(Path(older["path"]))
    changes = [{"change": "added", "column": c, "type": t} for c, t in new_cols.items() if c not in old_cols]
    changes += [{"change": "removed", "column": c, "type": t} for c, t in old_cols.items() if c not in new_cols]
    changes += [
        {"change": "type_changed", "column": c, "type": t}
        for c, t in new_cols.items()
        if c in old_cols and old_cols[c] != t
    ]
    return {
        "from_version": older.get("version") or "v1",
        "to_version": newer.get("version") or "v1",
        "rows_added": added,
        "rows_removed": removed,
        "rows_changed": changed,
        "schema_changes": changes,
    }
