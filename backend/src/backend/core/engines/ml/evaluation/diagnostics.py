"""Slices and the leakage check of an evaluated classifier (ISS-0112, ISS-0412): image folders and tables.

**Image folders**:
An image folder written by the platform has ``manifest.csv`` (file, split, label and any other scalar columns); its
columns other than ``file`` and ``label`` become slice dimensions, and a column that names a group (patient, subject)
is checked for groups shared between the training and the evaluated images. Training images are those the model
trained on: the folder's other files when the validation split of the same folder is evaluated, or the training
folder's files otherwise. Hashing is capped at ``MAX_HASHED`` training images.

**Tables**: every column but the target with at most ``slices.MAX_VALUES`` values is a slice dimension, and each free-text
column adds short / medium / long length slices. Leakage compares the evaluated rows with the rows the model trained on
(``training_table``): the same feature values, the same or a similar text in a free-text column (word shingles, as for
a language model's corpus), and a group column shared by both. At most ``MAX_HASHED`` training rows are compared.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.core.engines.ml.evaluation import leakage, slices

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

MANIFEST = "manifest.csv"
MAX_HASHED = 20000
SKIP_COLUMNS = {"file", "label"}
FREE_TEXT_CHARS = 20  # a text column whose values average more characters is free text, not a category
FEATURE_DECIMALS = 6  # feature values equal to this many decimals count as the same row
MayRead = Callable[[str], bool]  # whether a path the model's training record names may be read (None: any)
LEAKAGE_REFUSED = {
    "status": "not_run",
    "method": "the model's training data lies outside the folders this step may read",
    "duplicates": 0,
}
LEAKAGE_NO_TRAIN_ROWS = {
    "status": "not_run",
    "method": "no training rows to compare with: the model's training table is gone, or it trained on no other rows",
    "duplicates": 0,
}


def read_manifest(root: Path) -> dict[str, dict[str, str]]:
    """``manifest.csv`` rows by file name; empty when the folder has none."""
    path = root / MANIFEST
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["file"]: row for row in csv.DictReader(handle) if row.get("file")}


def image_diagnostics(
    root: Path,
    files: list[str],
    true: list[str],
    pred: list[str],
    train_root: Path,
    train_files: list[str],
) -> dict[str, Any]:
    """``{"slices": [...], "leakage_check": {...}}`` for the evaluated ``files`` of ``root``."""
    manifest = read_manifest(root)
    columns = sorted({c for row in manifest.values() for c in row} - SKIP_COLUMNS)
    metadata = {c: [manifest.get(f, {}).get(c) for f in files] for c in columns}
    found = slices.classification_slices(true, pred, metadata)

    if not train_files:
        return {"slices": found, "leakage_check": leakage.LEAKAGE_NO_TRAIN}
    capped = train_files[:MAX_HASHED]
    train_hashes = [leakage.dhash(train_root / f) for f in capped]
    test_hashes = [leakage.dhash(root / f) for f in files]
    overlap = leakage.hash_overlap(train_hashes, test_hashes)
    train_manifest = manifest if train_root == root else read_manifest(train_root)
    group = leakage.group_column(columns)
    shared = (
        leakage.group_overlap(
            [train_manifest.get(f, {}).get(group) for f in capped], [manifest.get(f, {}).get(group) for f in files]
        )
        if group
        else []
    )
    method = f"perceptual hash, Hamming distance <= {leakage.HAMMING_MAX}"
    if len(train_files) > MAX_HASHED:
        method += f" (first {MAX_HASHED} training images)"
    check = leakage.leakage_check(method, overlap, shared, files)
    return {"slices": found, "leakage_check": check}


def refused(trained: dict[str, Any], evaluated: Path, may_read: MayRead | None) -> bool:
    """Whether the training data the model's record names is another path than ``evaluated`` that may not be read."""
    path = str(trained.get("dataset_path") or "")
    return bool(path) and may_read is not None and Path(path).resolve() != evaluated.resolve() and not may_read(path)


def training_table(
    frame: pd.DataFrame,
    evaluated: Path,
    trained: dict[str, Any],
    held_out: list[int] | None,
    may_read: MayRead | None = None,
) -> pd.DataFrame | None:
    """The rows the model trained on. ``held_out`` lists the evaluated rows when the validation split of the training
    table itself is scored (its other rows trained the model); otherwise the training table's training split is read
    again, or the evaluated table itself when it is the training table scored whole. None when the table is gone,
    unreadable or refused by ``may_read``."""
    from backend.core.engines.ml.modalities.data import DataError, recorded_split_seed, split_indices
    from backend.core.engines.ml.modalities.tabular.data import read_table

    if held_out is not None:
        held = set(held_out)
        return frame.iloc[[i for i in range(len(frame)) if i not in held]]
    path = Path(str(trained.get("dataset_path") or ""))
    if not path.is_file():
        return None
    if path.resolve() == evaluated.resolve():
        return frame
    if refused(trained, evaluated, may_read):
        return None
    try:
        train = read_table(path)
    except (DataError, OSError, ValueError) as exc:
        logger.warning("Leakage check skipped: cannot read the training table %s: %s", path, exc)
        return None
    if trained.get("dataset_rows") == len(train):
        _, train_idx = split_indices(len(train), float(trained.get("validation_split", 0)), recorded_split_seed(trained))
        train = train.iloc[train_idx]
    return train


def _free_text(frame: pd.DataFrame, skip: set[str]) -> list[str]:
    from pandas.api.types import is_object_dtype, is_string_dtype

    columns = []
    for c in frame.columns:
        if c in skip or not (is_object_dtype(frame[c]) or is_string_dtype(frame[c])):  # text is "str" from pandas 3 on
            continue
        values = [v for v in frame[c].tolist() if isinstance(v, str)]
        if values and sum(map(len, values)) / len(values) > FREE_TEXT_CHARS:
            columns.append(str(c))
    return columns


def _row_keys(frame: pd.DataFrame, features: list[str]) -> list[tuple[Any, ...]]:
    rounded = frame[features].round(FEATURE_DECIMALS) if features else frame[features]
    return [tuple(row) for row in rounded.itertuples(index=False, name=None)]


def _joined(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [" ".join(str(v) for v in row if isinstance(v, str)) for row in frame[columns].itertuples(index=False)]


def table_diagnostics(
    frame: pd.DataFrame,
    ids: list[int],
    true: list[Any],
    pred: list[Any],
    train: pd.DataFrame | None,
    features: list[str],
    targets: list[str],
) -> dict[str, Any]:
    """``{"slices": [...], "leakage_check": {...}}`` for the evaluated rows ``ids`` of ``frame``."""
    rows = frame.iloc[ids]
    text = _free_text(rows, set(targets))
    metadata = {str(c): rows[c].tolist() for c in rows.columns if c not in targets and c not in text}
    for c in text:
        metadata[f"{c} length"] = slices.length_buckets([len(str(v)) for v in rows[c].tolist()])
    found = slices.classification_slices(true, pred, metadata)

    if train is None or train.empty:
        return {"slices": found, "leakage_check": LEAKAGE_NO_TRAIN_ROWS}
    capped = train.head(MAX_HASHED)
    numeric = [f for f in features if f in capped.columns]
    seen = set(_row_keys(capped, numeric))
    exact = {j for j, key in enumerate(_row_keys(rows, numeric)) if numeric and key in seen}
    near: set[int] = set()
    method = "the same feature values" if numeric else ""
    shared_text = [c for c in text if c in capped.columns]
    if shared_text:
        overlap = leakage.text_overlap(_joined(capped, shared_text), _joined(rows, shared_text))
        exact |= set(overlap["exact"])
        near = set(overlap["near"]) - exact
        method += ("; " if method else "") + (
            f"the same or a similar text in {', '.join(shared_text)} (word {leakage.SHINGLE_WORDS}-gram Jaccard "
            f">= {leakage.JACCARD_MIN})"
        )
    group = leakage.group_column([str(c) for c in rows.columns])
    shared = (
        leakage.group_overlap(capped[group].tolist(), rows[group].tolist()) if group and group in capped.columns else []
    )
    if len(train) > MAX_HASHED:
        method += f" (first {MAX_HASHED} training rows)"
    check = leakage.leakage_check(
        method or "group values only", {"exact": sorted(exact), "near": sorted(near)}, shared, [f"row {i}" for i in ids]
    )
    return {"slices": found, "leakage_check": check}
