"""Slices and the leakage check of an evaluated image-folder classifier (ISS-0112), from the folder's files.

An image folder written by the platform has ``manifest.csv`` (file, split, label and any other scalar columns); its
columns other than ``file`` and ``label`` become slice dimensions, and a column that names a group (patient, subject)
is checked for groups shared between the training and the evaluated images. Training images are those the model
trained on: the folder's other files when the validation split of the same folder is evaluated, or the training
folder's files otherwise. Hashing is capped at ``MAX_HASHED`` training images.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

from backend.core.engines.ml.evaluation import leakage, slices

logger = logging.getLogger(__name__)

MANIFEST = "manifest.csv"
MAX_HASHED = 20000
SKIP_COLUMNS = {"file", "label"}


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
