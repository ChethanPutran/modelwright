"""The featurize stage for tabular data: feature statistics fitted on the train split only (D22 §6.3).

The table passes through unchanged as ``output_path``; ``normalization_path`` is a small JSON file (``normalization.json``)
holding the feature columns with their mean and standard deviation. A graph training step reads it instead of fitting
the statistics itself, so the numbers a model was trained with are an artifact with its own contract and version.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.data import DataError, split_indices

from .data import load_tabular

NORMALIZATION_FILE = "normalization.json"


def read_normalization(path: Path) -> dict[str, Any]:
    """The statistics file of a Featurize step (a file, or the folder that holds ``normalization.json``)."""
    file = path / NORMALIZATION_FILE if path.is_dir() else path
    try:
        stats = json.loads(file.read_text())
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot read the fitted normalization at {file}: {exc}") from exc
    if not isinstance(stats, dict) or not {"features", "mean", "std"} <= stats.keys():
        raise DataError(f"{file} is not a normalization file (it needs features, mean and std)")
    return stats


def featurize(
    dataset_path: str, output_dir: Path, config: Any, report: Callable[[float, str], None] | None = None
) -> dict[str, Any]:
    """Fit the mean and standard deviation of every feature column on the train split of the table at ``dataset_path``."""
    source = Path(dataset_path)
    if source.is_dir():
        raise DataError("Tabular featurizing reads one table file, not a folder")
    if report:
        report(10, f"Reading {source.name}")
    x, _, spec = load_tabular(source, config.target_column, "auto")
    val_idx, train_idx = split_indices(len(x), config.validation_split, config.seed)
    mean = x[train_idx].mean(axis=0)
    std = x[train_idx].std(axis=0)
    std[std == 0] = 1.0
    output_dir.mkdir(parents=True, exist_ok=True)
    file = output_dir / NORMALIZATION_FILE
    file.write_text(
        json.dumps(
            {
                "features": spec.features,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "fit_on": "train",
                "rows_fit": len(train_idx),
                "rows_held_out": len(val_idx),
                "validation_split": config.validation_split,
                "seed": config.seed,
            },
            indent=2,
        )
    )
    if report:
        report(100, "Fitted feature statistics")
    return {
        "output_path": dataset_path,
        "normalization_path": str(file),
        "stats": {"features": len(spec.features), "rows_fit": len(train_idx), "fit_on": "train"},
        "summary": f"mean and standard deviation of {len(spec.features)} features fitted on {len(train_idx)} train rows",
    }
