"""The point-cloud modality, as registered in `backend.core.engines.ml.modalities.MODALITIES`.

Input is a folder ``root/<class>/<cloud>`` of clouds as ``.npy`` (N x >=3), or text (``.xyz``, ``.txt``, ``.csv``,
``.pts``: one point per line, whitespace or comma separated, the first three numbers are x, y, z). The featurize
stage turns each cloud into one table row of rotation-invariant shape descriptors, so the tabular reader and any
tabular graph (MLP, trees) train on it with plain PyTorch, with no point-cloud library:

- the cloud is resampled to ``n_points`` points with the stage's seed (so a rerun gives the same table), centred and
  scaled into the unit sphere (the normalised cloud is also written as ``clouds/<class>/<cloud>.npy``);
- ``ext_*``: sorted bounding-box extents; ``eig_*``: eigenvalues of the covariance (largest first, normalised to sum 1)
  and the linearity, planarity and sphericity derived from them;
- ``r_mean``, ``r_std``, ``r_skew``: moments of the distance to the centroid; ``r_hist_*``: its histogram (the D1
  shape distribution), ``radial_bins`` bins over [0, 1].

A native point-cloud network (PointNet) reading the ``.npy`` clouds directly is TODO.md work.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig

CLOUD_SUFFIXES = {".npy", ".xyz", ".txt", ".csv", ".pts"}
MIN_POINTS = 4
MIN_CLASSES = 2
DIMS = 3  # x, y, z
PLANE = 2  # an array of points has two dimensions
_SEPARATORS = re.compile(r"[,\s;]+")


def read_cloud(path: Path) -> np.ndarray:
    """The cloud's points as an (N, 3) float array; DataError when the file is not a cloud."""
    try:
        if path.suffix.lower() == ".npy":
            points = np.load(path, allow_pickle=False)
        else:
            rows = []
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = [p for p in _SEPARATORS.split(line.strip()) if p]
                try:
                    values = [float(p) for p in parts[:3]]
                except ValueError:
                    continue  # a header or comment line
                if len(values) == DIMS:
                    rows.append(values)
            points = np.asarray(rows, dtype=np.float64)
    except (OSError, ValueError) as exc:
        raise DataError(f"{path.name} cannot be read as a point cloud: {exc}") from exc
    if points.ndim != PLANE or points.shape[1] < DIMS or points.shape[0] < MIN_POINTS:
        raise DataError(f"{path.name} needs at least {MIN_POINTS} points with x, y, z (found shape {points.shape})")
    points = points[:, :3].astype(np.float64)
    if not np.isfinite(points).all():
        raise DataError(f"{path.name} has NaN or infinite coordinates")
    return np.asarray(points)


def cloud_files(root: Path) -> list[tuple[Path, str]]:
    """(file, class) pairs under ``root/<class>/``; at least two classes."""
    if not root.is_dir():
        raise DataError(f"Point-cloud folder not found: {root} (expected root/<class>/<cloud>.npy)")
    items = [
        (f, d.name)
        for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        for f in sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in CLOUD_SUFFIXES)
    ]
    classes = {c for _, c in items}
    if not items:
        raise DataError(f"{root} has no point clouds (expected root/<class>/<cloud>.npy or .xyz)")
    if len(classes) < MIN_CLASSES:
        raise DataError(f"{root} needs at least {MIN_CLASSES} class folders of point clouds (found {len(classes)})")
    return items


def normalise(points: np.ndarray, n_points: int, rng: np.random.Generator) -> np.ndarray:
    """``n_points`` points (sampled with replacement only when the cloud is smaller), centred, radius 1."""
    pick = rng.choice(len(points), size=n_points, replace=len(points) < n_points)
    sample = points[np.sort(pick)]
    sample = sample - sample.mean(axis=0)
    radius = float(np.linalg.norm(sample, axis=1).max())
    return np.asarray(sample / radius if radius > 0 else sample)


def describe(cloud: np.ndarray, radial_bins: int) -> dict[str, float]:
    """The rotation-invariant descriptors of a normalised cloud (see the module docstring)."""
    extents = np.sort(cloud.max(axis=0) - cloud.min(axis=0))[::-1]
    eigen = np.sort(np.clip(np.linalg.eigvalsh(np.cov(cloud.T)), 0, None))[::-1]
    eigen = eigen / eigen.sum() if eigen.sum() > 0 else eigen
    radius = np.linalg.norm(cloud, axis=1)
    std = float(radius.std())
    skew = float(((radius - radius.mean()) ** 3).mean() / std**3) if std > 0 else 0.0
    hist, _ = np.histogram(radius, bins=radial_bins, range=(0.0, 1.0))
    out: dict[str, float] = {f"ext_{i}": float(v) for i, v in enumerate(extents)}
    out.update({f"eig_{i}": float(v) for i, v in enumerate(eigen)})
    out.update(linearity=float(eigen[0] - eigen[1]), planarity=float(eigen[1] - eigen[2]), sphericity=float(eigen[2]))
    out.update(r_mean=float(radius.mean()), r_std=std, r_skew=skew)
    out.update({f"r_hist_{i}": float(v) / len(radius) for i, v in enumerate(hist)})
    return out


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for point clouds: a ``features.csv`` of descriptors plus the normalised ``.npy`` clouds."""
    report = report or (lambda p, m: None)
    root = Path(dataset_path)
    items = cloud_files(root)
    rng = np.random.default_rng(config.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for i, (file, label) in enumerate(items):
        cloud = normalise(read_cloud(file), config.n_points, rng)
        target = (output_dir / "clouds" / label / file.relative_to(root / label)).with_suffix(".npy")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, cloud.astype(np.float32))
        rows.append({"file": file.relative_to(root).as_posix(), **describe(cloud, config.radial_bins), "label": label})
        counts[label] = counts.get(label, 0) + 1
        report(5 + 90 * (i + 1) / len(items), f"Cloud {i + 1}/{len(items)}")
    out_path = output_dir / "features.csv"
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    features = [k for k in rows[0] if k not in ("file", "label")]
    return {
        "output_path": str(out_path),
        "stats": {"clouds": len(items), "classes": counts, "n_points": config.n_points, "features": len(features)},
        "summary": f"{len(items)} point clouds in {len(counts)} classes as {len(features)} shape descriptors",
    }


POINT_CLOUD = Modality(name="point_cloud", label="Point cloud", featurize=featurize)
