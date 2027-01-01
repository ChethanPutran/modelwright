"""Fréchet Inception Distance (Heusel et al., 2017) of two folders of pictures, through ``torch-fidelity``.

Both sets are described by the mean and covariance of Inception-v3 features; FID is the distance between the two
Gaussians (0 = the same, lower is better). With a few hundred pictures it is biased upwards, so compare FIDs counted on
the same number of pictures. torch-fidelity comes with the Generative plugin and downloads the Inception weights
(about 95 MB) the first time it is used. torch-fidelity loads that file as a full pickle, so it is first fetched and
read here as weights only, with its hash checked: a file that holds anything but tensors never reaches it (ISS-0003).
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.image.data import IMAGE_SUFFIXES

logger = logging.getLogger(__name__)

BATCH = 64
MIN_IMAGES = 2  # a covariance needs two
EXTRACTOR_OPTIONS: dict[str, Any] = {}  # another feature extractor (tests: Inception's weights are a download)


def _check_weights() -> None:
    """Fetch torch-fidelity's Inception weights into torch's cache, and refuse a file that is not plain weights."""
    from torch.hub import load_state_dict_from_url
    from torch_fidelity.feature_extractor_inceptionv3 import URL_INCEPTION_V3

    load_state_dict_from_url(
        URL_INCEPTION_V3, map_location="cpu", check_hash=True, weights_only=True, progress=False
    )


class FidError(ValueError):
    """The pictures cannot be compared."""


def picture_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _sizes(files: list[Path]) -> set[tuple[int, int]]:
    from PIL import Image

    sizes = set()
    for path in files:
        try:
            with Image.open(path) as image:  # reads the header only
                sizes.add(image.size)
        except OSError as exc:
            raise FidError(f"{path.name} is not a readable picture: {exc}") from exc
    return sizes


def frechet_inception_distance(generated: Path, reference: Path) -> float:
    """The FID of the pictures under ``generated`` against those under ``reference``."""
    sets = {"generated": picture_files(generated), "reference": picture_files(reference)}
    for name, files in sets.items():
        if len(files) < MIN_IMAGES:
            raise FidError(f"FID needs at least {MIN_IMAGES} {name} pictures; found {len(files)}")
    try:
        import torch
        from torch_fidelity import calculate_metrics
    except ImportError as exc:
        raise FidError("FID needs torch-fidelity, which the Generative plugin installs") from exc
    # Pictures of different sizes cannot share a batch.
    batch = BATCH if len(_sizes(sets["generated"]) | _sizes(sets["reference"])) == 1 else 1
    try:
        if "feature_extractor" not in EXTRACTOR_OPTIONS:
            _check_weights()
        found = calculate_metrics(
            input1=str(generated),
            input2=str(reference),
            fid=True,
            cuda=torch.cuda.is_available(),
            batch_size=batch,
            samples_find_deep=True,
            cache=False,
            verbose=False,
            **EXTRACTOR_OPTIONS,
        )
    except (OSError, RuntimeError, ValueError, AssertionError, pickle.UnpicklingError) as exc:  # offline, bad file
        logger.warning("FID failed", exc_info=True)
        raise FidError(f"FID could not be computed: {exc}") from exc
    return max(0.0, float(found["frechet_inception_distance"]))
