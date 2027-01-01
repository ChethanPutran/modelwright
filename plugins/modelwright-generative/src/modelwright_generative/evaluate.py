"""Score a picture generator (GAN, diffusion or flow matching) by the FID of pictures it makes against real ones.

Only unconditional models that draw pictures directly: a model that needs a condition, works on an autoencoder's codes
or makes clips or sounds is left to the built-in evaluations. The real pictures are resized to the model's size, and as
many pictures are generated as there are real ones (at most ``MOST``), from a fixed seed.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from backend.core.engines.ml.evaluation.evaluators import Evaluator
from backend.core.engines.ml.evaluation.fid import MIN_IMAGES, FidError, frechet_inception_distance, picture_files
from backend.core.engines.ml.runtime import graph_runtime
from modelwright_generative.generative import ddpm_sample, flow_sample

MOST = 1000
BATCH = 64
SEED = 0
GAN_PICTURES = "gan_image"  # the spec kind of a GAN over single pictures
SAMPLED_PICTURES = "_image"  # the same for the other programs, which name themselves first (``diffusion_image``)
CONDITIONS_FILE = "conditions.json"
SAMPLERS = ("diffusion.json", "flow_matching.json")


def _json(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def accepts(model_path: str) -> bool:
    folder = Path(model_path)
    spec = _json(folder / graph_runtime.SPEC_FILE)
    kind = str(spec.get("kind"))
    if not kind.endswith(SAMPLED_PICTURES) or (folder / CONDITIONS_FILE).exists():
        return False
    # A generator over codes keeps a copy of its autoencoder in a folder of its own.
    if any(child.is_dir() and (child / graph_runtime.SPEC_FILE).exists() for child in folder.iterdir()):
        return False
    return any((folder / name).exists() for name in SAMPLERS) or (kind == GAN_PICTURES and bool(spec.get("noise_dim")))


def _sample(folder: Path, model: Any, spec: dict[str, Any], n: int, seed: int) -> torch.Tensor:
    shape = [int(v) for v in spec["sample_shape"]]
    device = next(model.parameters()).device
    if diffusion := _json(folder / SAMPLERS[0]):
        betas = torch.linspace(diffusion["beta_start"], diffusion["beta_end"], diffusion["timesteps"]).to(device)
        return ddpm_sample(model, betas, shape, n, diffusion["x_first"], diffusion["int_t"], seed, device)
    if flow := _json(folder / SAMPLERS[1]):
        return flow_sample(
            model, shape, n, flow["steps"], flow["time_scale"], flow["x_first"], flow["int_t"], seed, device
        )
    noise = torch.randn(n, int(spec["noise_dim"]), generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        made: torch.Tensor = model(noise.to(device))
    return made


def _save(pixels: np.ndarray, path: Path) -> None:
    """``pixels`` ``[C, H, W]`` in [-1, 1] as a PNG."""
    cells = (np.clip((np.nan_to_num(pixels) + 1) / 2, 0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8)
    Image.fromarray(cells[:, :, 0] if cells.shape[2] == 1 else cells).convert("RGB").save(path)


def evaluate(
    model_path: str, dataset_path: str, report: Callable[[float, str], None], may_read: Callable[[str], bool]
) -> dict[str, Any]:
    folder, data = Path(model_path), Path(dataset_path)
    files = picture_files(data)[:MOST] if data.is_dir() else []
    if len(files) < MIN_IMAGES:
        raise FidError(f"Evaluating a picture generator needs a folder of at least {MIN_IMAGES} real pictures")
    report(5, f"Loading {model_path}")
    gm = graph_runtime.load(folder)
    channels, height, width = (int(v) for v in gm.spec["sample_shape"])
    with tempfile.TemporaryDirectory() as temp:
        real, made = Path(temp) / "reference", Path(temp) / "generated"
        real.mkdir()
        made.mkdir()
        for number, path in enumerate(files):
            with Image.open(path) as image:
                scaled = image.convert("L" if channels == 1 else "RGB").resize((width, height))
                scaled.convert("RGB").save(real / f"{number}.png")
        for start in range(0, len(files), BATCH):
            samples = _sample(folder, gm.model, gm.spec, min(BATCH, len(files) - start), SEED + start)
            for number, pixels in enumerate(samples.cpu().numpy(), start):
                _save(pixels, made / f"{number}.png")
            report(10 + 70 * min(len(files), start + BATCH) / len(files), "Generating pictures")
        report(85, "Comparing the Inception features")
        fid = round(frechet_inception_distance(made, real), 4)
    return {
        "metrics": {"fid": fid, "evaluated_samples": len(files)},
        "task": "image_generation",
        "learning_task": "image_generation",
        "sample_unit": "images",
        "samples": [],
        "classes": [],
        "model_path": model_path,
        "dataset_path": dataset_path,
        "split": "all",
        "summary": f"FID {fid} on {len(files)} pictures",
    }


EVALUATOR = Evaluator(id="image_generation", label="Picture generator (FID)", accepts=accepts, evaluate=evaluate)
