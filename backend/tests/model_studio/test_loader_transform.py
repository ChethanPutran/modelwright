"""The image loader transform compiled from a data pipeline's dataset.json (ISS-0157): normalisation in training,
evaluation and inference, and online augmentation on training batches only."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
from backend.core.engines.ml.modalities.image import loader_transform
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

IMAGENET = {"name": "imagenet", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
AUGMENT = {"hflip_p": 0.5, "rotation_degrees": 10.0, "jitter": {"brightness": 0.2, "contrast": 0.2}}


def _folder(root: Path) -> Path:
    rng = np.random.default_rng(2)
    for name, channel in (("red", 0), ("blue", 2)):
        (root / name).mkdir(parents=True)
        for i in range(8):
            arr = rng.integers(0, 60, size=(20, 20, 3), dtype=np.uint8)
            arr[..., channel] = 220
            Image.fromarray(arr).save(root / name / f"{i}.png")
    return root


def _package() -> dict[str, Any]:
    template = get_template("small_resnet_cnn")
    assert template is not None
    package = copy.deepcopy(template["package"])
    head = next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")
    head["params"]["out_features"] = 2
    return package


def test_the_transform_normalises_every_batch_and_augments_only_training_batches() -> None:
    transform = loader_transform.from_manifest({"normalisation": IMAGENET, "online_augment": AUGMENT}, 3)
    batch = torch.rand(16, 3, 8, 8)
    evaluation = transform(batch, train=False)
    expected = (batch - torch.tensor(IMAGENET["mean"])[None, :, None, None]) / torch.tensor(IMAGENET["std"])[
        None, :, None, None
    ]
    assert torch.allclose(evaluation, expected)
    first = transform(batch, train=True, generator=torch.Generator().manual_seed(0))
    again = transform(batch, train=True, generator=torch.Generator().manual_seed(0))
    other = transform(batch, train=True, generator=torch.Generator().manual_seed(1))
    assert torch.equal(first, again) and not torch.allclose(first, evaluation) and not torch.equal(first, other)


def test_grey_inputs_use_the_average_statistics_and_no_manifest_changes_nothing() -> None:
    grey = loader_transform.from_manifest({"normalisation": IMAGENET}, 1)
    assert len(grey.mean) == 1 and abs(grey.mean[0] - sum(IMAGENET["mean"]) / 3) < 1e-6
    plain = loader_transform.from_manifest({}, 3)
    batch = torch.rand(2, 3, 4, 4)
    assert torch.equal(plain(batch, train=True), batch)


def test_the_trainer_applies_the_manifest_and_inference_repeats_its_normalisation(tmp_path: Path) -> None:
    data = _folder(tmp_path / "imgs")
    (data / "dataset.json").write_text(json.dumps({"normalisation": IMAGENET, "online_augment": AUGMENT}))
    result = train_graph(
        GraphTrainingParams(
            package=_package(),
            dataset_path=str(data),
            output_dir=str(tmp_path / "out"),
            batch_size=8,
            num_epochs=2,
            learning_rate=3e-3,
        )
    )
    assert result["normalisation"] == {"mean": IMAGENET["mean"], "std": IMAGENET["std"]}
    assert result["online_augment"] == AUGMENT
    spec = json.loads((tmp_path / "out" / "spec.json").read_text())
    assert spec["mean"] == IMAGENET["mean"] and spec["std"] == IMAGENET["std"]

    gm = graph_runtime.load(tmp_path / "out")
    with Image.open(data / "red" / "0.png") as img:
        x = gm.image_array([img])
        raw = graph_runtime.image_array(img, spec["image_size"])
    expected = (raw - np.asarray(IMAGENET["mean"], np.float32)[:, None, None]) / np.asarray(
        IMAGENET["std"], np.float32
    )[:, None, None]
    assert np.allclose(x[0], expected, atol=1e-6)
    evaluated = evaluate_graph_model(str(tmp_path / "out"), str(data))
    assert evaluated["metrics"]["evaluated_samples"] > 0
