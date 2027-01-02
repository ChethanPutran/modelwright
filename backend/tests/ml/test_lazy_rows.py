"""Examples read when needed (ISS-0414): the same values as holding them, and the same trained model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from characterization import test_graph_trainer as graph
from PIL import Image
from safetensors.torch import load_file

from backend.core.engines.ml.modalities import lazy
from backend.core.engines.model_studio.trainer import train_graph


def test_rows_read_when_needed_are_the_rows_held(monkeypatch: pytest.MonkeyPatch) -> None:
    held = np.random.default_rng(0).random((9, 2, 3), dtype=np.float32)
    monkeypatch.setattr(lazy, "HELD_BYTES", 0)
    rows = lazy.stack(9, (2, 3), lambda i: held[i])

    assert isinstance(rows, lazy.ReadWhenNeeded) and (len(rows), rows.shape, rows.ndim) == (9, (9, 2, 3), 3)
    for key in (4, slice(2, 5), np.array([7, 0, 7])):
        np.testing.assert_array_equal(rows[key], held[key])
    np.testing.assert_array_equal(np.asarray(rows), held)
    np.testing.assert_array_equal(rows.reshape(9, -1), held.reshape(9, -1))
    for have, want in zip(lazy.moments(rows), lazy.moments(held), strict=True):
        np.testing.assert_allclose(have, want, rtol=1e-5)


def test_a_folder_of_images_read_when_needed_trains_the_same_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = graph._package(
        [3, 8, 8],
        [
            graph._node("flat", "core.tensor.Flatten@1"),
            graph._node("head", "core.nn.Linear@1", in_features=192, out_features=2),
        ],
        2,
    )
    data = graph._images(tmp_path / "images")
    results = {}
    for name, limit in (("held", lazy.HELD_BYTES), ("read", 0)):
        monkeypatch.setattr(lazy, "HELD_BYTES", limit)
        result = train_graph(graph._params(tmp_path, name, data, package=package, num_epochs=2))
        out = tmp_path / name
        results[name] = (result["history"], load_file(out / "weights.safetensors"), (out / "input_reference.json"))

    assert results["held"][0] == results["read"][0]
    for name, weights in results["held"][1].items():
        np.testing.assert_array_equal(weights.numpy(), results["read"][1][name].numpy())
    assert results["held"][2].read_text() == results["read"][2].read_text()


def test_a_gan_reads_its_pictures_when_needed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from modelwright_generative.gan import _load_real

    for i in range(3):
        Image.new("RGB", (6, 6), (40 * i, 0, 0)).save(tmp_path / f"{i}.png")
    held, _ = _load_real(tmp_path, [None, 3, 4, 4])
    monkeypatch.setattr(lazy, "HELD_BYTES", 0)
    read, _ = _load_real(tmp_path, [None, 3, 4, 4])

    assert isinstance(read, lazy.ReadWhenNeeded)
    np.testing.assert_array_equal(np.asarray(read), held)
