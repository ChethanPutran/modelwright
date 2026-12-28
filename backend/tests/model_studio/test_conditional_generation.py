"""Generators told what to make (``model_studio/conditions.py``): from a poor copy, from a source and an instruction,
from a label or numbers."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.conditions import Conditioned, degraded, psnr
from backend.core.engines.model_studio.templates import get_template
from backend.core.features.samples.mp4 import encode_mp4


def _run(program: str, package: dict[str, Any], data: Path, out: Path, **changes: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {"batch_size": 4, "num_epochs": 1, "learning_rate": 2e-3, "validation_split": 0.25}
    return run_program(
        ProgramParams(
            program=program,
            package=package,
            dataset_path=str(data),
            output_dir=str(out),
            device="cpu",
            **(settings | changes),
        )
    )


def _template(name: str) -> dict[str, Any]:
    template = get_template(name)
    assert template is not None
    return copy.deepcopy(template["package"])


def _clip(row: int, colour: tuple[int, int, int]) -> bytes:
    frames = []
    for n in range(8):
        pixels = np.zeros((32, 32, 3), np.uint8)
        pixels[row : row + 10, 2 * n : 2 * n + 10] = colour
        frames.append(Image.fromarray(pixels))
    return encode_mp4(frames, 300_000)


def _mlp(inputs: list[tuple[str, int]], out: int) -> dict[str, Any]:
    """``x``, ``t`` and conditions of the given widths, joined and sent through one hidden layer; the time stays a
    column of its own."""
    total = sum(width for _, width in inputs) + 1
    nodes: list[dict[str, Any]] = [
        {"id": "time", "op": "core.tensor.reshape@1", "params": {"shape": [1]}},
    ]
    edges = [{"src": "$in:t", "dst": "time:x"}]
    last = "time:out"
    for i, (name, _) in enumerate(inputs):
        nodes.append({"id": f"join{i}", "op": "core.math.concat@1", "params": {"dim": 1}})
        edges += [{"src": last, "dst": f"join{i}:a"}, {"src": f"$in:{name}", "dst": f"join{i}:b"}]
        last = f"join{i}:out"
    nodes += [
        {"id": "wide", "op": "core.nn.Linear@1", "params": {"in_features": total, "out_features": 64}},
        {"id": "act", "op": "core.act.SiLU@1", "params": {}},
        {"id": "head", "op": "core.nn.Linear@1", "params": {"in_features": 64, "out_features": out}},
    ]
    edges += [
        {"src": last, "dst": "wide:x"},
        {"src": "wide:out", "dst": "act:x"},
        {"src": "act:out", "dst": "head:x"},
        {"src": "head:out", "dst": "$out:velocity"},
    ]
    ports = [{"name": n, "type": {"dtype": "float32", "shape": ["B", w]}} for n, w in inputs]
    ports.insert(1, {"name": "t", "type": {"dtype": "float32", "shape": ["B"]}})
    return {
        "name": "conditional",
        "symbols": {"B": {"example": 4}},
        "submodels": {"model": {"definition": "Main"}},
        "definitions": {"Main": {"inputs": ports, "outputs": [{"name": "velocity"}], "nodes": nodes, "edges": edges}},
    }


def test_the_condition_decides_what_is_made(tmp_path: Path) -> None:
    """One number says where the points lie; after training, samples lie where their condition says."""
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(600):
        side = float(rng.choice([-2.0, 2.0]))
        rows.append({"side": [side], "target": [side + 0.1 * rng.normal(), -side + 0.1 * rng.normal()]})
    data = tmp_path / "points.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))
    package = _mlp([("x", 2), ("side", 1)], 2)
    out = tmp_path / "out"
    result = _run("flow_matching", package, data, out, num_epochs=30, batch_size=32, options={"time_scale": 1.0})
    assert result["conditions"] == ["side"] and result["data_kind"] == "flow_matching_records"

    from safetensors.torch import load_file

    from backend.core.engines.ml.runtime.graph_runtime import build_model
    from backend.core.engines.model_studio.generative import flow_sample

    model = build_model(out)
    model.load_state_dict(load_file(str(out / "weights.safetensors")))
    side = torch.tensor([[-2.0], [2.0]]).repeat(20, 1)
    made = flow_sample(
        Conditioned(model, ["x", "t", "side"], "x", "t", {"side": side}), [2], 40, 20, 1.0, device=torch.device("cpu")
    )
    assert (made[:, 0].sign() == side[:, 0].sign()).float().mean() > 0.95
    assert (made - torch.cat([side, -side], 1)).abs().mean() < 0.5


def test_a_poor_copy_is_smaller_and_noisy() -> None:
    x = np.zeros((2, 3, 8, 32, 32), np.float32)
    x[:, :, :, :16] = 0.8
    poor = degraded(x, 4, seed=0)
    assert poor.shape == x.shape and torch.equal(poor, degraded(x, 4, seed=0))
    assert 15 < psnr(poor, torch.from_numpy(x)) < 40 and psnr(torch.from_numpy(x), torch.from_numpy(x)) > 90
    for factor in (1, 3, 32):
        with pytest.raises(DataError, match="does not divide"):
            degraded(x, factor, 0)


def test_a_clip_is_restored_from_its_poor_copy(tmp_path: Path) -> None:
    folder = tmp_path / "clips" / "square"
    folder.mkdir(parents=True)
    for i in range(12):
        (folder / f"{i:02d}.mp4").write_bytes(_clip(4 + i, (230, 120, 20 * i)))
    out = tmp_path / "out"
    result = _run(
        "flow_matching", _template("video_enhancer"), tmp_path / "clips", out, options={"degrade": 4, "steps": 2}
    )
    assert result["conditions"] == ["source"] and result["source_psnr"] > 10 and "psnr" in result
    with Image.open(sorted((out / "pictures").glob("*.webp"))[-1]) as film:
        assert film.n_frames == 8
    assert json.loads((out / "conditions.json").read_text())["degrade"] == 4


def test_a_clip_is_edited_as_a_sentence_says(tmp_path: Path) -> None:
    (tmp_path / "videos").mkdir()
    rows = []
    for i in range(8):
        for name, colour in (("a", (200, 40, 40)), ("b", (40, 40, 200))):
            (tmp_path / "videos" / f"{i}{name}.mp4").write_bytes(_clip(4 + i, colour))
        rows.append({"video": f"videos/{i}a.mp4", "caption": "make it blue", "target": f"videos/{i}b.mp4"})
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    options = {"input_map": "source:video|instruction:caption", "steps": 2}
    out = tmp_path / "out"
    result = _run("diffusion", _template("video_editor"), tmp_path, out, options={**options, "timesteps": 4})
    assert result["conditions"] == ["source", "instruction"] and result["data_kind"] == "diffusion_video"
    saved = json.loads((out / "conditions.json").read_text())
    assert [i["encoding"] for i in saved["inputs"]] == ["clip", "text"] and "tokenizer" in saved

    with pytest.raises(DataError, match="no field 'after'"):
        _run(
            "flow_matching",
            _template("video_editor"),
            tmp_path,
            tmp_path / "b",
            options={**options, "target_field": "after"},
        )
    with pytest.raises(DataError, match="one condition, shaped like the sample"):
        _run("flow_matching", _template("video_editor"), tmp_path, tmp_path / "c", options={"degrade": 4})
