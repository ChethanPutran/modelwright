"""Clips made from other clips: restored from a poor copy, and edited as a sentence says."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from first_party_plugins import registered
from model_studio.test_conditional_generation import _run, _template
from PIL import Image

from backend.core.engines.ml.modalities.data import DataError
from backend.core.features.samples.mp4 import encode_mp4


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-video"):
        yield


def _clip(row: int, colour: tuple[int, int, int]) -> bytes:
    frames = []
    for n in range(8):
        pixels = np.zeros((32, 32, 3), np.uint8)
        pixels[row : row + 10, 2 * n : 2 * n + 10] = colour
        frames.append(Image.fromarray(pixels))
    return encode_mp4(frames, 300_000)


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
