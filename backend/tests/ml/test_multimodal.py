"""The multimodal dataset of typed parts (D24 phase 7): reader, featurize, trainable pairs, per-row prompts in the
VLM trainer, evaluation, and the dataset explorer. Tiny model built from config, no downloads, CPU."""

from __future__ import annotations

import json
import re
import shutil
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import registered, use
from PIL import Image

from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.ml.backends import backend_for
from backend.core.engines.ml.evaluation.vlm_model import evaluate_vlm
from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.modalities.image_text.data import PairError
from backend.core.engines.ml.modalities.image_text.data import accepts as image_text_accepts
from backend.core.engines.ml.modalities.image_text.vlm import PairBatcher, VLMTrainingParams
from backend.core.engines.ml.modalities.multimodal.data import MULTIMODAL, accepts, read_examples
from backend.core.engines.ml.modalities.multimodal.pairs import NotTrainableError, vlm_pairs
from backend.core.engines.ml.tasks import check_task
from backend.core.pipeline.engine import stage_catalog

from .vlm_fixtures import CAPTIONS, COLOURS, build_tiny_vlm

use("modelwright-vision")
from modelwright_vision.trainer import train_vlm


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-vision"):
        yield


def _image(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (40, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, rgb).save(path)


def _tone(path: Path, seconds: float, rate: int = 8000) -> Path:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * rate)) / rate
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.sin(2 * np.pi * 440 * t) * 12000).astype("<i2").tobytes())
    return path


def _write(root: Path, rows: list[dict[str, Any]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / MULTIMODAL).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root


def _image_part(name: str) -> dict[str, str]:
    return {"type": "image", "file": f"images/{name}.png"}


def _text(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def question_set(root: Path, repeats: int = 3) -> Path:
    """Coloured squares asked "what is in this image?" and, for the first, a second question as well."""
    rows = []
    for name, rgb in COLOURS.items():
        for i in range(repeats):
            _image(root / "images" / f"{name}{i}.png", rgb, (40 + i, 30))
            split = "validation" if name in ("green", "black") and i == 0 else "train"
            rows.append(
                {
                    "parts": [_image_part(f"{name}{i}"), _text("describe this image briefly.")],
                    "target": CAPTIONS[name],
                    "split": split,
                }
            )
    return _write(root, rows)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_vlm(tmp_path_factory.mktemp("tiny-vlm"))


# --- the reader ----------------------------------------------------------------------------------------------------


def test_a_multimodal_folder_is_read_in_part_order_and_is_not_taken_for_image_text(tmp_path: Path) -> None:
    _image(tmp_path / "images" / "a.png", (9, 9, 9))
    _tone(tmp_path / "audio" / "q.wav", 1.0)
    root = _write(
        tmp_path,
        [
            {
                "parts": [{"type": "audio", "file": "audio/q.wav"}, _image_part("a"), _text(" what is said? ")],
                "target": " red door ",
                "license": "CC0",
            }
        ],
    )
    assert accepts(root) and not image_text_accepts(root)
    example = read_examples(root)[0]
    assert [p.kind.value for p in example.parts] == ["audio", "image", "text"]
    assert example.parts[2].text == "what is said?" and example.target == "red door"
    assert example.signature == "audio+image+text" and example.split == "train" and example.extra == {"license": "CC0"}


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"parts": [], "target": "x"}, "has no parts"),
        ({"target": "x"}, "has no parts"),
        ({"parts": [{"type": "video", "file": "images/a.png"}], "target": "x"}, "not one of image, audio, text"),
        ({"parts": [_image_part("a")], "target": " "}, "target is empty"),
        ({"parts": [{"type": "text", "text": " "}], "target": "x"}, "text part has no text"),
        ({"parts": [{"type": "image", "file": "../a.png"}], "target": "x"}, "missing or outside"),
        ({"parts": [{"type": "audio", "file": "images/a.png"}], "target": "x"}, "not an audio file"),
        ({"parts": ["image"], "target": "x"}, "not a JSON object"),
    ],
)
def test_the_reader_names_the_line_and_the_problem(tmp_path: Path, row: dict[str, Any], message: str) -> None:
    _image(tmp_path / "images" / "a.png", (1, 1, 1))
    _image(tmp_path.parent / "a.png", (1, 1, 1))  # a real file outside the dataset
    root = _write(tmp_path, [{"parts": [_image_part("a")], "target": "fine"}, row])
    with pytest.raises(PairError, match=rf"line 2: .*{message}"):
        read_examples(root)


def test_a_split_filter_and_an_empty_dataset(tmp_path: Path) -> None:
    root = question_set(tmp_path)
    assert len(read_examples(root, "validation")) == 2
    with pytest.raises(PairError, match="no examples in the 'test' split"):
        read_examples(root, "test")


# --- featurize -----------------------------------------------------------------------------------------------------


def _messy(root: Path) -> Path:
    _image(root / "images" / "a.png", (200, 0, 0), (900, 600))
    _image(root / "images" / "b.png", (0, 0, 200))
    (root / "images" / "broken.png").write_bytes(b"not an image")
    _tone(root / "audio" / "q.wav", 1.0)
    _tone(root / "audio" / "long.wav", 12.0)
    (root / "audio" / "broken.wav").write_bytes(b"not audio")
    audio = {"type": "audio", "file": "audio/q.wav"}
    return _write(
        root,
        [
            {"parts": [_image_part("a"), _text(" what\ncolour? ")], "target": "red", "source": "s1"},
            {"parts": [_image_part("a"), _text("what colour?")], "target": "red"},  # duplicate once normalised
            {"parts": [_image_part("a"), _text("which shape?")], "target": "a rectangle"},  # same image, new question
            {"parts": [_image_part("b"), audio, _text("what is said?")], "target": "blue"},
            {"parts": [_image_part("b")], "target": ""},
            {"parts": [], "target": "x"},
            {"parts": [_image_part("broken")], "target": "x"},
            {"parts": [{"type": "image", "file": "images/none.png"}], "target": "x"},
            {"parts": [{"type": "audio", "file": "audio/long.wav"}, _text("q")], "target": "x"},
            {"parts": [{"type": "audio", "file": "audio/broken.wav"}, _text("q")], "target": "x"},
            {"parts": [{"type": "radar"}], "target": "x"},
            {"parts": [_image_part("b"), _text(" ")], "target": "x"},
        ],
    )


def test_featurize_cleans_every_part_by_its_own_rules_and_counts_what_it_drops(tmp_path: Path) -> None:
    featurize = get_modality("multimodal").require("featurize")
    config = FeaturizeConfig(
        modality="multimodal", max_image_side=256, max_audio_seconds=5, validation_split=0.5, seed=1
    )
    result = featurize(str(_messy(tmp_path / "raw")), tmp_path / "clean", config)
    stats = result["stats"]
    assert stats["examples"] == 3 and stats["signatures"] == {"image+text": 2, "audio+image+text": 1}
    assert stats["dropped"] == {
        "duplicate": 1,
        "empty_target": 1,
        "no_parts": 1,
        "undecodable_image": 1,
        "missing_image": 1,
        "audio_too_long": 1,
        "undecodable_audio": 1,
        "bad_part": 1,
        "empty_text": 1,
    }
    assert stats["images"] == 2 and stats["audio_clips"] == 1 and "9 rows dropped" in result["summary"]
    clean = Path(result["output_path"])
    examples = read_examples(clean)  # the output is a valid dataset
    assert [e.target for e in examples] == ["red", "a rectangle", "blue"] and examples[0].parts[
        1
    ].text == "what colour?"
    assert examples[0].extra == {"source": "s1"}
    big = next(p.file for p in examples[0].parts if p.file)
    assert max(Image.open(big).size) == 256  # scaled down
    assert len(list((clean / "images").iterdir())) == 2 and len(list((clean / "audio").iterdir())) == 1
    assert examples[0].split == examples[1].split  # one image never sits in two splits


def test_the_trainable_rows_option_drops_what_a_vision_language_model_cannot_take(tmp_path: Path) -> None:
    featurize = get_modality("multimodal").require("featurize")
    config = FeaturizeConfig(modality="multimodal", multimodal_rows="one_image_and_text")
    result = featurize(str(_messy(tmp_path / "raw")), tmp_path / "clean", config)
    # the default 30 s limit keeps the 12 s clip, so both audio rows are dropped as not trainable
    assert result["stats"]["examples"] == 2 and result["stats"]["dropped"]["not_trainable"] == 2
    assert len(vlm_pairs(Path(result["output_path"]))) == 2  # and the trainer accepts the output


def test_featurize_refuses_a_foreign_folder_and_one_with_nothing_usable(tmp_path: Path) -> None:
    featurize = get_modality("multimodal").require("featurize")
    config = FeaturizeConfig(modality="multimodal")
    with pytest.raises(PairError, match="Not a multimodal dataset"):
        featurize(str(tmp_path), tmp_path / "o", config)
    bad = _write(tmp_path / "bad", [{"parts": [], "target": "x"}])
    with pytest.raises(PairError, match="No usable examples"):
        featurize(str(bad), tmp_path / "o2", config)


# --- the trainable pairs -------------------------------------------------------------------------------------------


def test_text_parts_become_the_rows_prompt_and_other_shapes_are_refused_with_their_line(tmp_path: Path) -> None:
    _image(tmp_path / "images" / "a.png", (1, 1, 1))
    _tone(tmp_path / "audio" / "q.wav", 1.0)
    root = _write(
        tmp_path,
        [
            {"parts": [_text("first"), _image_part("a"), _text("second")], "target": "t"},
            {"parts": [_image_part("a")], "target": "no prompt"},
        ],
    )
    first, second = vlm_pairs(root)
    assert first.extra["prompt"] == "first\nsecond" and first.caption == "t" and first.image.name == "a.png"
    assert "prompt" not in second.extra
    for parts, signature in (
        ([{"type": "audio", "file": "audio/q.wav"}, _image_part("a")], "audio+image"),
        ([_image_part("a"), _image_part("a")], "2x image"),
        ([_text("only text")], "text"),
    ):
        broken = _write(tmp_path / "broken", [{"parts": parts, "target": "t"}])
        shutil.copytree(tmp_path / "images", broken / "images", dirs_exist_ok=True)
        shutil.copytree(tmp_path / "audio", broken / "audio", dirs_exist_ok=True)
        with pytest.raises(NotTrainableError, match=rf"line 1: this row is {re.escape(signature)},"):
            vlm_pairs(broken)


def test_an_image_text_folder_still_reads_as_before(tmp_path: Path) -> None:
    from .vlm_fixtures import build_pairs

    assert len(vlm_pairs(build_pairs(tmp_path / "plain"), "train")) == 10


# --- training and evaluation ---------------------------------------------------------------------------------------


def test_the_registries_know_multimodal_training() -> None:
    assert backend_for("multimodal", "image_captioning").name == "hf-vlm"
    check_task("multimodal", "image_captioning")
    assert get_modality("multimodal").trainable


def test_each_row_is_trained_on_its_own_prompt_with_loss_on_the_target_only(tiny: Path, tmp_path: Path) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    _image(tmp_path / "images" / "red0.png", COLOURS["red"])
    _image(tmp_path / "images" / "blue0.png", COLOURS["blue"])
    root = _write(
        tmp_path,
        [
            {"parts": [_image_part("red0"), _text("describe this image briefly.")], "target": CAPTIONS["red"]},
            {"parts": [_image_part("blue0")], "target": CAPTIONS["blue"]},  # the run's prompt
        ],
    )
    processor = AutoProcessor.from_pretrained(str(tiny))
    model = AutoModelForImageTextToText.from_pretrained(str(tiny))
    pairs = vlm_pairs(root)
    batch = PairBatcher(processor, model, "a different default prompt", 32).batch(pairs)
    for row, pair in enumerate(pairs):
        kept = batch["input_ids"][row][batch["labels"][row] != -100]
        assert processor.tokenizer.decode(kept).replace(" ", "") == f"{pair.caption}</s>".replace(" ", "")
    ids = [processor.tokenizer.decode(r[batch["attention_mask"][i] == 1]) for i, r in enumerate(batch["input_ids"])]
    squeezed = [i.replace(" ", "") for i in ids]
    assert "describethisimagebriefly." in squeezed[0] and squeezed[1].startswith(
        "<|user|><image><image><image><image>adifferent"
    )


def test_a_multimodal_dataset_trains_stops_clean_and_is_scored_per_prompt(tiny: Path, tmp_path: Path) -> None:
    root = question_set(tmp_path / "data")
    out = tmp_path / "out"
    params = VLMTrainingParams(
        dataset_path=str(root),
        output_dir=str(out),
        model_name=str(tiny),
        max_steps=6,
        num_epochs=3,
        batch_size=2,
        learning_rate=5e-3,
        device="cpu",
        validation_split=0,
        max_new_tokens=6,
        warmup_ratio=0.0,
    )
    result = train_vlm(params)
    assert result["pairs"] == {"train": 10, "validation": 2}
    losses = [h["loss"] for h in result["history"]]
    assert losses[-1] < losses[0]

    # the same picture asked a second question is a second item, scored against its own reference
    rows = [json.loads(line) for line in (root / MULTIMODAL).read_text().splitlines()]
    rows.append({"parts": [_image_part("green0"), _text("what shape?")], "target": "a square", "split": "validation"})
    _write(root, rows)
    scored = evaluate_vlm(str(out), str(root), batch_size=2, max_new_tokens=6)
    assert scored["split"] == "validation" and scored["metrics"]["images"] == 3
    assert {s["prompt"] for s in scored["samples"]} == {"describe this image briefly.", "what shape?"}


def test_training_refuses_a_dataset_with_an_audio_part(tiny: Path, tmp_path: Path) -> None:
    root = question_set(tmp_path / "data")
    _tone(root / "audio" / "q.wav", 1.0)
    rows = [json.loads(line) for line in (root / MULTIMODAL).read_text().splitlines()]
    rows.append({"parts": [{"type": "audio", "file": "audio/q.wav"}, _image_part("red0")], "target": "x"})
    _write(root, rows)
    params = VLMTrainingParams(
        dataset_path=str(root), output_dir=str(tmp_path / "out"), model_name=str(tiny), device="cpu"
    )
    with pytest.raises(NotTrainableError, match="audio\\+image"):
        train_vlm(params)


# --- the catalog and the explorer ----------------------------------------------------------------------------------


def test_a_row_with_several_text_parts_is_trainable_and_one_with_two_images_is_not() -> None:
    from backend.core.engines.ml.modalities.multimodal.pairs import kinds_trainable

    assert (
        kinds_trainable(["image", "text", "text"]) and kinds_trainable(["text", "image"]) and kinds_trainable(["image"])
    )
    assert not kinds_trainable(["image", "image", "text"]) and not kinds_trainable(["text"])
    assert not kinds_trainable(["audio", "image"])


def test_the_featurize_stage_offers_the_multimodal_option_for_this_data_type_only() -> None:
    fields = _featurize_stage()["fields"]
    rows_kept = next(f for f in fields if f["key"] == "multimodal_rows")
    assert rows_kept["showWhen"] == {"modality": ["multimodal"]} and rows_kept["default"] == "all"
    assert {o["value"] for o in rows_kept["options"]} == {"all", "one_image_and_text"}
    clip = next(f for f in fields if f["key"] == "max_audio_seconds" and "multimodal" in f["showWhen"]["modality"])
    assert "multimodal" in clip["showWhen"]["modality"]


def _featurize_stage() -> dict[str, Any]:
    return next(s for s in stage_catalog.stage_catalog() if s["id"] == "featurize")


def test_the_explorer_lists_multimodal_examples_by_their_first_image(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path / "uploads", 2**22)
    source = tmp_path / "mm"
    _image(source / "images" / "a.png", (9, 9, 9))
    _tone(source / "audio" / "q.wav", 1.0)
    _write(
        source,
        [
            {"parts": [_text("what colour?"), _image_part("a")], "target": "grey", "split": "train"},
            {"parts": [{"type": "audio", "file": "audio/q.wav"}], "target": "a tone"},
            {"parts": [_text("no media")], "target": "skipped"},
        ],
    )
    meta = store.create("mm", "default", lambda folder: Path(shutil.copytree(source, folder / "mm")), {})
    assert meta["kind"] == "multimodal"
    summary = explorer.summary(explorer.family(store, meta["id"], "default"), meta)
    assert summary["item_count"] == 2 and summary["modality"] == "multimodal"
    notes = {item["path"]: item["note"] for item in explorer.samples(meta, None)}
    assert notes == {"images/a.png": "[image+text] what colour? -> grey", "audio/q.wav": "[audio] a tone"}
