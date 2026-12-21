"""The image-text modality: reader, featurize stage, registry and the dataset explorer's view of it (D24 phase 2)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.store import DatasetStore
from backend.core.engines.ml.modalities import get_modality
from backend.core.engines.ml.modalities.data import DataError, load_dataset
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.modalities.image_text.data import PairError, accepts, read_pairs


def _image(path: Path, colour: tuple[int, int, int], size: tuple[int, int] = (16, 8), fmt: str = "PNG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format=fmt)
    path.write_bytes(buffer.getvalue())


def _dataset(root: Path, rows: list[dict[str, Any]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root


def _messy(root: Path) -> Path:
    _image(root / "images" / "red.png", (200, 0, 0))
    _image(root / "images" / "blue.bmp", (0, 0, 200), fmt="BMP")
    _image(root / "images" / "big.png", (0, 200, 0), size=(400, 200))
    (root / "images" / "broken.png").write_bytes(b"not an image")
    return _dataset(
        root,
        [
            {"image": "images/red.png", "caption": "  a red\n square  ", "split": "train", "source": "x"},
            {"image": "images/red.png", "caption": "a red square"},  # duplicate once whitespace is normalised
            {"image": "images/red.png", "caption": "red again"},
            {"image": "images/blue.bmp", "caption": "a blue square"},
            {"image": "images/big.png", "caption": "x" * 80},
            {"image": "images/broken.png", "caption": "broken"},
            {"image": "images/gone.png", "caption": "missing"},
            {"image": "../outside.png", "caption": "escapes"},
            {"image": "images/red.png", "caption": "   "},
        ],
    )


def test_image_text_is_featurizable_and_trainable_while_its_siblings_wait_for_a_trainer() -> None:
    modality = get_modality("image_text")
    assert modality.available and modality.trainable
    assert modality.featurize is not None and modality.load_dataset is None


def test_the_image_reader_leaves_an_image_text_folder_alone(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.image import data as image_data

    root = _messy(tmp_path / "pairs")
    assert accepts(root) and not image_data.accepts(root)
    with pytest.raises(DataError, match=r"not found or not supported|\[B, C, H, W\]"):
        load_dataset(root, "", "auto", [None, 3, 8, 8])


def test_read_pairs_returns_existing_images_and_refuses_bad_rows(tmp_path: Path) -> None:
    _image(tmp_path / "ok" / "images" / "a.png", (1, 2, 3))
    ok = _dataset(
        tmp_path / "ok",
        [
            {"image": "images/a.png", "caption": " hi ", "split": "val", "license": "mit"},
            {"image": "images/a.png", "caption": "yo"},
        ],
    )
    pairs = read_pairs(ok)
    assert [(p.caption, p.split) for p in pairs] == [("hi", "val"), ("yo", "train")]
    assert pairs[0].image.is_file() and pairs[0].extra == {"license": "mit"}
    assert [p.caption for p in read_pairs(ok, "val")] == ["hi"]
    with pytest.raises(PairError, match="no pairs in the 'test' split"):
        read_pairs(ok, "test")
    for bad, message in (
        ({"image": "images/none.png", "caption": "c"}, "missing or outside"),
        ({"image": "../x.png", "caption": "c"}, "missing or outside"),
        ({"image": "images/a.png", "caption": ""}, "caption is empty"),
    ):
        broken = _dataset(tmp_path / "bad", [bad])
        _image(broken / "images" / "a.png", (1, 2, 3))
        with pytest.raises(PairError, match=message):
            read_pairs(broken)
    (tmp_path / "bad" / "manifest.jsonl").write_text("{not json\n")
    with pytest.raises(PairError, match="line 1 is not JSON"):
        read_pairs(tmp_path / "bad")


def test_featurize_cleans_the_pairs_and_counts_what_it_dropped(tmp_path: Path) -> None:
    root = _messy(tmp_path / "raw")
    config = FeaturizeConfig(
        modality="image_text", max_image_side=100, max_caption_chars=40, validation_split=0.0, seed=3
    )
    result = get_modality("image_text").require("featurize")(str(root), tmp_path / "clean", config)
    stats = result["stats"]
    assert stats["pairs"] == 4 and stats["images"] == 3
    assert stats["dropped"] == {"duplicate": 1, "undecodable_image": 1, "missing_image": 2, "empty_caption": 1}
    pairs = read_pairs(tmp_path / "clean")
    assert [p.caption for p in pairs] == ["a red square", "red again", "a blue square", "x" * 40]
    assert pairs[0].extra["source"] == "x" and {p.split for p in pairs} == {"train"}
    sizes = {p.image.name: Image.open(p.image).size for p in pairs}
    assert max(max(s) for s in sizes.values()) <= 100 and (100, 50) in sizes.values()  # the 400x200 one shrank
    assert pairs[0].image == pairs[1].image  # one file for two captions
    assert "dropped" in result["summary"]


def test_split_is_by_image_deterministic_and_keeps_given_splits(tmp_path: Path) -> None:
    rows = []
    for i in range(40):
        _image(tmp_path / "raw" / "images" / f"{i}.png", (i * 5, 0, 0), size=(8 + i, 8))
        rows += [
            {"image": f"images/{i}.png", "caption": f"one {i}"},
            {"image": f"images/{i}.png", "caption": f"two {i}"},
        ]
    rows.append({"image": "images/0.png", "caption": "kept", "split": "test"})
    root = _dataset(tmp_path / "raw", rows)
    run = lambda out: get_modality("image_text").require("featurize")(
        str(root), tmp_path / out, FeaturizeConfig(modality="image_text", validation_split=0.25, seed=1)
    )
    first, second = run("a"), run("b")
    assert first["stats"]["splits"] == second["stats"]["splits"]
    by_image: dict[str, set[str]] = {}
    for p in read_pairs(tmp_path / "a"):
        if p.caption != "kept":
            by_image.setdefault(p.image.name, set()).add(p.split)
    assert all(len(s) == 1 for s in by_image.values())  # both captions of an image share a split
    assert {"train", "validation"} <= {next(iter(s)) for s in by_image.values()}
    assert first["stats"]["splits"]["test"] == 1


def test_featurize_refuses_an_empty_or_foreign_folder(tmp_path: Path) -> None:
    featurize = get_modality("image_text").require("featurize")
    config = FeaturizeConfig(modality="image_text")
    with pytest.raises(PairError, match="Not an image-text dataset"):
        featurize(str(tmp_path), tmp_path / "o", config)
    only_bad = _dataset(tmp_path / "bad", [{"image": "images/none.png", "caption": "c"}])
    (only_bad / "images").mkdir()
    with pytest.raises(PairError, match="No usable pairs"):
        featurize(str(only_bad), tmp_path / "o2", config)


def test_the_explorer_counts_pairs_and_lists_one_sample_per_image(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path / "uploads", 2**22)
    clean = tmp_path / "pairs"
    _image(clean / "images" / "a.png", (9, 9, 9))
    _image(clean / "images" / "b.png", (1, 1, 1))
    _dataset(
        clean,
        [
            {"image": "images/a.png", "caption": "first", "split": "train"},
            {"image": "images/a.png", "caption": "second", "split": "train"},
            {"image": "images/b.png", "caption": "third", "split": "test"},
        ],
    )

    def build(folder: Path) -> Path:
        import shutil

        return Path(shutil.copytree(clean, folder / "pairs"))

    meta = store.create("pairs", "default", build, {})
    assert meta["kind"] == "image_text"
    versions = explorer.family(store, meta["id"], "default")
    summary = explorer.summary(versions, meta)
    assert summary["item_count"] == 3 and summary["modality"] == "image_text"
    items = explorer.samples(meta, None)
    assert [(i["path"], i["label"], i["note"]) for i in items] == [
        ("images/a.png", "train", "first (+1 more)"),
        ("images/b.png", "test", "third"),
    ]
    assert explorer.samples(meta, "train") == []


# ---------------------------------------------------------------- video-text (same format, clips instead of images)


def _clip(path: Path, rgb: tuple[int, int, int], frames: int = 8, rate: int = 8) -> Path:
    import av
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.codec_context.width = stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(frames):
            arr = np.full((16, 16, 3), rgb, dtype=np.uint8) + i
            for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _video_rows(root: Path) -> Path:
    _clip(root / "videos" / "red.mp4", (200, 0, 0))
    _clip(root / "videos" / "blue.mp4", (0, 0, 200))
    _clip(root / "videos" / "long.mp4", (0, 200, 0), frames=80)  # 10 s at 8 fps
    (root / "videos" / "broken.mp4").write_bytes(b"not a video")
    (root / "videos" / "notes.txt").write_text("not a clip")
    return _dataset(
        root,
        [
            {"video": "videos/red.mp4", "caption": " a red\n clip ", "source": "x"},
            {"video": "videos/red.mp4", "caption": "a red clip"},  # duplicate after normalising
            {"video": "videos/red.mp4", "caption": "again red"},
            {"video": "videos/blue.mp4", "caption": "a blue clip", "split": "test"},
            {"video": "videos/long.mp4", "caption": "too long"},
            {"video": "videos/broken.mp4", "caption": "broken"},
            {"video": "videos/notes.txt", "caption": "not a video"},
            {"video": "videos/gone.mp4", "caption": "missing"},
            {"video": "videos/red.mp4", "caption": ""},
        ],
    )


def test_video_text_is_registered_featurizable_and_left_alone_by_the_other_readers(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.image.data import accepts as image_accepts
    from backend.core.engines.ml.modalities.video_text.data import accepts as video_accepts

    modality = get_modality("video_text")
    assert modality.available and not modality.trainable and modality.featurize is not None
    root = _video_rows(tmp_path / "raw")
    assert video_accepts(root) and not accepts(root)  # not an image-text dataset
    assert not image_accepts(root)  # the image folder reader leaves any manifest.jsonl folder alone


def test_video_text_featurize_drops_bad_rows_and_copies_clips_once(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.video_text.data import read_pairs as read_video_pairs

    root = _video_rows(tmp_path / "raw")
    config = FeaturizeConfig(modality="video_text", max_video_seconds=5, validation_split=0.0)
    result = get_modality("video_text").require("featurize")(str(root), tmp_path / "clean", config)
    stats = result["stats"]
    assert stats["pairs"] == 3 and stats["videos"] == 2
    assert stats["dropped"] == {
        "duplicate": 1,
        "too_long": 1,
        "undecodable_video": 2,
        "missing_video": 1,
        "empty_caption": 1,
    }
    pairs = read_video_pairs(tmp_path / "clean")
    assert [(p.caption, p.split) for p in pairs] == [
        ("a red clip", "train"),
        ("again red", "train"),
        ("a blue clip", "test"),
    ]
    assert pairs[0].video == pairs[1].video and pairs[0].video.suffix == ".mp4"
    assert pairs[0].extra["source"] == "x" and 0.5 < pairs[0].extra["duration"] < 2
    assert len(list((tmp_path / "clean" / "videos").iterdir())) == 2
    assert [p.caption for p in read_video_pairs(tmp_path / "clean", "test")] == ["a blue clip"]
    with pytest.raises(PairError, match="is missing, outside the dataset or not a video"):
        read_video_pairs(root)


def test_the_explorer_lists_video_text_pairs(tmp_path: Path) -> None:
    import shutil

    store = DatasetStore(tmp_path / "uploads", 2**22)
    clean = _video_rows(tmp_path / "raw")
    meta = store.create("clips", "default", lambda folder: Path(shutil.copytree(clean, folder / "clips")), {})
    assert meta["kind"] == "video_text"
    summary = explorer.summary(explorer.family(store, meta["id"], "default"), meta)
    assert summary["item_count"] == 9 and summary["modality"] == "video_text"
    items = explorer.samples(meta, None)
    assert items[0]["path"] == "videos/red.mp4" and items[0]["note"].endswith("(+3 more)")


# ---------------------------------------------------------------- audio-text and image-annotation


def _tone(path: Path, seconds: float, rate: int = 8000, hz: float = 440.0) -> Path:
    import wave

    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * rate)) / rate
    samples = (np.sin(2 * np.pi * hz * t) * 12000).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())
    return path


def _audio_rows(root: Path) -> Path:
    _tone(root / "audio" / "a.wav", 1.0)
    _tone(root / "audio" / "b.wav", 2.0, hz=880.0)
    _tone(root / "audio" / "long.wav", 12.0)
    (root / "audio" / "broken.wav").write_bytes(b"not audio")
    return _dataset(
        root,
        [
            {"audio": "audio/a.wav", "transcript": " hello\n world ", "language": "en"},
            {"audio": "audio/a.wav", "transcript": "hello world"},  # duplicate after normalising
            {"audio": "audio/a.wav", "transcript": "second take"},
            {"audio": "audio/b.wav", "transcript": "goodbye", "split": "test"},
            {"audio": "audio/long.wav", "transcript": "too long"},
            {"audio": "audio/broken.wav", "transcript": "broken"},
            {"audio": "audio/none.wav", "transcript": "missing"},
            {"audio": "audio/a.wav", "transcript": ""},
        ],
    )


def test_audio_text_is_cleaned_and_read(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.audio_text.data import accepts as audio_accepts
    from backend.core.engines.ml.modalities.audio_text.data import read_pairs as read_audio_pairs

    modality = get_modality("audio_text")
    assert modality.available and not modality.trainable
    root = _audio_rows(tmp_path / "raw")
    assert audio_accepts(root) and not accepts(root)
    result = modality.require("featurize")(
        str(root), tmp_path / "clean", FeaturizeConfig(modality="audio_text", max_audio_seconds=5, validation_split=0.0)
    )
    assert result["stats"]["pairs"] == 3 and result["stats"]["audios"] == 2
    assert result["stats"]["dropped"] == {
        "duplicate": 1,
        "too_long": 1,
        "undecodable_audio": 1,
        "missing_audio": 1,
        "empty_transcript": 1,
    }
    pairs = read_audio_pairs(tmp_path / "clean")
    assert [(p.transcript, p.split) for p in pairs] == [
        ("hello world", "train"),
        ("second take", "train"),
        ("goodbye", "test"),
    ]
    assert pairs[0].extra["language"] == "en" and pairs[0].extra["sample_rate"] == 8000
    assert 0.9 < pairs[0].extra["duration"] < 1.1 and pairs[0].audio == pairs[1].audio
    with pytest.raises(PairError, match="missing, outside the dataset or not audio"):
        read_audio_pairs(root)


def _annotated(root: Path) -> Path:
    _image(root / "images" / "a.png", (200, 0, 0), size=(200, 100))
    _image(root / "images" / "b.png", (0, 0, 200), size=(100, 100))
    _image(root / "images" / "c.png", (0, 200, 0), size=(60, 60))
    (root / "images" / "broken.png").write_bytes(b"no")
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "image": "images/a.png",
            "split": "train",
            "annotations": [
                {"label": " cat ", "bbox": [10, 10, 50, 40]},
                {"label": "dog", "bbox": [150, 60, 100, 100]},  # runs past the edge: clipped to 50x40
                {"label": "", "bbox": [0, 0, 5, 5]},  # no label
                {"label": "cat", "bbox": [1, 2, 3]},  # not four numbers
                {"label": "cat", "bbox": [500, 500, 5, 5]},  # entirely outside
                {"label": "cat", "bbox": [0, 0, 0, 5]},  # no width
            ],
        },
        {"image": "images/b.png", "annotations": [{"label": "dog", "bbox": [0, 0, 100, 100]}], "split": "test"},
        {"image": "images/b.png", "annotations": []},  # the same picture again
        {"image": "images/c.png", "annotations": []},  # a negative example, kept
        {"image": "images/broken.png", "annotations": []},
        {"image": "images/none.png", "annotations": []},
    ]
    (root / "annotations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root


def test_image_annotation_clips_boxes_scales_them_with_the_image_and_counts_drops(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.image_annotation.data import accepts as ann_accepts
    from backend.core.engines.ml.modalities.image_annotation.data import read_images

    modality = get_modality("image_annotation")
    assert modality.available and not modality.trainable
    root = _annotated(tmp_path / "raw")
    assert ann_accepts(root) and not accepts(root)
    result = modality.require("featurize")(
        str(root),
        tmp_path / "clean",
        FeaturizeConfig(modality="image_annotation", max_image_side=100, validation_split=0.0),
    )
    stats = result["stats"]
    assert stats["images"] == 3 and stats["boxes"] == 3 and stats["negatives"] == 1
    assert stats["classes"] == {"cat": 1, "dog": 2}
    assert stats["dropped"] == {
        "invalid_box": 3,
        "box_outside_image": 1,
        "duplicate_image": 1,
        "undecodable_image": 1,
        "missing_image": 1,
    }
    images = read_images(tmp_path / "clean")
    first = images[0]
    assert Image.open(first.image).size == (100, 50)  # 200x100 scaled by 0.5, the boxes with it
    assert [(b.label, b.x, b.y, b.width, b.height) for b in first.boxes] == [
        ("cat", 5.0, 5.0, 25.0, 20.0),
        ("dog", 75.0, 30.0, 25.0, 20.0),
    ]
    assert [(i.split, len(i.boxes)) for i in images] == [("train", 2), ("test", 1), ("train", 0)]
    assert [len(i.boxes) for i in read_images(tmp_path / "clean", "test")] == [1]


def test_read_images_refuses_malformed_rows(tmp_path: Path) -> None:
    from backend.core.engines.ml.modalities.image_annotation.data import read_images

    root = tmp_path / "d"
    _image(root / "images" / "a.png", (1, 2, 3))
    for row, message in (
        ({"image": "images/x.png", "annotations": []}, "missing or outside"),
        ({"image": "images/a.png", "annotations": "cat"}, "must be a list"),
        ({"image": "images/a.png", "annotations": [{"label": "c", "bbox": [0, 0, -1, 2]}]}, "needs a label and a bbox"),
        (
            {
                "image": "images/a.png",
                "width": 10,
                "height": 10,
                "annotations": [{"label": "c", "bbox": [5, 5, 10, 10]}],
            },
            "outside the 10x10 image",
        ),
    ):
        (root / "annotations.jsonl").write_text(json.dumps(row) + "\n")
        with pytest.raises(PairError, match=message):
            read_images(root)


def test_the_explorer_lists_audio_and_annotation_datasets(tmp_path: Path) -> None:
    import shutil

    store = DatasetStore(tmp_path / "uploads", 2**22)
    audio = _audio_rows(tmp_path / "araw")
    meta = store.create("speech", "default", lambda folder: Path(shutil.copytree(audio, folder / "speech")), {})
    assert meta["kind"] == "audio_text"
    items = explorer.samples(meta, None)
    assert items[0]["path"] == "audio/a.wav" and items[0]["note"].endswith("(+3 more)")
    boxed = _annotated(tmp_path / "braw")
    meta = store.create("boxes", "default", lambda folder: Path(shutil.copytree(boxed, folder / "boxes")), {})
    assert meta["kind"] == "image_annotation"
    summary = explorer.summary(explorer.family(store, meta["id"], "default"), meta)
    assert summary["item_count"] == 6 and summary["modality"] == "image_annotation"
    assert [i["note"] for i in explorer.samples(meta, None)][:2] == ["6 boxes: cat, dog", "1 box: dog (+1 more)"]
