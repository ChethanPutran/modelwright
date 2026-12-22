"""Read a multimodal dataset (D24 §3.2): ``multimodal.jsonl`` with one example per line, plus the ``images/`` and
``audio/`` folders its parts use. An example is a list of typed parts and a target::

    {
        "parts": [{"type": "image", "file": "images/ab12.jpg"}, {"type": "text", "text": "What colour is the door?"}],
        "target": "red",
        "split": "train",
    }

``split`` and any other key (``source``, ``license``) are optional and kept as ``extra``. Files are relative to the
dataset folder and may not leave it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.audio_text.data import AUDIO_SUFFIXES
from backend.core.engines.ml.modalities.image_text.data import DEFAULT_SPLIT, PairError, image_file, read_rows

MULTIMODAL = "multimodal.jsonl"


class PartKind(StrEnum):
    IMAGE = "image"
    AUDIO = "audio"
    TEXT = "text"


@dataclass(frozen=True)
class Part:
    kind: PartKind
    file: Path | None = None  # an existing file inside the dataset folder (image and audio parts)
    text: str = ""  # the words of a text part


@dataclass(frozen=True)
class Example:
    line: int  # line number in multimodal.jsonl, for error messages
    parts: tuple[Part, ...]
    target: str
    split: str = DEFAULT_SPLIT
    extra: dict[str, Any] = field(default_factory=dict)  # source, license, ...

    @property
    def signature(self) -> str:
        """The part kinds of the example in sorted order, with a ``count x`` for repeats: ``image+text``, ``2x image+text``."""
        kinds = sorted(part.kind.value for part in self.parts)
        return "+".join(dict.fromkeys(f"{kinds.count(k)}x {k}" if kinds.count(k) > 1 else k for k in kinds))


def accepts(path: Path) -> bool:
    """True for a folder with ``multimodal.jsonl``."""
    return path.is_dir() and (path / MULTIMODAL).is_file()


def parse_part(root: Path, line: int, raw: Any) -> Part:
    """One part of a row; ``PairError`` (with the line) when its type, file or text is unusable."""
    if not isinstance(raw, dict):
        raise PairError(f"{MULTIMODAL} line {line}: a part is not a JSON object")
    try:
        kind = PartKind(str(raw.get("type")))
    except ValueError as exc:
        allowed = ", ".join(k.value for k in PartKind)
        raise PairError(f"{MULTIMODAL} line {line}: part type {raw.get('type')!r} is not one of {allowed}") from exc
    if kind is PartKind.TEXT:
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            raise PairError(f"{MULTIMODAL} line {line}: a text part has no text")
        return Part(kind, text=text.strip())
    file = image_file(root, raw.get("file"))
    if file is None:
        raise PairError(
            f"{MULTIMODAL} line {line}: {kind.value} file {raw.get('file')!r} is missing or outside the dataset"
        )
    if kind is PartKind.AUDIO and file.suffix.lower() not in AUDIO_SUFFIXES:
        raise PairError(
            f"{MULTIMODAL} line {line}: {file.name} is not an audio file ({', '.join(sorted(AUDIO_SUFFIXES))})"
        )
    return Part(kind, file=file)


def read_examples(path: Path, split: str | None = None) -> list[Example]:
    """Every example (of one ``split`` when given). A row with no parts, an unusable part or an empty target is an
    error: clean the dataset with the featurize stage first."""
    if not accepts(path):
        raise PairError(f"Not a multimodal dataset: {path} (a folder with {MULTIMODAL})")
    examples = []
    for number, row in read_rows(path, MULTIMODAL):
        raw_parts = row.get("parts")
        if not isinstance(raw_parts, list) or not raw_parts:
            raise PairError(f"{MULTIMODAL} line {number}: the row has no parts")
        parts = tuple(parse_part(path, number, raw) for raw in raw_parts)
        target = row.get("target")
        if not isinstance(target, str) or not target.strip():
            raise PairError(f"{MULTIMODAL} line {number}: the target is empty")
        row_split = str(row.get("split") or DEFAULT_SPLIT)
        if split is not None and row_split != split:
            continue
        extra = {k: v for k, v in row.items() if k not in ("parts", "target", "split")}
        examples.append(Example(number, parts, target.strip(), row_split, extra))
    if not examples:
        raise PairError(f"{path.name} has no examples" + (f" in the {split!r} split" if split else ""))
    return examples
