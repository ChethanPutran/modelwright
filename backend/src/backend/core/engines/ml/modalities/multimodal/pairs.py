"""The (image, prompt, answer) pairs a vision-language trainer reads, from either dataset format.

An ``image_text`` folder gives its pairs as they are. A ``multimodal`` folder gives one pair per example that has
exactly one image and no audio: the text parts, joined by new lines, become that row's prompt and the target is the
answer. An example of any other shape is refused with its line and signature, never skipped silently (the featurize
option ``multimodal_rows=one_image_and_text`` removes them beforehand).
"""

from __future__ import annotations

from pathlib import Path

from backend.core.engines.ml.modalities.image_text.data import Pair, PairError, read_pairs

from .data import Example, PartKind, accepts, read_examples

PROMPT_KEY = "prompt"  # key of Pair.extra that carries a row's own prompt


class NotTrainableError(PairError):
    """An example has parts the vision-language trainer cannot take."""


def kinds_trainable(kinds: list[str]) -> bool:
    """One image and any number of text parts: what a vision-language model takes."""
    return kinds.count(PartKind.IMAGE.value) == 1 and set(kinds) <= {PartKind.IMAGE.value, PartKind.TEXT.value}


def is_trainable(example: Example) -> bool:
    return kinds_trainable([part.kind.value for part in example.parts])


def to_pair(example: Example) -> Pair:
    """The pair of a trainable example; ``NotTrainableError`` for any other."""
    if not is_trainable(example):
        raise NotTrainableError(
            f"multimodal.jsonl line {example.line}: this row is {example.signature}, but a vision-language model takes one "
            "image and text parts. Audio needs a model that takes audio, which is not available yet; set the featurize "
            "option 'Rows kept' to 'One image and text' to drop such rows"
        )
    image = next(part.file for part in example.parts if part.kind is PartKind.IMAGE and part.file is not None)
    prompt = "\n".join(part.text for part in example.parts if part.kind is PartKind.TEXT)
    extra = {**example.extra, **({PROMPT_KEY: prompt} if prompt else {})}
    return Pair(image, example.target, example.split, extra)


def vlm_pairs(path: Path, split: str | None = None) -> list[Pair]:
    """The pairs of an ``image_text`` or ``multimodal`` dataset (of one ``split`` when given)."""
    if not accepts(path):
        return read_pairs(path, split)
    return [to_pair(example) for example in read_examples(path, split)]
