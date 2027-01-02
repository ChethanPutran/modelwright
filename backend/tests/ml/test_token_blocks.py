"""A corpus packed into blocks on disk (ISS-0414): the same blocks as packing it in memory."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import pytest

from backend.core.engines.ml.modalities.text import token_blocks
from backend.core.engines.ml.modalities.text.corpus import load_texts
from backend.core.engines.ml.modalities.text.token_blocks import pack
from backend.core.engines.ml.modalities.text.trainer import corpus


def _encode(texts: list[str]) -> list[list[int]]:
    return [[len(word) for word in text.split()] for text in texts]


def test_blocks_run_on_across_texts_and_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(token_blocks, "TEXTS_AT_A_TIME", 2)
    with tempfile.TemporaryFile() as file:
        blocks, count = pack(iter(["a bb ccc", "dddd", "ee f"]), _encode, [0], 4, 9, file)

    assert count == 9 and len(blocks) == 2
    assert blocks[0] == {"input_ids": [1, 2, 3, 0], "attention_mask": [1, 1, 1, 1]}
    assert blocks[:]["input_ids"] == [[1, 2, 3, 0], [4, 0, 2, 1]]
    with pytest.raises(IndexError):
        blocks[2]


def test_a_short_corpus_is_padded_and_an_empty_one_has_no_block() -> None:
    with tempfile.TemporaryFile() as file:
        short, count = pack(["a"], _encode, [], 3, 9, file)
    assert (count, short[0]["input_ids"]) == (3, [1, 9, 9])
    empty, none = pack([], _encode, [], 3, 9, io.BytesIO())
    assert (len(empty), none) == (0, 0)


def test_the_split_of_a_corpus_is_read_not_held(tmp_path: Path) -> None:
    text = "\n\n".join(f"paragraph number {i} of the corpus\nand its second line" for i in range(10))
    (tmp_path / "corpus.txt").write_text(text, encoding="utf-8")

    train, val = corpus(str(tmp_path / "corpus.txt"), None, 0.2)

    every = load_texts(tmp_path / "corpus.txt")
    assert len(every) == 10
    assert (list(val), list(train)) == (every[:2], every[2:])
    assert list(train) == every[2:]  # read again, the same
