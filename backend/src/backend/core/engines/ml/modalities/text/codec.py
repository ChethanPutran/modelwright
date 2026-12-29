"""Text to token ids and back for graph language models: a tokenizer directory, or UTF-8 bytes when none is given.

A trained tokenizer is a directory ``AutoTokenizer.from_pretrained`` loads (the tokenization stage writes one); it is
read from disk only (``local_files_only``, never remote code). Without one, the byte codec maps each UTF-8 byte to its
value and adds three special ids, so a model can train on any text with no tokenizer step. A trained model keeps its
codec: ``save_codec`` copies the tokenizer directory next to the weights as ``tokenizer/`` and returns the value
``spec.json`` records under ``"tokenizer"`` (``"bytes"`` or ``"tokenizer"``); ``codec_of_model`` loads it back.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from backend.core.engines.ml.runtime import graph_runtime

BYTES = "bytes"
TOKENIZER_DIR = graph_runtime.TOKENIZER_DIR
BYTE_VALUES = 256


class CodecError(ValueError):
    """The tokenizer cannot be loaded, or lacks a token the program needs."""


class TokenCodec(Protocol):
    vocab_size: int
    eos_id: int | None
    mask_id: int | None
    pad_id: int | None
    special_ids: tuple[int, ...]

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


@dataclass
class ByteCodec:
    """UTF-8 bytes 0-255, then end of text (256), mask (257) and padding (258)."""

    vocab_size: int = BYTE_VALUES + 3
    eos_id: int | None = BYTE_VALUES
    mask_id: int | None = BYTE_VALUES + 1
    pad_id: int | None = BYTE_VALUES + 2
    special_ids: tuple[int, ...] = field(default=(BYTE_VALUES, BYTE_VALUES + 1, BYTE_VALUES + 2))
    source: str = BYTES

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if 0 <= i < BYTE_VALUES).decode("utf-8", errors="replace")


class TokenizerCodec:
    """A Hugging Face tokenizer directory (fast or slow), loaded from disk only."""

    def __init__(self, path: str | Path) -> None:
        from transformers import AutoTokenizer  # heavy: only when a tokenizer is used

        try:
            self.tokenizer: Any = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        except (OSError, ValueError) as exc:
            raise CodecError(f"Cannot load the tokenizer at {path}: {exc}") from exc
        tok = self.tokenizer
        self.source = str(path)
        self.vocab_size = len(tok)
        self.eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
        self.mask_id = tok.mask_token_id
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.eos_id
        self.special_ids = tuple(int(i) for i in tok.all_special_ids)

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids, skip_special_tokens=True))


def load_codec(path: str | Path | None) -> TokenCodec:
    """The tokenizer at ``path``, or the byte codec when ``path`` is empty or ``"bytes"``."""
    if not path or str(path) == BYTES:
        return ByteCodec()
    if not Path(path).is_dir():
        raise CodecError(f"No tokenizer directory at {path}; run a tokenization step or leave it empty for bytes")
    return TokenizerCodec(path)


def save_codec(codec: TokenCodec, out_dir: Path) -> str:
    """Keep the codec with a model; returns what ``spec.json`` records under ``"tokenizer"``."""
    if isinstance(codec, TokenizerCodec):
        target = out_dir / TOKENIZER_DIR
        shutil.rmtree(target, ignore_errors=True)
        codec.tokenizer.save_pretrained(str(target))
        return TOKENIZER_DIR
    return BYTES


def codec_of_model(model_dir: str | Path, spec: dict[str, Any]) -> TokenCodec:
    """The codec a trained graph language model was saved with."""
    saved = str(spec.get("tokenizer") or BYTES)
    return load_codec(BYTES if saved == BYTES else Path(model_dir) / saved)
