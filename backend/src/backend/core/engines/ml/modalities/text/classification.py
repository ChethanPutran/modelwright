"""Labelled text for graph models: a text column of a CSV / JSONL / Parquet table as int64 token ids ``[N, T]``.

Texts are encoded with a ``TokenCodec`` (the step's tokenizer, or UTF-8 bytes), cut to ``T`` tokens and padded on the
right with the codec's padding id. The text column is the first of ``TEXT_FIELDS`` the table has, else its only text
column besides the target; the target is ``target`` or the last column. ``spec.text`` records the length, the padding id
and (once saved) the tokenizer, so inference encodes the same way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.core.engines.ml.modalities.data import MIN_ROWS, DataError, DataSpec
from backend.core.engines.ml.modalities.tabular.data import MAX_AUTO_CLASSES, read_table
from backend.core.engines.ml.modalities.text.codec import TokenCodec
from backend.core.engines.ml.modalities.text.corpus import TEXT_FIELDS
from backend.core.engines.ml.runtime.graph_runtime import TEXT_KIND

__all__ = ["TEXT_KIND", "encode_texts", "load_text_table"]


def encode_texts(codec: TokenCodec, texts: list[str], length: int) -> np.ndarray:
    """``[N, length]`` int64 ids: each text's tokens, truncated, padded with the codec's padding id (else 0)."""
    pad = codec.pad_id if codec.pad_id is not None else 0
    out = np.full((len(texts), length), pad, dtype=np.int64)
    for i, text in enumerate(texts):
        ids = codec.encode(text)[:length]
        out[i, : len(ids)] = ids
    return out


def _text_column(columns: list[str], target: str, frame_types: dict[str, bool]) -> str:
    for name in TEXT_FIELDS:
        if name in columns and name != target:
            return name
    texts = [c for c in columns if c != target and frame_types[c]]
    if len(texts) == 1:
        return texts[0]
    raise DataError(
        f"Cannot tell which column holds the text (columns: {', '.join(columns)}); name it one of "
        f"{', '.join(TEXT_FIELDS)}"
    )


def load_text_table(
    path: Path, target: str, task: str, codec: TokenCodec, length: int
) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    """Token ids ``[N, length]``, targets and the spec of a labelled text table."""
    import pandas as pd

    frame = read_table(path)
    if len(frame) < MIN_ROWS:
        raise DataError(f"{path.name} has {len(frame)} rows; at least {MIN_ROWS} are needed")
    columns = [str(c) for c in frame.columns]
    target = target or columns[-1]
    if target not in columns:
        raise DataError(f"Target column '{target}' is not in {path.name} (columns: {', '.join(columns)})")
    is_text = {c: not pd.api.types.is_numeric_dtype(frame[c]) for c in columns}
    text_column = _text_column(columns, target, is_text)
    y_raw = frame[target]
    if task == "auto":
        is_class = not pd.api.types.is_numeric_dtype(y_raw) or (
            pd.api.types.is_integer_dtype(y_raw) and y_raw.nunique() <= MAX_AUTO_CLASSES
        )
        task = "classification" if is_class else "regression"
    spec = DataSpec(kind=TEXT_KIND, task=task, input_name="", output_name="", target=target, features=[text_column])
    spec.text = {"length": length, "pad_id": codec.pad_id if codec.pad_id is not None else 0}
    x = encode_texts(codec, frame[text_column].fillna("").astype(str).tolist(), length)
    if task == "classification":
        classes = sorted(y_raw.astype(str).unique().tolist())
        index = {c: i for i, c in enumerate(classes)}
        y = y_raw.astype(str).map(index).to_numpy(dtype=np.int64)
        spec.classes = classes
    else:
        if not pd.api.types.is_numeric_dtype(y_raw):
            raise DataError(f"Regression needs a numeric target; '{target}' is {y_raw.dtype}")
        y = y_raw.to_numpy(dtype=np.float32)
    return x, y, spec
