"""Row keys (D25 §8.12): the same row has the same key whether it comes from a generator or is read back from the CSV,
JSONL or Parquet file a run wrote. The exclusion list and the fidelity verifier's copy check use them."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from typing import Any

KEY_LENGTH = 16  # hex characters of the SHA-256
SIGNIFICANT_DIGITS = 9
# Columns the dataset writer adds or that mark provenance; a row's key leaves them out.
WRITER_COLUMNS = frozenset({"image", "audio", "file", "split"})


def canonical(value: Any) -> str:
    """A value as text that survives a file round trip: numbers to 9 significant digits, missing values empty."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) or type(value).__module__ == "numpy":
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        if math.isnan(number):
            return ""
        return format(number, f".{SIGNIFICANT_DIGITS}g")
    text = str(value)
    if text.lower() in ("true", "false"):
        return text.lower()
    try:
        number = float(text)
    except ValueError:
        return text
    return "" if math.isnan(number) else format(number, f".{SIGNIFICANT_DIGITS}g")


def row_key(fields: Mapping[str, Any], skip: Iterable[str] = ()) -> str:
    """The key of a row: a short hash of its canonical values by sorted column name, without ``skip`` and the
    writer's columns."""
    left_out = WRITER_COLUMNS | set(skip)
    parts = [f"{name}\x1f{canonical(fields[name])}" for name in sorted(fields) if name not in left_out]
    return hashlib.sha256("\x1e".join(parts).encode("utf-8")).hexdigest()[:KEY_LENGTH]
