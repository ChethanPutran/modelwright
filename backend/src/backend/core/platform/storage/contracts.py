"""Artifact contracts (D22 §6.2): what a consumer of a dataset or tokenizer depends on, read from the files.

- ``table``: column names and coarse types, in order (CSV, JSON Lines, Parquet; a folder uses its first such file).
- ``images``: the class folders of an image dataset (``root/<class>/<image>``).
- ``tokenizer``: vocabulary size and hash, and special tokens (``tokenizer.json`` or ``vocab.json``).

``compare`` classifies a change of contract as ``unchanged``, ``compatible`` (the consumer keeps working, e.g. a column
was added) or ``breaking`` (it will not: a column was removed or retyped, the vocabulary changed). Reading is best effort
and bounded: a sample of rows, never the whole file, and a failure gives ``None`` (no contract) rather than an error, so
recording a contract can never fail a step. Blocking functions; call them in a thread.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SAMPLE_ROWS = 200
TABLE_SUFFIXES = (".csv", ".jsonl", ".json", ".parquet")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
UNCHANGED, COMPATIBLE, BREAKING = "unchanged", "compatible", "breaking"


def _kind_of(value: Any) -> str:
    if value is None or value == "":
        return "empty"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    text = str(value).strip()
    if text.lower() in ("true", "false"):
        return "boolean"
    try:
        int(text)
        return "integer"
    except ValueError:
        pass
    try:
        float(text)
        return "number"
    except ValueError:
        return "text"


def _merge(kinds: set[str]) -> str:
    kinds = kinds - {"empty"}
    if not kinds:
        return "text"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "number" if kinds <= {"integer", "number"} else "text"


def _columns(names: list[str], rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"name": n, "dtype": _merge({_kind_of(r.get(n)) for r in rows})} for n in names]


def _table_file(path: Path) -> Path | None:
    if path.is_file():
        return path if path.suffix.lower() in TABLE_SUFFIXES else None
    files = sorted(f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in TABLE_SUFFIXES)
    return files[0] if files else None


def _read_table(file: Path) -> dict[str, Any] | None:
    suffix = file.suffix.lower()
    if suffix == ".csv":
        with file.open(newline="", encoding="utf-8", errors="replace") as handle:
            reader = csv.DictReader(handle)
            names = list(reader.fieldnames or [])
            rows = [row for _, row in zip(range(SAMPLE_ROWS), reader, strict=False)]
        return {"type": "table", "columns": _columns(names, rows)} if names else None
    if suffix in (".jsonl", ".json"):
        records: list[dict[str, Any]] = []
        with file.open(encoding="utf-8", errors="replace") as handle:
            if suffix == ".jsonl":
                for _, line in zip(range(SAMPLE_ROWS), handle, strict=False):
                    if line.strip():
                        item = json.loads(line)
                        if isinstance(item, dict):
                            records.append(item)
            else:
                loaded = json.load(handle)
                records = [r for r in (loaded if isinstance(loaded, list) else []) if isinstance(r, dict)][:SAMPLE_ROWS]
        names = list(dict.fromkeys(k for r in records for k in r))
        return {"type": "table", "columns": _columns(names, records)} if names else None
    import pyarrow as pa
    import pyarrow.parquet as pq

    def coarse(t: Any) -> str:
        if pa.types.is_boolean(t):
            return "boolean"
        if pa.types.is_integer(t):
            return "integer"
        if pa.types.is_floating(t) or pa.types.is_decimal(t):
            return "number"
        return "text" if pa.types.is_string(t) or pa.types.is_large_string(t) else "other"

    schema = pq.read_schema(file)
    return {"type": "table", "columns": [{"name": f.name, "dtype": coarse(f.type)} for f in schema]}


def _image_classes(folder: Path) -> list[str]:
    classes = []
    for child in sorted(folder.iterdir()):
        if child.is_dir() and any(f.suffix.lower() in IMAGE_SUFFIXES for f in child.rglob("*") if f.is_file()):
            classes.append(child.name)
    return classes


def _tokenizer(path: Path) -> dict[str, Any] | None:
    file = (
        path
        if path.is_file()
        else next((path / n for n in ("tokenizer.json", "vocab.json") if (path / n).is_file()), None)
    )
    if file is None:
        return None
    data = json.loads(file.read_text(encoding="utf-8"))
    vocab = data.get("model", {}).get("vocab") if "model" in data else data
    if isinstance(vocab, list):  # Unigram: [[token, score], ...]
        items = [(str(v[0]), i) for i, v in enumerate(vocab) if isinstance(v, list) and v]
    elif isinstance(vocab, dict):
        items = [(str(k), v) for k, v in vocab.items() if isinstance(v, int)]
    else:
        return None
    digest = hashlib.sha256(json.dumps(sorted(items), ensure_ascii=False).encode("utf-8")).hexdigest()
    special = sorted(
        str(t.get("content")) for t in data.get("added_tokens", []) if isinstance(t, dict) and t.get("special")
    )
    return {"type": "tokenizer", "vocab_size": len(items), "vocab_sha256": digest, "special_tokens": special}


def contract_of(path: Path, kind: str) -> dict[str, Any] | None:
    """The contract of the artifact at ``path`` of the given input kind (``data`` or ``tokenizer``), or None."""
    try:
        if kind == "tokenizer":
            return _tokenizer(path) if path.exists() else None
        if kind != "data" or not path.exists():
            return None
        if path.is_dir():
            classes = _image_classes(path)
            if classes:
                return {"type": "images", "classes": classes}
        file = _table_file(path)
        return _read_table(file) if file is not None else None
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        ImportError,
        csv.Error,
    ) as exc:  # a damaged file or a missing optional reader never fails the step
        logger.warning("Could not read the contract of %s: %s", path, exc)
        return None


def compare(old: dict[str, Any] | None, new: dict[str, Any] | None) -> dict[str, Any]:
    """``{"result": unchanged | compatible | breaking, "reasons": [...]}``; no result (``None``) without both contracts."""
    if not old or not new:
        return {"result": None, "reasons": ["No contract was recorded for one of the versions"]}
    if old.get("type") != new.get("type"):
        return {
            "result": BREAKING,
            "reasons": [f"The kind of data changed from {old.get('type')} to {new.get('type')}"],
        }
    kind = old["type"]
    breaking: list[str] = []
    compatible: list[str] = []
    if kind == "table":
        was = {c["name"]: c["dtype"] for c in old["columns"]}
        now = {c["name"]: c["dtype"] for c in new["columns"]}
        breaking += [f"Column {n!r} was removed" for n in was if n not in now]
        compatible += [f"Column {n!r} was added" for n in now if n not in was]
        for n in was:
            if n in now and was[n] != now[n]:
                widened = (was[n], now[n]) == ("integer", "number")
                (compatible if widened else breaking).append(f"Column {n!r} changed from {was[n]} to {now[n]}")
        if not breaking and [n for n in was if n in now] != [n for n in now if n in was]:
            breaking.append("The columns were reordered")
    elif kind == "images":
        if old["classes"] != new["classes"]:
            breaking.append(f"The classes changed from {old['classes']} to {new['classes']}")
    elif kind == "tokenizer":
        if old.get("vocab_sha256") != new.get("vocab_sha256"):
            breaking.append(f"The vocabulary changed (size {old.get('vocab_size')} to {new.get('vocab_size')})")
        elif old.get("special_tokens") != new.get("special_tokens"):
            breaking.append("The special tokens changed")
    if breaking:
        return {"result": BREAKING, "reasons": [*breaking, *compatible]}
    return {"result": COMPATIBLE if compatible else UNCHANGED, "reasons": compatible}
