"""Which rows of a built dataset are synthetic (D25 §3): a sidecar the data-pipeline build writes beside the data.

A dataset file holds values only, so a row's ``variant`` is lost once written (the optional mark column of a generator
keeps a copy, but it is a column like any other). The build therefore writes ``.synthetic.json`` next to the content:
the 0-based positions of the synthetic rows in the written table (``rows``) and, for an image folder, the files of
synthetic images (``files``). The name starts with a dot, so file listings and readers of the data skip it. The
explorer reads it to filter rows and samples (``read``); a dataset without it (an upload, an older build) has no
marks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

SIDECAR = ".synthetic.json"
Variant = Literal["synthetic", "original"]


@dataclass(frozen=True)
class SyntheticMarks:
    rows: frozenset[int]
    files: frozenset[str]

    def keeps(self, variant: Variant, *, row: int | None = None, file: str | None = None) -> bool:
        """Whether the row at ``row`` (or the sample ``file``) is of ``variant``."""
        synthetic = row in self.rows if row is not None else file in self.files
        return synthetic == (variant == "synthetic")


def content_folder(meta: dict[str, Any]) -> Path:
    """The folder of a version's content: its path, or the folder of its table file."""
    path = Path(meta["path"])
    return path if path.is_dir() else path.parent


def write(folder: Path, rows: list[int], files: list[str]) -> None:
    """Record the synthetic rows and files of a dataset written under ``folder`` (nothing when there are none)."""
    if rows or files:
        (folder / SIDECAR).write_text(json.dumps({"rows": rows, "files": files}), encoding="utf-8")


def read(meta: dict[str, Any]) -> SyntheticMarks | None:
    """The marks of a version; None when it has none (an upload, a build before marks, nothing synthetic)."""
    path = content_folder(meta) / SIDECAR
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return SyntheticMarks(frozenset(int(i) for i in data.get("rows", [])), frozenset(map(str, data.get("files", []))))
