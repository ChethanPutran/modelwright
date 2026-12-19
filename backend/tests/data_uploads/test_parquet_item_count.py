"""ISS-0243: a Parquet dataset (what a Hub import writes) reports its row count instead of nothing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from backend.core.engines.datasets.explorer import item_count


def test_parquet_rows_are_counted_from_the_footers(tmp_path: Path) -> None:
    folder = tmp_path / "validation"
    folder.mkdir()
    pd.DataFrame({"text": ["a", "b", "c"], "label": [0, 1, 0]}).to_parquet(folder / "0000.parquet")
    pd.DataFrame({"text": ["d", "e"], "label": [1, 1]}).to_parquet(folder / "0001.parquet")
    assert item_count({"kind": "table", "path": str(tmp_path)}) == 5


def test_a_broken_parquet_file_is_no_count_not_an_error(tmp_path: Path) -> None:
    (tmp_path / "bad.parquet").write_bytes(b"not parquet")
    assert item_count({"kind": "table", "path": str(tmp_path)}) is None
