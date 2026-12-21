"""``docs/design/ISSUES.md`` gives every issue one row: an id is never reused (ISS-0506)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROW = re.compile(r"^\| (ISS-\d{4}) \|", re.MULTILINE)


def test_every_issue_id_has_one_row() -> None:
    ids = ROW.findall((ROOT / "docs" / "design" / "ISSUES.md").read_text(encoding="utf-8"))
    assert ids, "no issue rows found"
    repeated = sorted(i for i, n in Counter(ids).items() if n > 1)
    assert not repeated, f"issue ids with more than one row: {', '.join(repeated)}"
