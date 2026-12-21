"""``docs/design/ISSUES.md`` gives every issue one row (an id is never reused, ISS-0506) with the header's cells (ISS-0511)."""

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


def test_every_issue_row_has_the_header_cells() -> None:
    """A row with a cell missing shifts its text under the wrong headings (ID, Type, Severity, Module, Finding,
    Evidence, Suggested fix, Status)."""
    text = (ROOT / "docs" / "design" / "ISSUES.md").read_text(encoding="utf-8")
    header = next(line for line in text.splitlines() if line.startswith("| ID |"))
    width = len(header.strip().strip("|").split(" | "))
    short = [
        line[:12].strip()
        for line in text.splitlines()
        if ROW.match(line) and len(line.strip().strip("|").split(" | ")) != width
    ]
    assert not short, f"issue rows without {width} cells: {', '.join(short)}"
