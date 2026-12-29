"""Generated language data for the samples: pairs of texts. Deterministic; the texts are made up. Same contract as ``data``."""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from typing import Any

DATE_PAIRS = 3000


def _jsonl(name: str, rows: list[dict[str, Any]]) -> tuple[str, bytes]:
    return name, ("\n".join(json.dumps(row) for row in rows) + "\n").encode()


def date_pairs_jsonl(seed: int = 23) -> tuple[str, bytes]:
    """Dates as people write them (``source``) and in one standard form (``target``)."""
    rng = random.Random(seed)
    first = date(1950, 1, 1)
    # Names written out here, not with strftime, whose month names follow the server's language.
    names = "January February March April May June July August September October November December".split()
    rows = []
    for _ in range(DATE_PAIRS):
        day = first + timedelta(days=rng.randrange(36_500))
        month = names[day.month - 1]
        source = rng.choice(
            (
                f"{day.day} {month} {day.year}",
                f"{month} {day.day}, {day.year}",
                f"{day.day} {month[:3]} {day.year}",
                f"{day.day}/{day.month}/{day.year}",
            )
        )
        rows.append({"source": source, "target": day.isoformat()})
    return _jsonl("date_pairs.jsonl", rows)
