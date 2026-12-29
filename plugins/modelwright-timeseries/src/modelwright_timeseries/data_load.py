"""The generated series of the sample "Power demand": deterministic, labelled as generated, no network."""

from __future__ import annotations

import csv
import io
import math
import random
from datetime import datetime, timedelta

SERIES_ROWS = 2000


def hourly_load_csv(seed: int = 5) -> tuple[str, bytes]:
    """A generated hourly series ``timestamp, load``: a daily and a weekly cycle, a slow trend and noise."""
    rng = random.Random(seed)
    start = datetime(2024, 1, 1)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["timestamp", "load"])
    for hour in range(SERIES_ROWS):
        daily = 20 * math.sin(2 * math.pi * hour / 24)
        weekly = 8 * math.sin(2 * math.pi * hour / (24 * 7))
        value = 100 + 0.005 * hour + daily + weekly + rng.gauss(0, 2)
        writer.writerow([(start + timedelta(hours=hour)).isoformat(), round(value, 3)])
    return "hourly_load.csv", out.getvalue().encode()
