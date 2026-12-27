"""Simulated entries of ships' logbooks with the same weather as one clean record, for the guided project "Ship's log".

Every entry is made up; the wording (wind terms of the Beaufort scale, barometer in inches, uneven dates) follows how
such books were kept. ``source`` and ``target`` fit the 64-byte inputs of the encoder-decoder template.
Deterministic, same contract as ``data``."""

from __future__ import annotations

import json
import random
from datetime import date, timedelta

LOG_ENTRIES = 4000
FIRST_DAY, DAYS = date(1840, 1, 1), 21_900  # sixty years
# Beaufort's wind terms; a term's place in the list is its force.
WINDS = (
    "calm",
    "light air",
    "light breeze",
    "gentle breeze",
    "moderate breeze",
    "fresh breeze",
    "strong breeze",
    "near gale",
    "fresh gale",
    "strong gale",
    "whole gale",
    "storm",
    "hurricane",
)
DIRECTIONS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
SKIES = ("clear", "cloudy", "fog", "rain", "snow", "squalls")
_MONTHS = "January February March April May June July August September October November December".split()


def _day(day: date, rng: random.Random) -> str:
    month = _MONTHS[day.month - 1]
    return rng.choice(
        (
            f"{day.day} {month[:3]} {day.year}",
            f"{month[:3]} {day.day}, {day.year}",
            f"{day.day}/{day.month}/{day.year}",
            f"{day.day} {month} {day.year}",
        )
    )


def log_entry(rng: random.Random) -> dict[str, str]:
    """One day at sea: as an officer wrote it (``source``) and as a record (``target``)."""
    day = FIRST_DAY + timedelta(days=rng.randrange(DAYS))
    force, way, sky = (
        rng.randrange(len(WINDS)),
        rng.choice(DIRECTIONS),
        rng.choice(SKIES),
    )
    # Low pressure comes with strong wind, as at sea.
    pressure = f"{30.4 - 0.12 * force + rng.uniform(-0.25, 0.25):.2f}"
    if force == 0:
        wind, way = "Calm", "-"
    else:
        wind = rng.choice((f"{way} {WINDS[force]}", f"{WINDS[force].capitalize()} from {way}"))
    parts = rng.choice(
        (
            (wind, sky, f"bar {pressure}"),
            (wind, f"bar {pressure}", sky),
            (sky, wind, f"bar {pressure}"),
        )
    )
    return {
        "source": f"{_day(day, rng)}. {', '.join(parts)}",
        "target": f"{day.isoformat()} wind={way} force={force} bar={pressure} sky={sky}",
    }


def logbook_jsonl(seed: int = 41) -> tuple[str, bytes]:
    rng = random.Random(seed)
    rows = [log_entry(rng) for _ in range(LOG_ENTRIES)]
    return "ships_log.jsonl", ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
