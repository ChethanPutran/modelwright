"""Five-field cron expressions (minute hour day-of-month month day-of-week, UTC): parse, next times, words.

Fields take ``*``, numbers, ``a-b`` ranges, ``*/n`` and ``a-b/n`` steps and comma lists; day-of-week 0 or 7 is
Sunday. As in cron, when both day fields are restricted a day matches either.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

FIELDS = 5
MONTHS = 12
MAX_SEARCH_DAYS = 366 * 5  # a cron that never matches (31 February) is reported, not searched forever
_BOUNDS = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
_DAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


class CronError(ValueError):
    """The expression is not a valid five-field cron."""


@dataclass(frozen=True)
class Cron:
    text: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0 = Sunday
    any_day: bool
    any_weekday: bool

    def day_matches(self, day: datetime) -> bool:
        weekday = (day.weekday() + 1) % 7
        if self.any_day and self.any_weekday:
            return True
        if self.any_day:
            return weekday in self.weekdays
        if self.any_weekday:
            return day.day in self.days
        return day.day in self.days or weekday in self.weekdays


def _field(text: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        base, _, step_text = part.partition("/")
        step = int(step_text) if step_text else 1
        if step < 1:
            raise CronError(f"Step {step} in {text!r} must be at least 1")
        if base == "*":
            start, end = low, high
        elif "-" in base:
            first, last = base.split("-", 1)
            start, end = int(first), int(last)
        else:
            start = int(base)
            end = high if step_text else start
        if not low <= start <= end <= high:
            raise CronError(f"{part!r} is outside {low}-{high}")
        values.update(range(start, end + 1, step))
    return frozenset(values)


def parse(text: str) -> Cron:
    """Parse a cron; raises CronError with what is wrong."""
    parts = text.split()
    if len(parts) != FIELDS:
        raise CronError(f"A cron has five fields (minute hour day month weekday), not {len(parts)}: {text!r}")
    try:
        minutes, hours, days, months, weekdays = (
            _field(part, low, high) for part, (low, high) in zip(parts, _BOUNDS, strict=True)
        )
    except ValueError as exc:
        raise CronError(f"{text!r} is not a valid cron: {exc}") from exc
    return Cron(
        text=" ".join(parts),
        minutes=minutes,
        hours=hours,
        days=days,
        months=months,
        weekdays=frozenset(d % 7 for d in weekdays),
        any_day=parts[2] == "*",
        any_weekday=parts[4] == "*",
    )


def next_times(cron: Cron, after: datetime, count: int) -> list[datetime]:
    """The next ``count`` times strictly after ``after`` (UTC)."""
    after = after.astimezone(UTC).replace(second=0, microsecond=0)
    found: list[datetime] = []
    day = after.replace(hour=0, minute=0)
    for _ in range(MAX_SEARCH_DAYS):
        if day.month in cron.months and cron.day_matches(day):
            for hour in sorted(cron.hours):
                for minute in sorted(cron.minutes):
                    moment = day.replace(hour=hour, minute=minute)
                    if moment > after:
                        found.append(moment)
                        if len(found) == count:
                            return found
        day += timedelta(days=1)
    return found


def due(cron: Cron, since: datetime, now: datetime) -> bool:
    """Whether a scheduled time falls in (since, now]: missed times while the server was down fire once."""
    upcoming = next_times(cron, since, 1)
    return bool(upcoming) and upcoming[0] <= now


def describe(cron: Cron) -> str:
    """The schedule in words, then the cron: 'day at 01:00 · cron 0 1 * * *' (UTC)."""
    single = len(cron.minutes) == 1 and len(cron.hours) == 1
    when = f"{min(cron.hours):02d}:{min(cron.minutes):02d}" if single else None
    if when and cron.any_day and len(cron.months) == MONTHS:
        if cron.any_weekday:
            return f"day at {when} UTC · cron {cron.text}"
        if len(cron.weekdays) == 1:
            return f"{_DAY_NAMES[min(cron.weekdays)]} at {when} UTC · cron {cron.text}"
    if when and not cron.any_day and cron.any_weekday and len(cron.days) == 1:
        day = min(cron.days)
        return f"day {day} of the month at {when} UTC · cron {cron.text}"
    return f"cron {cron.text} (UTC)"
