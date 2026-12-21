"""Compute cost per project for one month (d21 "Compute", ISS-0083, ISS-0185): metered GPU-hours times the rates.

Each model step (``metering.GPU_STEP_TYPES``) records where it ran (``placement``: machine, worker, the GPUs it could
use; ``metering.with_metering``). Its GPU-hours are its wall-clock time inside the month times the number of those
GPUs: allocation, not utilisation (d15 §7). A step on a machine without GPUs costs nothing.

Steps recorded before placements existed are **estimated** as before: one GPU for their wall-clock time when some
machine reported a GPU in the utilisation samples taken while they ran (``SAMPLE_EVERY_SECONDS`` apart, so the window is
widened by one interval on each side). The report says how many hours are estimated.

Prices come from the settings catalog: ``COMPUTE_MACHINE_RATES`` per machine (and the rate of each cloud GPU machine the platform provisioned),
``COMPUTE_GPU_HOUR_RATE`` for the others (and for estimated hours, whose machine is unknown), ``COMPUTE_CURRENCY``, ``COMPUTE_MONTHLY_BUDGET``. When the
month's total passes ``BUDGET_WARNING_PERCENT`` or the budget, ``check_budget`` (run by the API's sampler) logs a
warning and broadcasts a ``compute_budget_alert`` event once per month and level. The budget only alerts unless
``COMPUTE_ENFORCE_BUDGET`` is on: then new GPU steps are refused once it is used up (``engine/quotas``, ISS-0185).
"""

from __future__ import annotations

import bisect
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.core.pipeline.compute.metering import GPU_STEP_TYPES, PLACEMENT_KEY
from backend.core.pipeline.compute.samples import SAMPLE_EVERY_SECONDS, SampleStore
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

MONTH_PATTERN = re.compile(r"^(?P<year>\d{4})-(?P<month>0[1-9]|1[0-2])$")
SECONDS_PER_HOUR = 3600.0
DECIMALS = 2
PERCENT = 100.0
BUDGET_WARNING_PERCENT = 80.0
BUDGET_ALERT_EVENT = "compute_budget_alert"


class CostMonthError(ValueError):
    """The month is not YYYY-MM."""


def month_range(month: str) -> tuple[datetime, datetime]:
    """[first instant, first instant of the next month) in UTC."""
    found = MONTH_PATTERN.match(month)
    if not found:
        raise CostMonthError(f"month must be YYYY-MM, got {month!r}")
    year, number = int(found["year"]), int(found["month"])
    start = datetime(year, number, 1, tzinfo=UTC)
    end = datetime(year + number // 12, number % 12 + 1, 1, tzinfo=UTC)
    return start, end


def current_month(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y-%m")


def _time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _had_gpu(gpu_times: list[datetime], start: datetime, end: datetime) -> bool:
    margin = timedelta(seconds=SAMPLE_EVERY_SECONDS)
    index = bisect.bisect_left(gpu_times, start - margin)
    return index < len(gpu_times) and gpu_times[index] <= end + margin


def usage_records(
    runs: list[dict[str, Any]], gpu_times: list[datetime], start: datetime, end: datetime, now: datetime
) -> list[dict[str, Any]]:
    """GPU use inside [start, end) per model step: project, machine (None when estimated), GPU-hours, whether metered.
    ``gpu_times`` are the sorted GPU sample times, the evidence for steps without a placement."""
    records = []
    for run in runs:
        run_end = _time(run.get("ended_at"))
        for step in run.get("steps") or []:
            if str(step.get("type")) not in GPU_STEP_TYPES:
                continue
            began = _time(step.get("started_at"))
            if began is None:
                continue
            finished = _time(step.get("ended_at")) or run_end or now
            seconds = (min(finished, end, now) - max(began, start)).total_seconds()
            if seconds <= 0:
                continue
            placed = step.get(PLACEMENT_KEY)
            unit: str | None = None
            share = 1.0
            if isinstance(placed, dict):
                gpus = int(placed.get("gpu_count") or 0)
                machine: str | None = str(placed.get("machine_id") or "") or None
                unit = str(placed.get("unit_id") or "") or None
                # A unit on a GPU shared with other units is billed for its memory fraction of it (D23 §11, §14 Q1).
                share = float(placed.get("gpu_share") or 1.0)
            else:
                gpus = 1 if _had_gpu(gpu_times, began, finished) else 0
                machine = None
            if gpus:
                records.append(
                    {
                        "project_id": str(run.get("project_id")),
                        "machine_id": machine,
                        "unit_id": unit,
                        "hours": seconds / SECONDS_PER_HOUR,
                        "gpu_hours": seconds * gpus * share / SECONDS_PER_HOUR,
                        "metered": isinstance(placed, dict),
                    }
                )
    return records


def gpu_hours_by_project(
    runs: list[dict[str, Any]], gpu_times: list[datetime], start: datetime, end: datetime, now: datetime
) -> dict[str, float]:
    """GPU-hours inside [start, end) per project."""
    hours: dict[str, float] = {}
    for record in usage_records(runs, gpu_times, start, end, now):
        hours[record["project_id"]] = hours.get(record["project_id"], 0.0) + record["gpu_hours"]
    return hours


def machine_rates() -> dict[str, float]:
    """``COMPUTE_MACHINE_RATES`` as {machine_id: price per GPU-hour} (entries are validated by the settings)."""
    from backend.core.pipeline.compute.cloud.provisioning import machine_rates as cloud_rates

    rates = cloud_rates()  # machines the platform provisioned; COMPUTE_MACHINE_RATES entries win
    for entry in settings.COMPUTE_MACHINE_RATES:
        name, _, rate = entry.partition("=")
        rates[name.strip()] = float(rate)
    return rates


def record_amount(
    record: dict[str, Any], per_unit: dict[str, float], rates: dict[str, float], default_rate: float
) -> float:
    """A step's cost: unit-hours times its unit's rate when the unit has one (D23 §11), else GPU-hours times the
    machine's (or the default) GPU-hour rate."""
    unit_rate = per_unit.get(record.get("unit_id") or "")
    if unit_rate is not None:
        return float(record.get("hours") or 0.0) * unit_rate
    return float(record["gpu_hours"]) * rates.get(record.get("machine_id") or "", default_rate)


async def unit_rates() -> dict[str, float]:
    """The price per hour of each compute unit that has one (``node_store``); none when the plans cannot be read."""
    from backend.core.pipeline.compute.node_store import get_node_store

    store = get_node_store()
    found: dict[str, float] = {}
    try:
        for node in await store.nodes():
            plan = await store.get(node.id)
            for unit in plan[1] if plan else []:
                if unit.rate is not None:
                    found[unit.id] = unit.rate
    except Exception as exc:  # noqa: BLE001 - the report goes on with the GPU-hour rates
        logger.warning("Could not read the compute units' rates: %s", exc)
    return found


def _basis(rates: dict[str, float], default_rate: float, currency: str, estimated_hours: float) -> str:
    what = (
        "GPU-hours of model steps (training, fine-tuning, evaluation, optimization, batch inference, graph training): "
        "wall-clock time × the GPUs visible to the step on the machine it ran on"
    )
    if estimated_hours:
        what += (
            f"; {estimated_hours:.{DECIMALS}f} h are estimated (steps recorded before metering: one GPU while a machine "
            "reported a GPU)"
        )
    if not default_rate and not rates:
        return f"{what}; no price per GPU-hour is set (COMPUTE_GPU_HOUR_RATE), so amounts are 0."
    priced = f"{default_rate:g} {currency} per GPU-hour"
    if rates:
        named = ", ".join(f"{name} {rate:g}" for name, rate in sorted(rates.items()))
        priced = f"{named} {currency} per GPU-hour; other machines {priced}"
    return f"{what}, × {priced}."


def budget_state(total: float, budget: float) -> tuple[str, float | None]:
    """("none" | "ok" | "warning" | "exceeded", percent of the budget used)."""
    if not budget:
        return "none", None
    used = total / budget * PERCENT
    if used >= PERCENT:
        return "exceeded", round(used, 1)
    return ("warning" if used >= BUDGET_WARNING_PERCENT else "ok"), round(used, 1)


async def cost_report(
    month: str, run_store: RunStore, sample_store: SampleStore, project_names: dict[str, str]
) -> dict[str, Any]:
    """The ComputeCostReport shape for ``month`` (YYYY-MM): totals and the projects with GPU use, largest first."""
    start, end = month_range(month)
    margin = timedelta(seconds=SAMPLE_EVERY_SECONDS)
    runs = await run_store.runs_between(start, end)
    gpu_times = await sample_store.gpu_sample_times(start - margin, end + margin)
    records = usage_records(runs, gpu_times, start, end, datetime.now(UTC))
    rates, default_rate = machine_rates(), settings.COMPUTE_GPU_HOUR_RATE
    per_unit = await unit_rates()
    hours: dict[str, float] = {}
    amounts: dict[str, float] = {}
    for record in records:
        project = record["project_id"]
        hours[project] = hours.get(project, 0.0) + record["gpu_hours"]
        amounts[project] = amounts.get(project, 0.0) + record_amount(record, per_unit, rates, default_rate)
    ranked = sorted(
        hours.items(), key=lambda entry: (-round(entry[1], DECIMALS), project_names.get(entry[0], entry[0]))
    )
    by_project = [
        {
            "project_id": project_id,
            "project_name": project_names.get(project_id, project_id),
            "amount": round(amounts[project_id], DECIMALS),
            "gpu_hours": round(used, DECIMALS),
        }
        for project_id, used in ranked
    ]
    total = round(sum(amounts.values()), DECIMALS)
    estimated = sum(r["gpu_hours"] for r in records if not r["metered"])
    state, used_percent = budget_state(total, settings.COMPUTE_MONTHLY_BUDGET)
    return {
        "month": month,
        "currency": settings.COMPUTE_CURRENCY,
        "total": total,
        "budget": settings.COMPUTE_MONTHLY_BUDGET or None,
        "budget_state": state,
        "budget_used_percent": used_percent,
        "metered_gpu_hours": round(sum(r["gpu_hours"] for r in records if r["metered"]), DECIMALS),
        "estimated_gpu_hours": round(estimated, DECIMALS),
        "basis": _basis(rates, default_rate, settings.COMPUTE_CURRENCY, estimated),
        "by_project": by_project,
    }


_alerted: set[tuple[str, str]] = set()  # (month, state) already announced by this process


async def check_budget(run_store: RunStore, sample_store: SampleStore) -> dict[str, Any] | None:
    """Warn once per month and level when this month's cost passes BUDGET_WARNING_PERCENT or the budget; returns the
    alert sent, if any."""
    if not settings.COMPUTE_MONTHLY_BUDGET:
        return None
    month = current_month()
    report = await cost_report(month, run_store, sample_store, {})
    state = report["budget_state"]
    if state not in ("warning", "exceeded") or (month, state) in _alerted:
        return None
    _alerted.add((month, state))
    alert = {
        "type": BUDGET_ALERT_EVENT,
        "month": month,
        "state": state,
        "total": report["total"],
        "budget": report["budget"],
        "currency": report["currency"],
        "used_percent": report["budget_used_percent"],
    }
    logger.warning(
        "Compute budget %s for %s: %s of %s %s (%s%%)",
        state, month, report["total"], report["budget"], report["currency"], report["budget_used_percent"],
    )
    from backend.core.pipeline.engine.connections import manager

    await manager.broadcast_to_all_clients(alert)
    return alert
