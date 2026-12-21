"""The Classroom screen's operations: the course, assignments with their status counts, students' progress, results
and published bundles. A submission links a student to a run of the project (its metric is read from the run) and to
the registry model the run produced."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from backend.core.features.classroom.store import ClassroomRecordNotFoundError, ClassroomStore
from backend.core.features.sweeps import pruner
from backend.core.pipeline.engine.run_insights import training_step

RunSnapshot = Callable[[str], Awaitable[dict[str, Any] | None]]
STUDENT_SORTS = ("status", "name", "metric", "gpu_hours")
_STATUS_ORDER = {"submitted": 0, "in_progress": 1, "not_started": 2}


class ClassroomError(ValueError):
    """A request the classroom cannot honour (bad run, sort, bundle)."""


class ClassroomNotFoundError(LookupError):
    """No such course, assignment or bundle in the project."""


class ClassroomConflictError(ClassroomError):
    """The request clashes with what is stored."""


class ClassroomService:
    """Course logic over the store; ``runs`` reads one run as ``/pipelines/executions`` lists it."""

    def __init__(self, store: ClassroomStore, runs: RunSnapshot) -> None:
        self.store = store
        self._runs = runs

    # --- course ------------------------------------------------------------------

    async def course(self, project_id: str, is_instructor: bool) -> dict[str, Any]:
        """The course with its assignments (tabs) and the caller's role."""
        course = await self.store.classroom(project_id)
        if course is None:
            raise ClassroomNotFoundError("This project has no classroom yet: set it up with PUT /classroom")
        assignments = await self.store.assignments(project_id)
        return {
            **course,
            "student_count": len(await self.store.students(project_id)),
            "viewer_role": "instructor" if is_instructor else "student",
            "assignments": [{"id": a["id"], "title": a["title"], "due_at": a["due_at"]} for a in assignments],
        }

    async def set_course(self, project_id: str, code: str, title: str) -> None:
        """Create the course or change its code and title."""
        await self.store.set_classroom(project_id, code, title)

    async def enrol(self, project_id: str, user_id: str, name: str) -> None:
        """Enrol a student."""
        await self._require_course(project_id)
        await self.store.enrol(project_id, user_id, name)

    async def _require_course(self, project_id: str) -> None:
        if await self.store.classroom(project_id) is None:
            raise ClassroomNotFoundError("This project has no classroom yet: set it up with PUT /classroom")

    # --- assignments -------------------------------------------------------------

    async def create_assignment(self, project_id: str, request: dict[str, Any]) -> dict[str, Any]:
        """Add an assignment; a starter bundle must be one published to this course."""
        await self._require_course(project_id)
        bundle_id = request.get("starter_bundle_id")
        if bundle_id:
            await self._bundle(project_id, bundle_id)
        metric = request["metric"]
        created = await self.store.add_assignment(
            project_id,
            {
                "title": request["title"],
                "brief": request["brief"],
                "starting_point": request["starting_point"],
                "due_at": request["due_at"],
                "starter_bundle_id": bundle_id,
                "gpu_quota_hours": request["gpu_quota_hours"],
                "metric_name": metric["name"],
                "metric_label": metric["label"],
                "metric_direction": metric["direction"],
                "baseline_value": request.get("baseline_value"),
            },
        )
        return await self.assignment(project_id, created["id"])

    async def _assignment(self, project_id: str, assignment_id: str) -> dict[str, Any]:
        try:
            return await self.store.assignment(project_id, assignment_id)
        except ClassroomRecordNotFoundError as exc:
            raise ClassroomNotFoundError(str(exc)) from exc

    async def _bundle(self, project_id: str, bundle_id: str) -> dict[str, Any]:
        try:
            return await self.store.bundle(project_id, bundle_id)
        except ClassroomRecordNotFoundError as exc:
            raise ClassroomNotFoundError(str(exc)) from exc

    async def _progress(self, project_id: str, assignment: dict[str, Any]) -> list[dict[str, Any]]:
        """One row per enrolled student, those without a submission as not started."""
        submissions = {s["user_id"]: s for s in await self.store.submissions(assignment["id"])}
        rows = []
        for student in await self.store.students(project_id):
            sub = submissions.get(student["user_id"])
            rows.append(
                {
                    "user_id": student["user_id"],
                    "name": student["name"],
                    "status": sub["status"] if sub else "not_started",
                    "gpu_hours_used": sub["gpu_hours_used"] if sub else 0.0,
                    "gpu_quota_hours": assignment["gpu_quota_hours"],
                    "metric_value": sub["metric_value"] if sub else None,
                    "validation_errors": sub["validation_errors"] if sub else None,
                    "execution_id": sub["execution_id"] if sub else None,
                }
            )
        return rows

    async def assignment(self, project_id: str, assignment_id: str) -> dict[str, Any]:
        """An assignment with its starter bundle and status counts."""
        assignment = await self._assignment(project_id, assignment_id)
        rows = await self._progress(project_id, assignment)
        submitted = [r for r in rows if r["status"] == "submitted"]
        values = [r["metric_value"] for r in submitted if r["metric_value"] is not None]
        better = min if assignment["metric"]["direction"] == "min" else max
        bundle_id = assignment["starter_bundle_id"]
        bundle = await self._bundle(project_id, bundle_id) if bundle_id else None
        return {
            "id": assignment["id"],
            "title": assignment["title"],
            "brief": assignment["brief"],
            "starting_point": assignment["starting_point"],
            "due_at": assignment["due_at"],
            "starter_bundle": bundle,
            "gpu_quota_hours": assignment["gpu_quota_hours"],
            "metric": assignment["metric"],
            "baseline_value": assignment["baseline_value"],
            "stats": {
                "total": len(rows),
                "submitted": len(submitted),
                "in_progress": sum(1 for r in rows if r["status"] == "in_progress"),
                "not_started": sum(1 for r in rows if r["status"] == "not_started"),
                "reminders_sent": assignment["reminders_sent"],
                "best_value": better(values) if values else None,
            },
        }

    async def students(self, project_id: str, assignment_id: str, sort: str, offset: int, limit: int) -> dict[str, Any]:
        """A page of students' progress; ``next_cursor`` is the next offset."""
        if sort not in STUDENT_SORTS:
            raise ClassroomError(f"sort must be one of {', '.join(STUDENT_SORTS)}")
        assignment = await self._assignment(project_id, assignment_id)
        rows = await self._progress(project_id, assignment)
        minimise = assignment["metric"]["direction"] == "min"

        def metric_key(row: dict[str, Any]) -> tuple[bool, float]:
            value = row["metric_value"]
            return (value is None, 0.0 if value is None else (value if minimise else -value))

        keys: dict[str, Callable[[dict[str, Any]], Any]] = {
            "status": lambda r: (_STATUS_ORDER[r["status"]], metric_key(r), r["name"]),
            "name": lambda r: r["name"].lower(),
            "metric": lambda r: (metric_key(r), r["name"]),
            "gpu_hours": lambda r: (-r["gpu_hours_used"], r["name"]),
        }
        rows.sort(key=keys[sort])
        page = rows[offset : offset + limit]
        more = offset + limit < len(rows)
        return {"items": page, "next_cursor": str(offset + limit) if more else None, "total": len(rows)}

    async def results(self, project_id: str, assignment_id: str, limit: int) -> list[dict[str, Any]]:
        """Final metric of every submitted run, best first."""
        assignment = await self._assignment(project_id, assignment_id)
        rows = [
            r
            for r in await self._progress(project_id, assignment)
            if r["status"] == "submitted" and r["metric_value"] is not None and r["execution_id"]
        ]
        rows.sort(key=lambda r: r["metric_value"], reverse=assignment["metric"]["direction"] == "max")
        return [
            {"user_id": r["user_id"], "name": r["name"], "value": r["metric_value"], "execution_id": r["execution_id"]}
            for r in rows[:limit]
        ]

    # --- submissions -------------------------------------------------------------

    async def record_submission(
        self, project_id: str, assignment_id: str, user_id: str, name: str, request: dict[str, Any]
    ) -> dict[str, Any]:
        """Save a student's work on an assignment, linked to a run of the project and the model it made.

        The student is enrolled when not yet. The metric comes from the run's training step unless given.
        """
        assignment = await self._assignment(project_id, assignment_id)
        existing = {s["user_id"]: s for s in await self.store.submissions(assignment_id)}.get(user_id) or {}
        metric_value = request.get("metric_value")
        execution_id = request.get("execution_id")
        if execution_id:
            snapshot = await self._runs(execution_id)
            if snapshot is None or snapshot.get("project_id") not in (None, project_id):
                raise ClassroomNotFoundError(f"Run {execution_id} not found in this project")
            if metric_value is None:
                step = training_step(snapshot) or {}
                metric_value = pruner.last_value(step.get("metric_series") or [], assignment["metric"]["name"])
        if user_id not in {st["user_id"] for st in await self.store.students(project_id)}:
            await self.store.enrol(project_id, user_id, name)
        fields = {
            "status": "submitted" if request.get("submit") else "in_progress",
            "execution_id": execution_id or existing.get("execution_id"),
            "model_name": request.get("model_name") or existing.get("model_name"),
            "metric_value": _first(metric_value, existing.get("metric_value")),
            "gpu_hours_used": _first(request.get("gpu_hours_used"), existing.get("gpu_hours_used"), 0.0),
            "validation_errors": _first(request.get("validation_errors"), existing.get("validation_errors")),
        }
        await self.store.save_submission(assignment_id, user_id, fields)
        for row in await self._progress(project_id, assignment):
            if row["user_id"] == user_id:
                return row
        raise ClassroomNotFoundError(f"Student {user_id} not found")  # unreachable: enrolled above

    # --- bundles -----------------------------------------------------------------

    async def bundles(self, project_id: str) -> list[dict[str, Any]]:
        """Bundles published to the course."""
        return await self.store.bundles(project_id)

    async def publish_bundle(self, project_id: str, title: str, export: dict[str, Any]) -> dict[str, Any]:
        """Publish a finished export (a record from ``BundleExports.get``) to the course."""
        await self._require_course(project_id)
        if export.get("status") != "ready":
            raise ClassroomConflictError("The export is not finished: publish it once its status is 'ready'")
        return await self.store.publish_bundle(project_id, title, str(export["id"]), str(export["file_name"]))


def _first(*values: Any) -> Any:
    return next((v for v in values if v is not None), None)
