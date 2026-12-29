"""Classroom (d21 Classroom), the part every install has: the tables (Alembic revision 0031) with their store, and what
the routes need of the feature. The course itself (assignments, progress, results, submissions, bundles) is the plugin
``plugins/modelwright-classroom`` (D27 §4.4), registered as the feature ``classroom``.

Courses and submissions stay in the database while the plugin is not installed. Modules: ``store`` (tables, persistence)
and ``contract`` (the service's interface and errors).
"""

from backend.core.features.classroom.contract import (
    CLASSROOM,
    ClassroomConflictError,
    ClassroomError,
    ClassroomNotFoundError,
    ClassroomService,
    RunSnapshot,
)
from backend.core.features.classroom.store import ClassroomStore, get_classroom_store, reset_classroom_store

__all__ = [
    "CLASSROOM",
    "ClassroomConflictError",
    "ClassroomError",
    "ClassroomNotFoundError",
    "ClassroomService",
    "ClassroomStore",
    "RunSnapshot",
    "get_classroom_store",
    "reset_classroom_store",
]
