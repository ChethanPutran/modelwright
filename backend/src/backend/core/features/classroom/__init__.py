"""A course in a project: students, assignments, submissions linked to runs and models, and published bundles.

- ``store``: the tables (Alembic revision 0031), scoped by project;
- ``service``: the Classroom screen's operations (the contract in ``api/schemas/classroom.py``).
"""

from backend.core.features.classroom.service import (
    ClassroomConflictError,
    ClassroomError,
    ClassroomNotFoundError,
    ClassroomService,
)
from backend.core.features.classroom.store import ClassroomStore, get_classroom_store, reset_classroom_store

__all__ = [
    "ClassroomConflictError",
    "ClassroomError",
    "ClassroomNotFoundError",
    "ClassroomService",
    "ClassroomStore",
    "get_classroom_store",
    "reset_classroom_store",
]
