"""The plugin's entry point (group ``modelwright.plugins``): the work behind the core's ``/classroom`` routes."""

from __future__ import annotations

from backend.core.features.classroom import CLASSROOM
from backend.core.features.plugins.context import PluginContext
from backend.core.platform.features import Feature
from modelwright_classroom.service import ClassroomService


def register(context: PluginContext) -> None:
    context.register_feature(Feature(CLASSROOM, "Classroom", ClassroomService))
