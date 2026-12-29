"""Labeling tables (D22 §3.2, Alembic revision 0014), an item before it is stored, and the errors of labeling.

The rows sit on the run store's ``Base``, so they live in the run-store database next to runs and jobs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, ForeignKeyConstraint, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.platform.database.base import Base


class LabelingError(ValueError):
    """A labeling request that cannot be done, explained (bad class list, unsupported dataset, ...)."""


class LabelingNotFoundError(LabelingError):
    """No such task, item or annotation in the project."""


class LabelingForbiddenError(LabelingError):
    """The caller may not change this (another labeler's annotation)."""


@dataclass
class SourceItem:
    """One item as read from the dataset, before it is stored."""

    item_id: str
    file_name: str
    width: int | None = None
    height: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LabelingTaskRow(Base):
    __tablename__ = "labeling_tasks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(255))
    dataset_id: Mapped[str] = mapped_column(String(32))
    dataset_version: Mapped[str] = mapped_column(String(16))
    task_label: Mapped[str] = mapped_column(String(128))
    classes: Mapped[list[dict[str, str]]] = mapped_column(JSON)
    tools: Mapped[list[str]] = mapped_column(JSON)
    tool_keys: Mapped[dict[str, str]] = mapped_column(JSON)
    class_noun: Mapped[str | None] = mapped_column(String(64), nullable=True)
    queue_order: Mapped[str] = mapped_column(String(16))
    suggestion_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by_id: Mapped[str] = mapped_column(String(255))
    created_by_name: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class LabelingItemRow(Base):
    __tablename__ = "labeling_items"
    __table_args__ = (Index("ix_labeling_items_task_position", "task_id", "position"),)

    task_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("labeling_tasks.id", ondelete="CASCADE"), primary_key=True
    )
    item_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    position: Mapped[int] = mapped_column(Integer)
    file_name: Mapped[str] = mapped_column(String(512))
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # ``metadata`` is reserved on declarative classes, so the attribute has another name.
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", JSON)
    suggestion: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class AnnotationRow(Base):
    __tablename__ = "annotations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["task_id", "item_id"], ["labeling_items.task_id", "labeling_items.item_id"], ondelete="CASCADE"
        ),
        Index("ix_annotations_task_item", "task_id", "item_id"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(32))
    item_id: Mapped[str] = mapped_column(String(255))
    user_id: Mapped[str] = mapped_column(String(255), index=True)
    user_name: Mapped[str] = mapped_column(String(255))
    label: Mapped[str] = mapped_column(String(128))
    boxes: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class LabelingSkipRow(Base):
    __tablename__ = "labeling_skips"
    __table_args__ = (
        ForeignKeyConstraint(
            ["task_id", "item_id"], ["labeling_items.task_id", "labeling_items.item_id"], ondelete="CASCADE"
        ),
    )

    task_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    item_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    skipped_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
