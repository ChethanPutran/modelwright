"""GET /tasks/* asks the Hugging Face Hub with arguments its client accepts (ISS-0543: huggingface-hub 2 dropped
``list_models(task=...)``, so the models of a task failed with a TypeError)."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from huggingface_hub import HfApi

from backend.core.tasks import tasks
from backend.core.tasks.tasks import Tasks, TaskType


class RecordingHub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def list_models(self, **kwargs: Any) -> list[str]:
        self.calls.append(("list_models", kwargs))
        return []

    def list_datasets(self, **kwargs: Any) -> list[str]:
        self.calls.append(("list_datasets", kwargs))
        return []


def test_task_queries_use_arguments_the_hub_client_accepts(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = RecordingHub()
    monkeypatch.setattr(tasks, "huggingface", hub)
    Tasks.get_task_models(TaskType.TEXT_CLASSIFICATION)
    Tasks.get_task_datasets(TaskType.TEXT_CLASSIFICATION)
    for method, kwargs in hub.calls:
        accepted = set(inspect.signature(getattr(HfApi, method)).parameters)
        assert set(kwargs) <= accepted, f"{method} does not accept {set(kwargs) - accepted}"
    assert hub.calls[0] == ("list_models", {"pipeline_tag": "text-classification", "limit": 10})
