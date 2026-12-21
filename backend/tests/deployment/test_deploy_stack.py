"""DEPLOY_STACK: stacks sharing one Docker daemon each see and manage only their own model containers (ISS-0488)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import docker.errors
import pytest

from backend.core.engines.ml.serving import candidates
from backend.core.engines.ml.serving import deploy as serving
from backend.core.platform.config import settings

PROD_ID = "11111111-1111-1111-1111-111111111111"
DEV_ID = "22222222-2222-2222-2222-222222222222"


class _FakeContainer:
    def __init__(self, name: str, labels: dict[str, str]) -> None:
        self.name = name
        self.labels = labels
        self.id = f"{name:0<12}"
        self.status = "running"
        self.image = type("Image", (), {"tags": ["img:latest"], "id": "sha"})()
        self.attrs: dict[str, Any] = {"NetworkSettings": {"Ports": {}, "Networks": {}}, "State": {}}
        self.removed = False
        self.restarted = False

    def remove(self, force: bool = False) -> None:
        self.removed = True

    def restart(self, timeout: int = 0) -> None:
        self.restarted = True


class _FakeDocker:
    """Applies label filters the way Docker does: ``key`` (present) or ``key=value``."""

    def __init__(self, containers: list[_FakeContainer]) -> None:
        self.existing = containers
        self.ran: list[dict[str, Any]] = []
        self.containers = self
        self.networks = self
        self.images = self
        self.removed_images: list[str] = []

    def list(self, all: bool = False, filters: dict[str, str] | None = None) -> list[_FakeContainer]:
        key, _, value = (filters or {}).get("label", "").partition("=")
        return [c for c in self.existing if key in c.labels and (not value or c.labels[key] == value)]

    def get(self, name: str) -> Any:
        raise docker.errors.NotFound(name)

    def remove(self, tag: str) -> None:  # images.remove
        self.removed_images.append(tag)

    def run(self, image: str, **kwargs: Any) -> _FakeContainer:
        self.ran.append({"image": image, **kwargs})
        return _FakeContainer(kwargs["name"], kwargs["labels"])


def _replica(name: str, deployment_id: str, stack: str | None) -> _FakeContainer:
    labels = {serving.LABEL: deployment_id, f"{serving.LABEL}.replica": "0"}
    if stack is not None:
        labels[serving.STACK_LABEL] = stack
    return _FakeContainer(name, labels)


@pytest.fixture
def shared_daemon(monkeypatch: pytest.MonkeyPatch) -> _FakeDocker:
    """One Docker daemon with a prod container from before the setting (no stack label) and a dev one."""
    fake = _FakeDocker([_replica("llm-model-prod-0", PROD_ID, None), _replica("llm-model-dev-0", DEV_ID, "dev")])
    monkeypatch.setattr(serving, "_client", lambda: fake)
    monkeypatch.setattr(candidates, "_client", lambda: fake)
    return fake


def test_a_named_stack_lists_only_its_own_containers(
    shared_daemon: _FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "DEPLOY_STACK", "dev")

    assert [d["container"] for d in serving.list_deployments()] == ["llm-model-dev-0"]


def test_an_unnamed_stack_keeps_its_unlabelled_containers_and_ignores_named_stacks(
    shared_daemon: _FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "DEPLOY_STACK", "")

    assert [d["container"] for d in serving.list_deployments()] == ["llm-model-prod-0"]


def test_restart_and_undeploy_leave_another_stacks_containers_alone(
    shared_daemon: _FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    prod, dev = shared_daemon.existing
    monkeypatch.setattr(settings, "DEPLOY_STACK", "dev")

    assert serving.restart(PROD_ID)["restarted_containers"] == []
    assert serving.undeploy(PROD_ID)["removed_containers"] == []
    assert not prod.restarted and not prod.removed

    assert serving.undeploy(DEV_ID)["removed_containers"] == ["llm-model-dev-0"]
    assert dev.removed


def test_new_containers_carry_the_stack_label_only_when_a_stack_is_named(
    shared_daemon: _FakeDocker, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "DEPLOY_NETWORK", "models")
    monkeypatch.setattr(serving, "build_image", lambda *a, **k: ("modelwright/model-x:v2", None, tmp_path))
    monkeypatch.setattr(candidates, "build_image", lambda *a, **k: ("modelwright/model-x:v2", None, tmp_path))
    monkeypatch.setattr(candidates, "wait_healthy", lambda *a, **k: None)
    monkeypatch.setattr(candidates, "_published_port", lambda container: 49200)

    monkeypatch.setattr(settings, "DEPLOY_STACK", "dev")
    candidates.start_candidate(str(tmp_path), DEV_ID, 2, tmp_path, lambda p, m: None)
    monkeypatch.setattr(settings, "DEPLOY_STACK", "")
    candidates.start_candidate(str(tmp_path), PROD_ID, 2, tmp_path, lambda p, m: None)

    named, unnamed = (run["labels"] for run in shared_daemon.ran)
    assert named[serving.STACK_LABEL] == "dev"
    assert serving.STACK_LABEL not in unnamed


def test_stop_candidate_removes_only_this_stacks_candidates(
    shared_daemon: _FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    role = {serving.ROLE_LABEL: candidates.CANDIDATE_ROLE, serving.VERSION_LABEL: "2"}
    ours = _FakeContainer("cand-dev", {serving.LABEL: DEV_ID, serving.STACK_LABEL: "dev", **role})
    theirs = _FakeContainer("cand-other", {serving.LABEL: DEV_ID, serving.STACK_LABEL: "qa", **role})
    shared_daemon.existing += [ours, theirs]
    monkeypatch.setattr(settings, "DEPLOY_STACK", "dev")

    assert candidates.stop_candidate(DEV_ID)["removed_containers"] == ["cand-dev"]
    assert not theirs.removed


def test_containers_labelled_before_the_rename_are_still_listed_and_managed(
    shared_daemon: _FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = _FakeContainer(
        "llm-model-old-v2",
        {
            serving.LEGACY_LABEL: PROD_ID,
            f"{serving.LEGACY_LABEL}.role": "candidate",
            f"{serving.LEGACY_LABEL}.version": "2",
        },
    )
    shared_daemon.existing.append(legacy)
    monkeypatch.setattr(settings, "DEPLOY_STACK", "")

    listed = {d["container"]: d for d in serving.list_deployments()}
    assert listed["llm-model-old-v2"]["deployment_id"] == PROD_ID
    assert (listed["llm-model-old-v2"]["role"], listed["llm-model-old-v2"]["model_version"]) == ("candidate", 2)
    assert candidates.stop_candidate(PROD_ID, version=2)["removed_containers"] == ["llm-model-old-v2"]
    assert shared_daemon.removed_images == ["modelwright/model-111111111111:v2", "llm-platform/model-111111111111:v2"]
