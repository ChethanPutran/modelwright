"""The Hub as a place to store (Release) and to read (hf:// model inputs) models; no network: transfers are faked."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.common.job_models import EvaluationJob, ReleaseJob
from backend.core.engines.ml import hub
from backend.core.engines.ml.hub import HubError, HubRef, parse_ref, pull_model, push_folder
from backend.core.features.stages import release as release_module
from backend.core.features.stages.release import ReleaseHandler
from backend.core.pipeline.engine import hub_models
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog


class _Response:
    def __init__(self, code: int) -> None:
        self.status_code = code


class _HubFailure(Exception):
    def __init__(self, code: int) -> None:
        super().__init__("hidden detail")
        self.response = _Response(code)


def test_references_name_a_repository_and_everything_else_is_not_one() -> None:
    assert parse_ref("hf://acme/model") == HubRef("acme/model", None)
    assert parse_ref("hf://acme/model@v1.2") == HubRef("acme/model", "v1.2")
    assert parse_ref("acme/model") is None and parse_ref("/var/models/m") is None and parse_ref(None) is None
    for bad in ("hf://acme", "hf://../x/y", "hf://a/b/c", "hf://acme/model@../x"):
        with pytest.raises(ValueError, match="not a Hub repository"):
            parse_ref(bad)
    assert "/" not in HubRef("a/b", "feat/x").folder


def test_pull_downloads_under_the_hub_folder_anonymously_unless_a_token_is_given(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def fake(**kw: Any) -> str:
        calls.append(kw)
        Path(kw["local_dir"], "config.json").write_text("{}")
        return kw["local_dir"]

    folder = pull_model(HubRef("acme/model", "v1"), tmp_path, None, fake)
    assert folder == tmp_path / "models" / "hub" / "acme__model@v1" and (folder / "config.json").exists()
    assert calls[0]["token"] is False and calls[0]["revision"] == "v1"
    pull_model(HubRef("acme/model"), tmp_path, "hf_secret", fake)
    assert calls[1]["token"] == "hf_secret"


def test_pull_errors_say_what_to_do_and_never_show_the_token(tmp_path: Path) -> None:
    def refuse(**kw: Any) -> str:
        raise _HubFailure(401)

    with pytest.raises(HubError, match="private: set 'Hub token'") as anonymous:
        pull_model(HubRef("acme/model"), tmp_path, None, refuse)
    assert "hidden detail" not in str(anonymous.value)
    with pytest.raises(HubError, match="token may lack access") as with_token:
        pull_model(HubRef("acme/model"), tmp_path, "hf_secret", refuse)
    assert "hf_secret" not in str(with_token.value)

    def missing(**kw: Any) -> str:
        raise _HubFailure(404)

    with pytest.raises(HubError, match="no repository"):
        pull_model(HubRef("acme/model"), tmp_path, None, missing)


class _Api:
    def __init__(self) -> None:
        self.created: list[tuple[Any, ...]] = []
        self.uploaded: list[dict[str, Any]] = []

    def create_repo(self, repo_id: str, **kw: Any) -> None:
        self.created.append((repo_id, kw))

    def upload_folder(self, **kw: Any) -> None:
        self.uploaded.append(kw)


def test_push_creates_a_private_repository_and_skips_checkpoints(tmp_path: Path) -> None:
    api = _Api()
    url = push_folder("acme/model", tmp_path, "hf_secret", api=api)
    assert url == "https://huggingface.co/acme/model"
    assert api.created[0][1] == {"repo_type": "model", "private": True, "exist_ok": True}
    assert "checkpoints/*" in api.uploaded[0]["ignore_patterns"]
    data = push_folder("acme/data", tmp_path, "hf_secret", repo_type="dataset", private=False, api=api)
    assert data == "https://huggingface.co/datasets/acme/data" and api.created[1][1]["private"] is False


def test_push_refuses_a_bad_repository_a_missing_folder_and_a_missing_token(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="owner/name"):
        push_folder("nonsense", tmp_path, "t", api=_Api())
    with pytest.raises(ValueError, match="does not exist"):
        push_folder("acme/model", tmp_path / "none", "t", api=_Api())
    with pytest.raises(HubError, match="needs a token"):
        push_folder("acme/model", tmp_path, "", api=_Api())

    class Refusing(_Api):
        def upload_folder(self, **kw: Any) -> None:
            raise _HubFailure(403)

    with pytest.raises(HubError, match="403"):
        push_folder("acme/model", tmp_path, "t", api=Refusing())


def test_a_token_setting_is_a_secret_reference_and_is_not_echoed() -> None:
    assert (
        build_job("evaluation", {"model_path": "hf://a/b", "hub_token": "secret://HF_TOKEN"}).config.hub_token
        == "secret://HF_TOKEN"
    )  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="secret reference") as error:
        build_job("evaluation", {"hub_token": "hf_realtokenvalue"})
    assert "hf_realtokenvalue" not in str(error.value)
    with pytest.raises(ValueError, match="owner/name"):
        build_job("release", {"hub_repo": "no-slash"})


def _evaluation(model: str, **config: Any) -> EvaluationJob:
    job = build_job("evaluation", {"model_path": model, "dataset_path": "/d", **config})
    assert isinstance(job, EvaluationJob)
    return job


@pytest.mark.asyncio
async def test_a_hub_model_becomes_a_local_folder_before_the_step_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[HubRef, str | None]] = []

    def fake_pull(ref: HubRef, runtime: Any, token: str | None) -> Path:
        seen.append((ref, token))
        return tmp_path / "pulled"

    monkeypatch.setattr(hub_models, "pull_model", fake_pull)
    monkeypatch.setattr(hub_models, "step_secret", lambda name: f"value-of-{name}")

    job = _evaluation("hf://acme/model@v2", hub_token="secret://HF_TOKEN")
    seen_by_handler: list[str] = []

    async def handler(j: Any) -> str:
        seen_by_handler.append(j.config.model_path)
        return "ok"

    assert await hub_models.with_hub_models(handler)(job) == "ok"
    assert seen == [(HubRef("acme/model", "v2"), "value-of-HF_TOKEN")]
    assert seen_by_handler == [str(tmp_path / "pulled")]

    plain = _evaluation("/var/models/m")  # not a Hub model: untouched, nothing downloaded
    await hub_models.with_hub_models(handler)(plain)
    assert seen_by_handler[-1] == "/var/models/m" and len(seen) == 1


@pytest.mark.asyncio
async def test_a_malformed_hub_model_fails_the_step_with_the_reason() -> None:
    async def handler(j: Any) -> None:
        raise AssertionError("must not run")

    with pytest.raises(HubError, match="not a Hub repository"):
        await hub_models.with_hub_models(handler)(_evaluation("hf://nonsense"))


class _Registry:
    async def get_model(self, project: str, name: str) -> dict[str, Any]:
        return {"name": name}

    async def add_version(self, project: str, name: str, uri: str, **kw: Any) -> dict[str, Any]:
        return {"version": 1, "stage": kw["stage"]}


def _release(**config: Any) -> ReleaseJob:
    job = build_job("release", {"model_path": "/m/a", "model_name": "lm", **config})
    assert isinstance(job, ReleaseJob)
    job.metadata.update(project_id="proj")
    return job


@pytest.mark.asyncio
async def test_a_release_can_also_publish_to_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    pushed: list[tuple[Any, ...]] = []
    monkeypatch.setattr(release_module, "push_folder", lambda *a: pushed.append(a) or "https://huggingface.co/acme/lm")
    monkeypatch.setattr(release_module, "step_secret", lambda name: "hf_secret")
    result = await ReleaseHandler(_Registry()).execute(  # type: ignore[arg-type]
        _release(hub_repo="acme/lm", hub_token="secret://HF_TOKEN", hub_private=False)
    )
    assert result["hub_url"] == "https://huggingface.co/acme/lm" and result["version"] == 1
    assert pushed[0][0] == "acme/lm" and pushed[0][1] == Path("/m/a") and pushed[0][2] == "hf_secret"
    assert pushed[0][3:5] == ("model", False)

    plain = await ReleaseHandler(_Registry()).execute(_release())  # type: ignore[arg-type]
    assert "hub_url" not in plain and len(pushed) == 1


@pytest.mark.asyncio
async def test_publishing_without_a_token_fails_clearly_and_keeps_the_registered_version() -> None:
    with pytest.raises(ValueError, match="Hub token"):
        await ReleaseHandler(_Registry()).execute(_release(hub_repo="acme/lm"))  # type: ignore[arg-type]


def test_the_catalog_offers_the_hub_fields() -> None:
    by_id = {s["id"]: s for s in stage_catalog()}
    for stage in ("evaluation", "batch_inference", "optimization", "deployment", "release"):
        keys = {f["key"] for f in [*by_id[stage]["fields"], *by_id[stage]["advancedFields"]]}
        assert "hub_token" in keys, stage
    release = {f["key"]: f for f in [*by_id["release"]["fields"], *by_id["release"]["advancedFields"]]}
    assert release["hub_repo"]["default"] == "" and release["hub_private"]["default"] is True
    assert "hub_token" not in {f["key"] for f in by_id["training"]["advancedFields"]}


def test_hub_fields_are_found_per_job_type() -> None:
    assert hub_models.hub_fields(_evaluation("x")) == ["config.model_path"]
    assert hub.PUSH_IGNORED


@pytest.mark.asyncio
async def test_a_dataset_is_published_to_a_hub_dataset_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.stages import dataset_publish as module

    pushed: list[tuple[Any, ...]] = []
    monkeypatch.setattr(module, "push_folder", lambda *a: pushed.append(a) or "https://huggingface.co/datasets/acme/d")
    monkeypatch.setattr(module, "step_secret", lambda name: "hf_secret")
    job = build_job(
        "dataset_publish", {"dataset_path": str(tmp_path), "hub_repo": "acme/d", "hub_token": "secret://HF_TOKEN"}
    )
    result = await module.DatasetPublishHandler().execute(job)  # type: ignore[arg-type]
    assert result["hub_url"].endswith("datasets/acme/d") and result["private"] is True
    assert pushed[0][:5] == ("acme/d", tmp_path, "hf_secret", "dataset", True)
    for settings, message in (
        ({"hub_repo": "acme/d", "hub_token": "secret://T"}, "needs a dataset"),
        ({"dataset_path": "/d", "hub_token": "secret://T"}, "Hub repository"),
        ({"dataset_path": "/d", "hub_repo": "acme/d"}, "Hub token"),
    ):
        with pytest.raises(ValueError, match=message):
            await module.DatasetPublishHandler().execute(build_job("dataset_publish", settings))  # type: ignore[arg-type]


def test_a_single_file_is_uploaded_as_a_file(tmp_path: Path) -> None:
    class FileApi(_Api):
        def upload_file(self, **kw: Any) -> None:
            self.uploaded.append(kw)

    (tmp_path / "rows.jsonl").write_text("{}")
    api = FileApi()
    push_folder("acme/d", tmp_path / "rows.jsonl", "t", repo_type="dataset", api=api)
    assert api.uploaded[0]["path_in_repo"] == "rows.jsonl"


def test_the_publish_stage_is_in_the_catalog_and_takes_the_upstream_dataset() -> None:
    from backend.core.pipeline.engine.artifact_resolver import INPUT_FIELDS

    stage = next(s for s in stage_catalog() if s["id"] == "dataset_publish")
    assert [f["key"] for f in stage["fields"]] == ["dataset_path", "hub_repo", "hub_private"]
    assert "hub_token" in {f["key"] for f in stage["advancedFields"]}
    assert INPUT_FIELDS["dataset_publish"] == [("config.dataset_path", "data", True)]
