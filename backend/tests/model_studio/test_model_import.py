"""Model import (ISS-0109): a tiny Hugging Face model built from its config on the meta device, mapped to MGIR,
stored as an analysis and imported with its weights bound. A fake Hub client; no network."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from backend.core.engines.model_import import (
    AnalysisNotFoundError,
    ImportJobs,
    ModelImportService,
    RemoteCodeError,
    SourceUnavailableError,
    get_import_analysis_store,
    reset_import_analysis_store,
)
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore
from backend.core.engines.model_studio.validator import analyze
from backend.core.platform.config import settings

CONFIG: dict[str, Any] = {
    "model_type": "bert",
    "architectures": ["BertForSequenceClassification"],
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "vocab_size": 100,
    "max_position_embeddings": 64,
    "num_labels": 3,
}


class FakeHub:
    """config.json and a safetensors checkpoint of the same tiny model, as the Hub would serve them."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.requests: list[str] = []

    async def fetch_json(self, url: str) -> dict[str, Any]:
        self.requests.append(url)
        return dict(self.config)

    async def download(self, url: str, dest: Path, on_progress: Any) -> None:
        import transformers

        self.requests.append(url)
        torch.manual_seed(0)
        model = transformers.BertForSequenceClassification(transformers.BertConfig(**self.config))
        dest.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(dest))
        await on_progress(dest.stat().st_size, dest.stat().st_size)


@pytest.fixture
def service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[ModelImportService, list[dict[str, Any]]]]:
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    asyncio.run(reset_import_analysis_store())
    jobs: list[dict[str, Any]] = []

    async def save(record: dict[str, Any]) -> None:
        jobs.append(dict(record))

    hub = FakeHub(CONFIG)
    graphs = ModelGraphStore(tmp_path / "graphs")
    yield (
        ModelImportService(hub, graphs, get_import_analysis_store(), ImportJobs(hub, graphs, save, tmp_path / "t")),
        jobs,
    )
    asyncio.run(reset_import_analysis_store())


def test_sources_say_which_can_be_used() -> None:
    from backend.core.engines.model_import.sources import import_sources

    sources = {s["id"]: s for s in import_sources()}
    assert sources["huggingface"]["enabled"] and sources["huggingface"]["supports_remote_code"]
    assert not sources["python_file"]["enabled"] and "sandbox" in sources["python_file"]["disabled_reason"]


def test_analyse_and_import_a_tiny_hub_model(service: tuple[ModelImportService, list[dict[str, Any]]]) -> None:
    svc, jobs = service
    request = {"source": "huggingface", "model_id": "acme/tiny-bert", "trust_remote_code": False}
    analysis = asyncio.run(svc.analyse("p1", request, "u1"))
    assert analysis["analysis_id"].startswith("ia_") and analysis["model_class"] == "BertForSequenceClassification"
    # The attention blocks are library modules (D2): rebuilt from transformers, so every weight binds.
    assert analysis["library_nodes"] > 0 and analysis["visual_nodes"] > 0 and analysis["opaque_nodes"] == 0
    assert 0 < analysis["weights_bindable"] == analysis["weights_total"]
    assert "package" not in analysis  # internal fields stay in the store
    with pytest.raises(AnalysisNotFoundError):
        asyncio.run(svc.analyses.get("other-project", analysis["analysis_id"]))

    async def run_import() -> str:
        accepted = await svc.start_import("p1", {"analysis_id": analysis["analysis_id"], "name": "tiny"}, {"id": "u1"})
        await svc.jobs.wait(accepted["job_id"])
        return str(accepted["job_id"])

    asyncio.run(run_import())
    final = jobs[-1]
    assert final["status"] == "completed", final
    summary = final["summary"]
    assert summary["weights_bound"] == summary["weights_total"] > 0
    graph = svc.graphs.get(summary["graph_id"])
    assert svc.graphs.project(summary["graph_id"]) == "p1"
    assert not analyze(ModelPackage.model_validate(graph["package"])).errors
    bound = load_file(summary["weights_file"])
    assert len(bound) == summary["weights_bound"]


def test_models_that_need_their_own_code_are_refused_even_when_trusted(tmp_path: Path) -> None:
    from backend.core.engines.model_import import builders

    with pytest.raises(RemoteCodeError):
        builders.build_huggingface("acme/custom", {**CONFIG, "auto_map": {"AutoModel": "modeling.Custom"}})
    with pytest.raises(RemoteCodeError):
        builders.build_huggingface("acme/custom", {**CONFIG, "model_type": "not_a_transformers_type"})


def test_a_config_without_model_type_is_read_from_its_architecture(tmp_path: Path) -> None:
    """ISS-0246: older repositories (prajjwal1/bert-tiny) name only the architecture; that is a plain BERT."""
    from backend.core.engines.model_import import ModelImportError, builders

    config = {k: v for k, v in CONFIG.items() if k != "model_type"}
    assert builders.model_type_of(config) == "bert" and not builders.needs_remote_code(config)
    built = builders.build_huggingface("prajjwal1/bert-tiny", config)
    assert built is not None
    # Nothing to infer from: say the config is incomplete, not that remote code is needed.
    with pytest.raises(ModelImportError, match="names no model_type") as raised:
        builders.build_huggingface("acme/bare", {"hidden_size": 8})
    assert not isinstance(raised.value, RemoteCodeError) and "modelling code" not in str(raised.value)
    with pytest.raises(ModelImportError, match="names no model_type"):
        builders.build_huggingface("acme/odd", {"architectures": ["NoSuchModel"], "hidden_size": 8})


def test_disabled_sources_and_unknown_analyses_are_refused(
    service: tuple[ModelImportService, list[dict[str, Any]]],
) -> None:
    svc, _ = service
    with pytest.raises(SourceUnavailableError):
        asyncio.run(svc.analyse("p1", {"source": "python_file", "file_id": "f1", "trust_remote_code": True}, "u1"))
    with pytest.raises(AnalysisNotFoundError):
        asyncio.run(svc.start_import("p1", {"analysis_id": "ia_missing"}, {"id": "u1"}))


def test_a_model_that_cannot_run_on_meta_tensors_is_an_import_error_not_a_crash() -> None:
    """ISS-0241: a forward that calls ``.item()`` (tiny-random GPT-2 with a pad token) raised a bare RuntimeError (HTTP 500)."""
    from torch import nn

    from backend.core.engines.model_import.analyse import analyse
    from backend.core.engines.model_import.builders import BuiltModel
    from backend.core.engines.model_import.errors import ModelImportError

    class NeedsValues(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * x.sum().item()

    built = BuiltModel(
        module=NeedsValues(),
        inputs={"x": torch.empty(2, 4, device="meta")},
        dims=None,  # type: ignore[arg-type]  # never reached: tracing fails first
        model_class="NeedsValues",
        note="",
        weights_url=None,
        weights_format="safetensors",
        name="demo/needs-values",
    )
    with pytest.raises(ModelImportError, match="cannot be traced without its weights"):
        analyse(built)
