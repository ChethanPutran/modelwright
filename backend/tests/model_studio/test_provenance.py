"""Provenance annotations (d09 §5.1): ``x-paper`` and ``x-source`` are kept with a graph and are not part of its hash."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.api.studio_app import studio_app, template

from backend.core.engines.model_studio.code_sync import sync
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.validator import analyze

PAPER = {
    "source": "doc-explainer",
    "doc_id": "doc-1",
    "title": "A paper",
    "arxiv_id": "0000.00000",
    "doi": None,
    "role": "baseline",
    "idea": "",
}
SOURCE = {"page": 4, "quote": "two hidden layers of 64 units", "stated": True}
GRAPHS = "/api/v1/model-graphs"


def _node(package: dict[str, Any], node_id: str) -> dict[str, Any]:
    found: dict[str, Any] = next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == node_id)
    return found


def _annotated(units: int = 64) -> dict[str, Any]:
    package = template()
    package["x-paper"] = copy.deepcopy(PAPER)
    _node(package, "fc2")["x-source"] = copy.deepcopy(SOURCE)
    _node(package, "fc2")["params"]["out_features"] = units
    _node(package, "head")["params"]["in_features"] = units
    return package


def _hash(package: dict[str, Any]) -> str:
    return content_hash(ModelPackage.model_validate(package))


def test_the_content_hash_ignores_provenance_but_not_other_annotations() -> None:
    assert _hash(_annotated()) == _hash(template())
    external = template()
    _node(external, "fc2")["x-external"] = {"source": "act2 = fc2 * 2"}
    assert _hash(external) != _hash(template())


def test_every_revision_reads_back_with_its_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = client.post(GRAPHS, json={"package": _annotated()}).json()["id"]
        assert client.put(f"{GRAPHS}/{graph_id}", json={"package": _annotated(32)}).json()["new_revision"]
        revisions = client.get(f"{GRAPHS}/{graph_id}/revisions").json()
        assert len(revisions) == 2
        stored = [client.get(f"{GRAPHS}/{graph_id}/revisions/{r['hash']}").json() for r in revisions]
        for package in [*stored, client.get(f"{GRAPHS}/{graph_id}").json()["package"]]:
            assert package["x-paper"] == PAPER
            assert _node(package, "fc2")["x-source"] == SOURCE


def test_editing_only_the_provenance_updates_the_graph_without_a_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = client.post(GRAPHS, json={"package": template()}).json()["id"]
        assert not client.put(f"{GRAPHS}/{graph_id}", json={"package": _annotated()}).json()["new_revision"]
        assert client.get(f"{GRAPHS}/{graph_id}").json()["package"]["x-paper"] == PAPER


def test_a_diff_shows_the_model_change_and_not_the_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = client.post(GRAPHS, json={"package": template()}).json()["id"]
        client.put(f"{GRAPHS}/{graph_id}", json={"package": _annotated(32)})
        base = client.get(f"{GRAPHS}/{graph_id}/revisions").json()[1]["hash"]
        diff = client.get(f"{GRAPHS}/{graph_id}/diff", params={"base": base}).json()
        assert {(c["node_id"], c["setting"]) for c in diff["changes"]} == {
            ("fc2", "out_features"),
            ("head", "in_features"),
        }


def test_provenance_survives_an_edit_of_the_generated_code() -> None:
    package = _annotated()
    model = ModelPackage.model_validate(package)
    source = generate(analyze(model))["files"]["model.py"]
    edited = source.replace("nn.Dropout(p=0.1)", "nn.Dropout(p=0.3)")
    assert edited != source
    result = sync(package, None, {"model.py": edited}, content_hash(model))
    assert result["changes"]
    assert result["package"]["x-paper"]["doc_id"] == PAPER["doc_id"]
    assert _node(result["package"], "fc2")["x-source"] == SOURCE
