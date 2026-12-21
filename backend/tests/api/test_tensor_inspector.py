"""TensorInspector (d21): one batch through the graph with per-node statistics and attention maps."""

from __future__ import annotations

import io
import itertools
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.routes import model_studio as routes

from .studio_app import studio_app, template

OTHER = {"X-Project-Id": "p_other"}
REQUEST = {"revision": None, "split": None, "batch_size": 4, "checkpoint": None, "seed": 42}


def _upload(name: str, data: bytes, project: str = "default") -> str:
    writer = routes._controller.dataset_store.writer(name, project)
    writer.write(data)
    dataset_id: str = writer.finish()["id"]
    return dataset_id


def _table() -> bytes:
    rows = np.random.RandomState(0).rand(10, 17)
    lines = [",".join(f"f{i}" for i in range(16)) + ",target"]
    lines += [",".join(f"{v:.4f}" for v in row) for row in rows]
    return "\n".join(lines).encode()


def _images() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for label in ("a", "b"):
            for i in range(3):
                png = io.BytesIO()
                Image.fromarray(np.full((4, 4), 40 * i + (100 if label == "b" else 0), np.uint8)).save(png, "PNG")
                archive.writestr(f"imgs/{label}/{i}.png", png.getvalue())
    return buffer.getvalue()


def _attention_graph() -> dict[str, Any]:
    nodes = [
        ("tokens", "core.tensor.reshape@1", {"shape": [4, 4]}),
        ("attn", "core.attn.MultiheadSelfAttention@1", {"embed_dim": 4, "num_heads": 2}),
        ("pool", "core.tensor.mean@1", {"dim": 1}),
        ("head", "core.nn.Linear@1", {"in_features": 4, "out_features": 2}),
    ]
    chain = ["$in:x", "tokens", "attn", "pool", "head"]
    return {
        "name": "tiny_attention",
        "symbols": {"B": {"kind": "batch", "min": 1, "example": 4}},
        "definitions": {
            "Model": {
                "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 1, 4, 4]}}],
                "outputs": [{"name": "y"}],
                "nodes": [{"id": i, "uid": i, "op": op, "params": p} for i, op, p in nodes],
                "edges": [
                    {"src": a if a.startswith("$") else f"{a}:out", "dst": f"{b}:x"}
                    for a, b in itertools.pairwise(chain)
                ]
                + [{"src": "head:out", "dst": "$out:y"}],
            }
        },
        "submodels": {"model": {"definition": "Model"}},
    }


def _finished(client: TestClient, url: str) -> dict[str, Any]:
    for _ in range(200):
        record: dict[str, Any] = client.get(url).json()
        if record["status"] not in ("queued", "running"):
            return record
        time.sleep(0.05)
    raise AssertionError("the inspection did not finish")


def test_a_table_batch_records_every_module_and_the_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = client.post("/api/v1/model-graphs", json={"package": template()}).json()["id"]
        dataset_id = _upload("rows.csv", _table())
        url = f"/api/v1/model-graphs/{graph_id}/inspections"
        started = client.post(url, json={**REQUEST, "dataset_id": dataset_id})
        assert started.status_code == 202, started.text
        record = _finished(client, f"{url}/{started.json()['job_id']}")
        assert record["status"] == "completed", record["error"]
        assert record["revision_number"] == 1 and record["dataset_name"] == "rows.csv" and record["batch_size"] == 4
        nodes = record["nodes"]
        assert set(nodes) == {"x", "fc1", "act1", "drop", "fc2", "act2", "head"}
        assert nodes["x"]["category"] == "input" and nodes["x"]["output"]["shape"] == [4, 16]
        assert nodes["fc2"]["output"]["shape"] == [4, 64] and set(nodes["fc2"]["params"]) == {"weight", "bias"}
        stats = nodes["act1"]["output"]
        assert stats["min"] >= 0 and stats["nan_count"] == 0 and sum(stats["histogram"]["counts"]) == 4 * 64
        assert len(stats["histogram"]["bin_edges"]) == len(stats["histogram"]["counts"]) + 1
        assert {"src": "x", "dst": "fc1", "shape": [4, 16]} in record["edges"]
        assert [i["id"] for i in client.get(url).json()] == [record["id"]]


def test_attention_maps_come_from_the_attention_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = client.post("/api/v1/model-graphs", json={"package": _attention_graph()}).json()["id"]
        dataset_id = _upload("imgs.zip", _images())
        url = f"/api/v1/model-graphs/{graph_id}/inspections"
        job = client.post(url, json={**REQUEST, "dataset_id": dataset_id}).json()["job_id"]
        record = _finished(client, f"{url}/{job}")
        assert record["status"] == "completed", record["error"]
        attn = record["nodes"]["attn"]
        assert attn["has_attention"] and attn["heads"] == 2 and attn["output"]["shape"] == [4, 4, 4]
        assert {"src": "x", "dst": "attn", "shape": [4, 1, 4, 4]} in record["edges"]  # through the inline reshape
        attention = client.get(
            f"{url}/{job}/attention", params={"node": "attn", "head": 1, "sample": 2, "query": "mean"}
        )
        assert attention.status_code == 200, attention.text
        heat = attention.json()
        assert heat["source_grid"] == [2, 2] and heat["grid"] == [2, 2]
        assert max(max(r) for r in heat["values"]) == 1.0 and heat["note"] is None
        assert client.get(f"{url}/{job}/attention", params={"node": "head"}).status_code == 404
        assert client.get(f"{url}/{job}/attention", params={"node": "../x"}).status_code == 404
        assert client.get(f"{url}/{job}/attention", params={"node": "attn", "head": 5}).status_code == 422


def test_failures_and_bad_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id = client.post("/api/v1/model-graphs", json={"package": template()}).json()["id"]
        url = f"/api/v1/model-graphs/{graph_id}/inspections"
        images = _upload("imgs.zip", _images())
        job = client.post(url, json={**REQUEST, "dataset_id": images}).json()["job_id"]
        failed = _finished(client, f"{url}/{job}")
        assert failed["status"] == "failed" and "[B, C, H, W]" in failed["error"]

        assert client.post(url, json={**REQUEST, "dataset_id": "nope"}).status_code == 422
        other = _upload("rows.csv", _table(), project="p_other")
        assert client.post(url, json={**REQUEST, "dataset_id": other}).status_code == 422
        too_big = {**REQUEST, "dataset_id": images, "batch_size": 10_000}
        assert client.post(url, json=too_big).status_code == 422
        outside = {**REQUEST, "dataset_id": images, "checkpoint": "/etc"}
        assert client.post(url, json=outside).status_code == 422
        # ISS-0416: a checkpoint in another project's output folder is refused like a foreign dataset.
        from backend.core.platform.config import settings
        from backend.core.tenancy.projects import project_output_path

        foreign = project_output_path(settings.MODEL_STORAGE_PATH, "training", "p_0000000000bb", "j1")
        foreign.mkdir(parents=True)
        refused = client.post(url, json={**REQUEST, "dataset_id": images, "checkpoint": str(foreign)})
        assert refused.status_code == 422 and "another project" in refused.text
        assert client.get(f"{url}/in_000000000000").status_code == 404
        assert client.get(url, headers=OTHER).status_code == 404
        assert client.get(f"{url}/{job}", headers=OTHER).status_code == 404
