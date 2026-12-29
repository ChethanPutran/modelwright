"""GraphDiff (d21): GET /model-graphs/{id}/diff between stored revisions and /runs from the run store."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from .studio_app import seed_runs, studio_app, template

OTHER = {"X-Project-Id": "p_other"}


def _node(package: dict[str, Any], node_id: str) -> dict[str, Any]:
    return next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == node_id)


def _two_revisions(client: TestClient) -> tuple[str, str, str]:
    base = template()
    created = client.post("/api/v1/model-graphs", json={"package": base}).json()
    head = template()
    _node(head, "fc2")["params"]["out_features"] = 32
    _node(head, "head")["params"]["in_features"] = 32
    definition = head["definitions"]["Model"]
    definition["nodes"] = [n for n in definition["nodes"] if n["id"] != "drop"]
    definition["nodes"].append(
        {"id": "norm", "uid": "norm", "op": "core.nn.LayerNorm@1", "params": {"normalized_shape": 64}}
    )
    definition["edges"] = [e for e in definition["edges"] if "drop" not in e["src"] + e["dst"]]
    definition["edges"] += [{"src": "act1:out", "dst": "norm:x"}, {"src": "norm:out", "dst": "fc2:x"}]
    saved = client.put(f"/api/v1/model-graphs/{created['id']}", json={"package": head}, headers={"X-User": "ravi"})
    assert saved.json()["new_revision"]
    revisions = client.get(f"/api/v1/model-graphs/{created['id']}/revisions").json()
    return created["id"], revisions[1]["hash"], revisions[0]["hash"]


def test_diff_lists_added_removed_and_changed_nodes_with_settings_and_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id, base, head = _two_revisions(client)
        response = client.get(f"/api/v1/model-graphs/{graph_id}/diff", params={"base": base, "head": head})
        assert response.status_code == 200, response.text
        diff = response.json()

        assert diff["base"]["number"] == 1 and diff["head"]["number"] == 2
        assert (diff["base"]["author"]["id"], diff["base"]["author"]["name"]) == ("u_asha", "Asha")
        assert diff["head"]["author"]["name"] == "Ravi" and diff["head"]["parent"] == base
        status = {n["uid"]: n["status"] for n in diff["nodes"]}
        assert status == {
            "fc1": "unchanged",
            "act1": "unchanged",
            "fc2": "changed",
            "act2": "unchanged",
            "head": "changed",
            "norm": "added",
            "drop": "removed",
        }
        assert diff["counts"] == {"added": 1, "removed": 1, "changed": 2, "unchanged": 3}
        changed = {(c["node_uid"], c["setting"]): (c["before"], c["after"]) for c in diff["changes"]}
        assert changed[("fc2", "out_features")] == ("64", "32")
        assert changed[("fc2", "input")] == ("Dropout", "LayerNorm")
        assert changed[("drop", None)][1] is None and changed[("norm", None)][0] is None
        edges = {(e["src"], e["dst"]): e["status"] for e in diff["edges"]}
        assert edges[("act1:out", "drop:x")] == "removed" and edges[("norm:out", "fc2:x")] == "added"
        assert edges[("$in:x", "fc1:x")] == "unchanged"
        size = diff["size"]
        # fc2 64->32 and head 32->1 instead of 64->64 and 64->1; LayerNorm(64) adds 128.
        assert size["parameters_before"] - size["parameters_after"] == (64 * 64 + 64) - (64 * 32 + 32) + 32 - 128
        assert size["nodes_before"] == size["nodes_after"] == 6
        assert size["training_bytes_before"] and size["batch_example"] == 8

        working = client.get(f"/api/v1/model-graphs/{graph_id}/diff", params={"base": base}).json()
        assert working["head"]["hash"] == head and working["counts"] == diff["counts"]
        same = client.get(f"/api/v1/model-graphs/{graph_id}/diff", params={"base": head, "head": head}).json()
        assert same["changes"] == [] and same["counts"]["unchanged"] == 6


def test_diff_answers_404_for_unknown_revisions_and_graphs_of_other_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id, base, _ = _two_revisions(client)
        missing = "sha256:" + "0" * 64
        assert client.get(f"/api/v1/model-graphs/{graph_id}/diff", params={"base": missing}).status_code == 404
        assert client.get(f"/api/v1/model-graphs/{graph_id}/diff", params={"base": "nope"}).status_code == 404
        assert client.get(f"/api/v1/model-graphs/{graph_id}/diff").status_code == 422
        other = client.get(f"/api/v1/model-graphs/{graph_id}/diff", params={"base": base}, headers=OTHER)
        assert other.status_code == 404
        assert client.get("/api/v1/model-graphs/mg_000000000000/diff", params={"base": base}).status_code == 404


def _training_run(
    execution_id: str,
    number: int,
    graph_id: str,
    revision: str,
    project: str = "default",
    accuracy: float = 0.5,
    lr: float = 0.001,
) -> dict[str, Any]:
    return {
        "execution_id": execution_id,
        "pipeline_name": "graph training",
        "project_id": project,
        "run_number": number,
        "status": "completed",
        "started_at": f"2026-12-1{number}T10:00:00+00:00",
        "steps": [
            {
                "node_id": "pin",
                "name": "Model Graph",
                "type": "model_graph",
                "status": "completed",
                "settings": {"model_graph": graph_id},
                "outputs": {"model_graph": f"{graph_id}@{revision}"},
            },
            {
                "node_id": "train",
                "name": "Train",
                "type": "model_training",
                "status": "completed",
                "settings": {
                    "graph_artifact": f"{graph_id}@{revision}",
                    "learning_rate": lr,
                    "output_model_path": f"/var/models/{execution_id}",
                },
                "resolved_inputs": {
                    "dataset_config.dataset_path": "var/data/rows.csv",
                    "config.graph_artifact": f"{graph_id}@{revision}",
                },
                "metric_series": [{"step": 1, "val_accuracy": 0.3, "loss": 1.2}, {"step": 2, "val_accuracy": accuracy}],
            },
        ],
    }


def test_runs_lists_the_projects_training_runs_of_the_graph_by_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = studio_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        graph_id, base, head = _two_revisions(client)
        assert client.get(f"/api/v1/model-graphs/{graph_id}/runs").json() == []
        seed_runs(
            tmp_path,
            [
                _training_run("r1", 1, graph_id, base, accuracy=0.81),
                _training_run("r2", 2, graph_id, head, accuracy=0.86),
                _training_run("r3", 3, graph_id, head, project="p_other"),
                _training_run("r4", 4, "mg_aaaaaaaaaaaa", head),
                {"execution_id": "r5", "pipeline_name": "no training", "status": "completed", "steps": []},
            ],
        )
        runs = client.get(f"/api/v1/model-graphs/{graph_id}/runs").json()
        assert [r["execution_id"] for r in runs] == ["r2", "r1"]
        latest = runs[0]
        assert latest["name"] == "Run #2" and latest["revision"] == head and latest["status"] == "completed"
        assert latest["metrics"] == {"val_accuracy": 0.86, "loss": 1.2}
        assert latest["dataset"] == "var/data/rows.csv"
        assert latest["recipe_hash"] == runs[1]["recipe_hash"]  # same recipe, other revision and output folder
        typed = _training_run("r6", 6, graph_id, head)  # its data is named by path in the settings (ISS-0673)
        typed["steps"][1].update(resolved_inputs=None, input_hashes={"dataset_config.dataset_path": {"path": "/d/typed.csv"}})
        seed_runs(tmp_path, [typed])
        assert client.get(f"/api/v1/model-graphs/{graph_id}/runs").json()[0]["dataset"] == "/d/typed.csv"
        only_base = client.get(f"/api/v1/model-graphs/{graph_id}/runs", params={"revision": base}).json()
        assert [r["execution_id"] for r in only_base] == ["r1"]
        assert client.get(f"/api/v1/model-graphs/{graph_id}/runs", headers=OTHER).status_code == 404
        assert client.get("/api/v1/model-graphs/mg_000000000000/runs").status_code == 404


def test_diff_of_two_graphs_runs_from_this_graph_to_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        paper_id, _, paper_head = _two_revisions(client)
        idea = template()
        idea["name"] = "my idea"
        _node(idea, "fc2")["params"]["out_features"] = 16
        _node(idea, "head")["params"]["in_features"] = 16
        idea_id = client.post("/api/v1/model-graphs", json={"package": idea}).json()["id"]
        url = f"/api/v1/model-graphs/{paper_id}/diff"

        diff = client.get(url, params={"other_graph": idea_id}).json()
        assert diff["base"]["hash"] == paper_head and diff["base"]["graph"]["id"] == paper_id
        assert diff["head"]["graph"] == {"id": idea_id, "name": "my idea"} and diff["head"]["number"] == 1
        status = {n["uid"]: n["status"] for n in diff["nodes"]}
        assert status["fc1"] == "unchanged" and status["norm"] == "removed" and status["drop"] == "added"
        changed = {(c["node_uid"], c["setting"]): (c["before"], c["after"]) for c in diff["changes"]}
        assert changed[("fc2", "out_features")] == ("32", "16")

        first = client.get(f"/api/v1/model-graphs/{paper_id}/revisions").json()[-1]["hash"]
        pinned = client.get(url, params={"other_graph": idea_id, "base": first, "head": diff["head"]["hash"]}).json()
        assert pinned["base"]["number"] == 1 and pinned["counts"]["added"] == pinned["counts"]["removed"] == 0


def test_diff_with_a_graph_that_is_unknown_or_of_another_project_is_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(studio_app(tmp_path, monkeypatch)) as client:
        graph_id, base, _ = _two_revisions(client)
        url = f"/api/v1/model-graphs/{graph_id}/diff"
        hidden = client.post("/api/v1/model-graphs", json={"package": template()}, headers=OTHER).json()["id"]
        for other in (hidden, "mg_000000000000", "nope"):
            response = client.get(url, params={"other_graph": other})
            assert response.status_code == 404 and other in response.json()["detail"]
        # A revision of this graph is not one of the other's.
        mine = client.post("/api/v1/model-graphs", json={"package": template()}).json()["id"]
        head = client.get(url, params={"base": base}).json()["head"]["hash"]
        assert client.get(url, params={"other_graph": mine, "head": head}).status_code == 404
        assert "other_graph" in client.get(url).json()["detail"]
