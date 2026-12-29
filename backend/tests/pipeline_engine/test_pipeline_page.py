"""D22 §7.2: one pipeline's page gathers its revisions, recipes, runs, sweeps, automations and artifacts."""

from __future__ import annotations

from typing import Any

from backend.core.features.workspace.pipeline_page import build_overview, pipelines_using

SAVED: dict[str, Any] = {
    "id": "pl1",
    "name": "retina",
    "revision": 3,
    "document": {
        "nodes": [
            {"id": "t", "type": "training", "name": "Train", "settings": {"recipe": "rc1", "recipe_revision": "2"}},
            {"id": "e", "type": "evaluation", "name": "Evaluate", "settings": {}},
        ]
    },
}
RUN = {
    "execution_id": "x1",
    "run_number": 4,
    "pipeline_id": "pl1",
    "pipeline_revision": 3,
    "recipe_binding": {"id": "rc1", "revision": 2},
    "status": "completed",
    "steps": [
        {"name": "Train", "outputs": {"model_path": "/var/models/m1", "note": "text", "again": "/var/models/m1"}}
    ],
}


def _build(**over: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "saved": SAVED,
        "revisions": [{"revision": 3, "name": "retina", "saved_at": "t"}],
        "runs": [RUN, {**RUN, "execution_id": "x0", "pipeline_id": "other"}],
        "recipes": [{"id": "rc1", "name": "Fast"}, {"id": "rc2", "name": "Slow"}],
        "sweeps": [{"id": "s1", "name": "lr", "status": "done", "recipe_id": "rc1"}, {"id": "s2", "recipe_id": "rc2"}],
        "automations": [
            {
                "id": "a1",
                "name": "nightly",
                "enabled": True,
                "trigger": {"type": "schedule", "config": {}},
                "conditions": [],
                "actions": [{"type": "run_pipeline", "config": {"pipeline_id": "pl1"}}],
            },
            {
                "id": "a2",
                "name": "other",
                "trigger": {"type": "run_completed", "config": {"pipeline_id": "other"}},
                "conditions": [],
                "actions": [],
            },
        ],
    }
    args.update(over)
    return build_overview(**args)


def test_the_page_gathers_only_what_belongs_to_the_pipeline() -> None:
    page = _build()
    assert [r["id"] for r in page["recipes"]] == ["rc1"] and page["recipes"][0]["pinned_revision"] == "2"
    assert [s["id"] for s in page["sweeps"]] == ["s1"]  # a sweep of a recipe the pipeline does not use is left out
    assert [a["id"] for a in page["automations"]] == ["a1"]
    assert [r["execution_id"] for r in page["runs"]] == ["x1"]
    assert page["runs"][0]["pipeline_revision"] == 3 and page["runs"][0]["status"] == "completed"
    assert [n["id"] for n in page["nodes"]] == ["t", "e"]


def test_artifacts_are_the_distinct_paths_of_the_newest_run() -> None:
    assert _build()["artifacts"] == [{"uri": "/var/models/m1", "kind": "model_path", "step": "Train"}]
    assert _build(runs=[])["artifacts"] == []


def test_a_recipe_without_a_pinned_revision_follows_the_latest() -> None:
    doc = {"nodes": [{"id": "t", "type": "training", "name": "Train", "settings": {"recipe": "rc1"}}]}
    assert _build(saved={**SAVED, "document": doc})["recipes"][0]["pinned_revision"] == "latest"


def test_a_recipe_finds_the_pipelines_whose_steps_name_it() -> None:
    other = {"id": "pl2", "name": "b", "revision": 1, "document": {"nodes": [{"id": "t", "settings": {}}]}}
    assert pipelines_using("rc1", [SAVED, other]) == [{"id": "pl1", "name": "retina", "revision": 3}]
    assert pipelines_using("rc9", [SAVED, other]) == []


def test_a_run_the_server_stopped_under_reads_interrupted_as_on_the_runs_screen() -> None:
    assert _build(runs=[{**RUN, "status": "interrupted"}])["runs"][0]["status"] == "interrupted"  # ISS-0672
