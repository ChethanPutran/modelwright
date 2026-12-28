"""Pipeline templates (d21 "Templates", ISS-0059): every template fits the stage catalog, and the routes answer."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.routes import pipeline as routes
from backend.core.pipeline.engine import templates
from backend.core.pipeline.engine.templates import TemplateDef, TemplateInputDef, TemplateStepDef


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def test_every_template_fits_the_stage_catalog() -> None:
    assert templates.check_templates() == []


def test_check_finds_unknown_fields_options_missing_inputs_and_prerequisites() -> None:
    broken = TemplateDef(
        id="broken",
        name="Broken",
        description="",
        modality="text",
        steps=[
            TemplateStepDef(key="collect", stage="data_collection", config={"limit": "7", "colour": 1}),
            TemplateStepDef(key="tune", stage="finetuning"),
            TemplateStepDef(key="nope", stage="no_such_stage"),
        ],
        inputs=[TemplateInputDef(step="ghost", field="topic", help="")],
    )
    problems = " | ".join(templates.check_templates([broken]))
    assert "no field 'colour'" in problems
    assert "'7' is not one of its options" in problems
    assert "data_collection.topic is required" in problems
    assert "finetuning needs model" in problems
    assert "unknown stage 'no_such_stage'" in problems
    assert "unknown step 'ghost'" in problems


def test_an_input_that_accepts_the_kind_stands_in_for_an_earlier_step() -> None:
    # Graph training needs clean_data; the uploaded dataset given as an input supplies it.
    tabular = next(t for t in templates.TEMPLATES if t.id == "tabular_classifier")
    assert templates.check_templates([tabular]) == []
    without_dataset = tabular.model_copy(update={"inputs": [i for i in tabular.inputs if i.field != "dataset_path"]})
    assert any("training needs clean_data" in p for p in templates.check_templates([without_dataset]))


def test_gallery_route_lists_templates_with_labels_and_filters() -> None:
    body = _client().get("/pipelines/templates").json()
    ids = [t["id"] for t in body["templates"]]
    assert "language_model_from_scratch" in ids
    first = body["templates"][0]
    assert first["modality_label"]
    assert all(step["name"] for step in first["steps"])
    assert all(i["label"] and i["help"] for i in first["inputs"])
    assert {m["id"] for m in body["modalities"]} == {t["modality"] for t in body["templates"]}


def test_detail_and_instantiate_routes() -> None:
    client = _client()
    assert client.get("/pipelines/templates/fine_tune_and_serve").json()["id"] == "fine_tune_and_serve"
    assert client.get("/pipelines/templates/missing").status_code == 404
    assert client.post("/pipelines/templates/missing/instantiate").status_code == 404

    body = client.post("/pipelines/templates/fine_tune_and_serve/instantiate").json()
    stages = body["stages"]
    assert [s["type"] for s in stages] == [
        "data_collection",
        "preprocessing",
        "training",
        "evaluation",
        "optimization",
        "deployment",
    ]
    assert len({s["id"] for s in stages}) == len(stages)
    train = stages[2]["config"]
    assert train["model_name"] == "distilgpt2"  # the template's setting
    assert train["num_epochs"] == 3  # a catalog default


def test_disabled_template_cannot_be_instantiated(monkeypatch: pytest.MonkeyPatch) -> None:
    soon = TemplateDef(
        id="soon",
        name="Soon",
        description="",
        modality="text",
        steps=[TemplateStepDef(key="collect", stage="data_collection", config={"topic": "x"})],
        disabled_reason="needs a stage that does not exist yet",
    )
    monkeypatch.setattr(templates, "TEMPLATES", [soon])
    client = _client()
    assert client.get("/pipelines/templates").json()["templates"][0]["disabled"] is True
    assert client.post("/pipelines/templates/soon/instantiate").status_code == 409


def test_keyword_spotting_turns_clips_into_spectrograms_before_the_graph_is_trained_and_served() -> None:
    body = _client().post("/pipelines/templates/keyword_spotting/instantiate").json()
    stages = body["stages"]
    assert [s["type"] for s in stages] == ["featurize", "model_graph", "training", "evaluation", "deployment"]
    assert stages[0]["config"]["modality"] == "audio"
    assert stages[2]["config"]["graph_task"] == "classification"
    assert templates.check_templates([t for t in templates.TEMPLATES if t.id == "keyword_spotting"]) == []


def test_references_between_steps_point_at_the_new_node_ids() -> None:
    """ISS-0637: a template names its steps by key; the pipeline it makes gets new ids, and its references follow."""
    stages = {s.name: s for s in templates.instantiate("joint_audio_video").stages}
    writer = stages["Clip and sound writer"].config
    assert writer["autoencoder"] == f"@stage:{stages['Video tokenizer'].id}:model"
    assert writer["second_autoencoder"] == f"@stage:{stages['Sound tokenizer'].id}:model"
