"""The projects home's templates (GET /projects/templates) point at real pages and builder stages."""

from __future__ import annotations

from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.pipeline.engine.templates import get_template, missing_reason
from backend.core.tenancy.project_templates import PROJECT_TEMPLATES


def test_templates_have_unique_ids_and_open_an_app_page() -> None:
    assert len({t.id for t in PROJECT_TEMPLATES}) == len(PROJECT_TEMPLATES)
    assert all(t.path.startswith(("/dashboard", "/datasets", "/studio")) for t in PROJECT_TEMPLATES)


def test_starting_points_create_available_pipeline_templates() -> None:
    created = {t.id: t.pipeline_template_id for t in PROJECT_TEMPLATES if t.pipeline_template_id}
    assert set(created) == {"image", "tabular", "time_series", "language"}
    here = [template_id for template_id in created.values() if missing_reason(template_id) is None]
    assert set(created.values()) - set(here) <= {"time_series_forecaster"}  # a first-party plugin's
    assert not any(get_template(template_id).disabled for template_id in here)


def test_stage_requirements_name_kinds_that_some_stage_produces() -> None:
    """The builder's "Needs ..." gate comes from the catalog: every required kind must be producible."""
    stages = stage_catalog()
    produced = {p["kind"] for s in stages for p in s["produces"]}
    for stage in stages:
        assert set(stage["requires"]) <= produced, stage["id"]
        assert all(p["label"] for p in stage["produces"])
    by_id = {s["id"]: s["requires"] for s in stages}
    assert by_id["data_collection"] == [] and by_id["finetuning"] == ["model"]


def test_unavailable_starting_points_say_why_and_stay_off_the_home_page() -> None:
    for template in PROJECT_TEMPLATES:
        assert template.subtitle
        if template.disabled:
            assert template.disabled_reason
            assert not template.home
    assert [t.id for t in PROJECT_TEMPLATES if t.home] == ["empty", "image", "tabular", "language"]
