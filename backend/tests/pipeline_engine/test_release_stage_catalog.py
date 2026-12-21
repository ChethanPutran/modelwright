"""The Release stage takes a model from upstream, so the builder must offer an input to connect (ISS-0418)."""

from backend.core.pipeline.engine.stage_catalog import stage_catalog


def test_release_declares_a_model_input() -> None:
    stage = next(s for s in stage_catalog() if s["id"] == "release")
    fields = stage["fields"] + stage.get("advancedFields", [])
    model = next(f for f in fields if f["key"] == "model_path")
    assert model["type"] == "artifact"
    assert "model" in model["accept"]
