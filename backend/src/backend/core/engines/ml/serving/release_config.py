"""Release stage settings: publish a model as a registered version when the run reaches the step (D22 §4.7).

Pair it with ``run_if`` (``train.target_met``) so a model is released only when its target was met."""

from typing import Literal

from pydantic import Field, field_validator

from backend.core.engines.ml.hub import REPO_ID, HubTokenMixin


class ReleaseConfig(HubTokenMixin):
    """What a release step publishes and where."""

    model_path: str = Field(default="", description="The model to release; wired from the upstream training step")
    model_name: str = Field(
        default="",
        pattern=r"^$|^[a-z0-9]+(?:-[a-z0-9]+)*$",
        max_length=64,
        description="Registered model to add a version to (lowercase kebab-case); created when it does not exist",
    )
    task: Literal[
        "image_classification", "tabular_classification", "regression", "language_model", "time_series", "other"
    ] = Field(default="language_model", description="Task of a newly created registered model")
    stage: Literal["", "staging", "production"] = Field(
        default="staging", description="Stage the new version starts in (empty = none); production archives the old one"
    )
    description: str = Field(
        default="", description="Note kept with the version; the run and step are linked automatically"
    )
    hub_repo: str = Field(
        default="",
        description="Also upload the model to this Hugging Face Hub repository (owner/name); empty = do not. "
        "Needs 'Hub token' (a secret with write access)",
    )
    hub_private: bool = Field(default=True, description="Create the Hub repository as private")

    @field_validator("hub_repo")
    @classmethod
    def _repo_id(cls, value: str) -> str:
        value = value.strip()
        if value and not REPO_ID.match(value):
            raise ValueError("hub_repo must be a Hub repository id: owner/name")
        return value
