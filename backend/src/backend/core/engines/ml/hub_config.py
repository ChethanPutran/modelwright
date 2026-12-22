"""Publish-dataset stage settings: upload a dataset to a Hugging Face Hub dataset repository (D24 §6.1)."""

from pydantic import Field, field_validator

from backend.core.engines.ml.hub import REPO_ID, HubTokenMixin


class DatasetPublishConfig(HubTokenMixin):
    """What a publish step uploads and where."""

    dataset_path: str = Field(
        default="", description="The dataset to upload (a folder or a file); wired from the upstream step"
    )
    hub_repo: str = Field(default="", description="Hub dataset repository, owner/name; created when it does not exist")
    hub_private: bool = Field(default=True, description="Create the repository as private")
    description: str = Field(default="", description="Commit message of the upload")

    @field_validator("hub_repo")
    @classmethod
    def _repo_id(cls, value: str) -> str:
        value = value.strip()
        if value and not REPO_ID.match(value):
            raise ValueError("hub_repo must be a Hub repository id: owner/name")
        return value
